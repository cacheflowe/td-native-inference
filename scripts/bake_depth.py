"""Bake a depth map ahead of time, better than a live one: a high-resolution Depth Anything V2 pass,
steadied over the whole clip (it can look at frames before and after). Run outside TouchDesigner:

	python scripts/bake_depth.py media/people-walking.mp4
	python scripts/bake_depth.py photo.jpg --size 1512
	python scripts/bake_depth.py photo.jpg --fit 3840x2160	(first saves photo_4k.jpg, cropped to fill, and bakes that)

Writes <name>_depth.png (16-bit) or <name>_depth.mp4 (10-bit HEVC, every frame a keyframe, so it scrubs)
next to the input: near = bright, one depth frame per video frame. Load it in DepthParallax with
Depth Source = File. Needs numpy, onnxruntime (onnxruntime-gpu or -directml is used if installed) and
ffmpeg / ffprobe on the PATH, and the model (scripts and toxes download it to models/onnx/).
"""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime

ROOT = Path(__file__).resolve().parent.parent
MODELS = {	# path, whether the output is distance (far = large) and so needs inverting
	'da3': (ROOT / 'models/onnx/depth-anything-v3/base/model.onnx', True),
	'da2': (ROOT / 'models/onnx/depth-anything/depth_anything_v2_vits_dynamic.onnx', False),
	# Research only, no commercial use (Apple's license). Not downloaded by anything here: put model_fp16.onnx from
	# huggingface.co/onnx-community/DepthPro-ONNX there yourself.
	'depthpro': (ROOT / 'models/onnx/depth-pro/model_fp16.onnx', True),
}
IMAGES = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
CUT = 0.22	# mean color change between two frames that counts as a cut


def probe(path):
	out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
		'stream=width,height,r_frame_rate:stream_side_data=rotation', '-of', 'json', str(path)],
		capture_output=True, text=True, check=True).stdout
	stream = json.loads(out)['streams'][0]
	width, height = stream['width'], stream['height']
	if any(abs(int(s.get('rotation', 0))) % 180 == 90 for s in stream.get('side_data_list', [])):
		width, height = height, width	# ffmpeg turns phone video upright when it decodes
	return width, height, stream['r_frame_rate']


def read_frames(path, width, height, limit):
	command = ['ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:v:0', '-fps_mode', 'passthrough']
	if limit:
		command += ['-frames:v', str(limit)]
	command += ['-vf', f'scale={width}:{height}:flags=area', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-']
	size = width * height * 3
	with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
		while len(data := process.stdout.read(size)) == size:
			yield np.frombuffer(data, np.uint8).reshape(height, width, 3)


def smooth_curve(values, sigma):
	radius = max(1, int(sigma * 3))
	kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
	weight = np.convolve(np.ones(len(values) + 2 * radius), kernel, 'valid')
	return np.convolve(np.pad(values, radius, mode='edge'), kernel, 'valid') / weight


def steady(depth, color, start, end, radius):
	"""Frames start..end-1 (one shot), yielded steadied and scaled to 0..1."""
	# Each frame's depth has its own arbitrary scale. Remove only the fast part of its change, so
	# the flicker goes but a real camera move stays and nothing drifts.
	steps = [0.0]
	for i in range(start + 1, end):
		still = np.abs(color[i].astype(np.int16) - color[i - 1]).max(axis=2) < 12
		ratio = np.log(depth[i] / depth[i - 1])
		steps.append(float(np.median(ratio[still] if still.sum() > 500 else ratio)))
	curve = np.cumsum(steps)
	gain = np.exp(smooth_curve(curve, 15.0) - curve) if len(curve) > 2 else np.ones(len(curve))
	sample = np.concatenate([(depth[i] * gain[i - start])[::8, ::8].ravel()
		for i in range(start, end, max(1, (end - start) // 60))])
	low, high = np.percentile(sample, (0.5, 99.8))
	for i in range(start, end):
		total, weights = 0.0, 0.0
		here = color[i].astype(np.float32)
		for j in range(max(start, i - radius), min(end, i + radius + 1)):
			change = np.abs(color[j] - here).max(axis=2) / 255.0	# a pixel that changed color moved: leave it out
			weight = np.exp(-0.5 * ((j - i) / max(radius / 1.5, 0.5)) ** 2 - (change / 0.06) ** 2)
			total = total + weight * depth[j] * gain[j - start]
			weights = weights + weight
		yield np.clip((total / weights - low) / max(high - low, 1e-6), 0.0, 1.0)


def main():
	parser = argparse.ArgumentParser(description='Bake a depth map for an image or a video.')
	parser.add_argument('input', type=Path)
	parser.add_argument('-o', '--output', type=Path)
	parser.add_argument('--model', choices=MODELS, default='da2')
	parser.add_argument('--size', type=int, help='long side the model runs at (default: 1512 image, 1008 video)')
	parser.add_argument('--steady', type=int, default=3, help='frames before and after to average (0 = off)')
	parser.add_argument('--frames', type=int, default=0, help='only the first N frames')
	parser.add_argument('--fit', help='WIDTHxHEIGHT: bake a copy of the photo scaled and centre-cropped to this size')
	args = parser.parse_args()

	image = args.input.suffix.lower() in IMAGES
	if args.fit:
		if not image:
			raise SystemExit('[BakeDepth] --fit is for photos')
		fit_w, fit_h = (int(side) for side in args.fit.lower().split('x'))
		name = '4k' if (fit_w, fit_h) == (3840, 2160) else args.fit.lower()
		fitted = args.input.with_name(f'{args.input.stem}_{name}.jpg')
		subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(args.input), '-vf',
			f'scale={fit_w}:{fit_h}:force_original_aspect_ratio=increase:flags=lanczos,crop={fit_w}:{fit_h}',
			'-frames:v', '1', '-pix_fmt', 'yuvj444p', '-q:v', '2', '-map_metadata', '-1', str(fitted)], check=True)
		args.input = fitted
	width, height, rate = probe(args.input)
	scale = min(1.0, (args.size or (1512 if image else 1008)) / max(width, height))	# enlarging only adds noise
	w, h = (max(14, round(side * scale / 14) * 14) for side in (width, height))
	output = args.output or args.input.with_name(f'{args.input.stem}_depth{".png" if image else ".mp4"}')
	path, invert = MODELS[args.model]
	out_w, out_h = w, h
	mean, std = MEAN, STD
	if args.model == 'depthpro':	# always 1536 x 1536, the picture stretched to fit
		out_w, out_h = (max(2, round(side * min(1.0, 1536 / max(width, height)) / 2) * 2) for side in (width, height))
		w = h = 1536
		mean = std = np.float32(0.5)
	if not path.exists():
		raise SystemExit(f'[BakeDepth] missing model {path}')
	providers = [p for p in ('CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider')
		if p in onnxruntime.get_available_providers()]
	session = onnxruntime.InferenceSession(str(path), providers=providers)
	info = session.get_inputs()[0]
	print(f'[BakeDepth] {args.input.name} {width}x{height} at {w}x{h}, {session.get_providers()[0]}', flush=True)

	with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
		# Raw floats on disk: a clip doesn't fit in memory
		count, began = 0, time.time()
		with open(Path(folder) / 'depth', 'wb') as depth_file, open(Path(folder) / 'color', 'wb') as color_file:
			for frame in read_frames(args.input, w, h, 1 if image else args.frames):
				tensor = ((frame / np.float32(255) - mean) / std).transpose(2, 0, 1)[None].astype(
					np.float16 if info.type == 'tensor(float16)' else np.float32)
				result = session.run([session.get_outputs()[0].name], {info.name: tensor[None] if len(info.shape) == 5 else tensor})[0]
				result = result.reshape(result.shape[-2:]).astype(np.float32)
				# Parallax goes with 1 / distance, which is also what Depth Anything V2 predicts
				result = 1.0 / np.maximum(result, 1e-3) if invert else result + 0.05 * max(float(result.max()), 1e-3)
				result.tofile(depth_file)
				frame.tofile(color_file)
				count += 1
				if count % 20 == 0:
					print(f'[BakeDepth] {count} frames, {(time.time() - began) / count:.2f} s each', flush=True)
		if not count:
			raise SystemExit('[BakeDepth] no frames read')
		depth = np.memmap(Path(folder) / 'depth', np.float32, 'r', shape=(count, *result.shape))
		color = np.memmap(Path(folder) / 'color', np.uint8, 'r', shape=(count, h, w, 3))
		if result.shape != (h, w):
			raise SystemExit(f'[BakeDepth] the model returned {result.shape}, expected {(h, w)}')
		small = color[:, ::8, ::8].astype(np.float32) / 255.0
		cuts = [i for i in range(1, count) if np.abs(small[i] - small[i - 1]).mean() > CUT]
		command = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'gray16le', '-s', f'{w}x{h}', '-r', rate, '-i', '-']
		if (out_w, out_h) != (w, h):
			command += ['-vf', f'scale={out_w}:{out_h}:flags=area']
		if image:
			command += ['-frames:v', '1', '-pix_fmt', 'gray16be']
		else:
			command += ['-c:v', 'libx265', '-preset', 'medium', '-crf', '10', '-pix_fmt', 'yuv420p10le', '-tag:v', 'hvc1',
				'-x265-params', 'keyint=1:log-level=error', '-colorspace', 'bt709', '-color_range', 'tv']
		with subprocess.Popen(command + [str(output)], stdin=subprocess.PIPE) as encoder:
			for start, end in zip([0] + cuts, cuts + [count]):
				for frame in steady(depth, color, start, end, 0 if image else args.steady):
					encoder.stdin.write((frame * 65535.0 + 0.5).astype('<u2').tobytes())
			encoder.stdin.close()
		if encoder.returncode:
			raise SystemExit('[BakeDepth] ffmpeg failed')
		del depth, color	# Windows can't delete a mapped file
	print(f'[BakeDepth] wrote {output} ({count} frames, {len(cuts)} cuts, {time.time() - began:.0f} s)')


if __name__ == '__main__':
	main()
