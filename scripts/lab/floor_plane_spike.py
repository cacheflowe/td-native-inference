"""Spike: floor plane and gravity from one camera with Depth Anything 3 (models/onnx/depth-anything-v3).

Per sampled frame: depth + intrinsics -> 3D points -> RANSAC plane on the lower image -> up vector,
camera pitch / roll and height (in the depth model's units: monocular DA3 is not metric). Over the
samples the normals are averaged (a camera that doesn't move has one floor).

	python scripts/lab/floor_plane_spike.py media/people-walking.mp4 --samples 12

Needs onnxruntime, numpy, opencv (not in TD's Python): run it from a scratch venv. The result goes to
build/floor-plane-spike.json; the console gets one line per sample and a summary.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'models' / 'onnx' / 'depth-anything-v3' / 'base' / 'model.onnx'
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def frames(path, count):
	"""`count` frames spread over a video, or the one image."""
	if Path(path).suffix.lower() in ('.jpg', '.jpeg', '.png'):
		return [cv2.imread(str(path))]
	cap = cv2.VideoCapture(str(path))
	n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
	out = []
	for i in np.linspace(0, max(n - 2, 0), count).astype(int):
		cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
		ok, f = cap.read()
		if ok:
			out.append(f)
	return out


def infer(session, bgr, long_side):
	h, w = bgr.shape[:2]
	scale = long_side / max(h, w)
	W, H = max(14, round(w * scale / 14) * 14), max(14, round(h * scale / 14) * 14)
	rgb = cv2.cvtColor(cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
	x = ((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None, None]
	depth, conf, _, K = session.run(None, {'pixel_values': x})
	return depth[0, 0], conf[0, 0], K[0, 0], (W, H)


def ransac_plane(points, threshold, rng, iterations=400):
	best, best_n = None, 0
	n = len(points)
	for _ in range(iterations):
		a, b, c = points[rng.choice(n, 3, replace=False)]
		normal = np.cross(b - a, c - a)
		length = np.linalg.norm(normal)
		if length < 1e-9:
			continue
		normal /= length
		inliers = np.abs((points - a) @ normal) < threshold
		if inliers.sum() > best_n:
			best, best_n = inliers, int(inliers.sum())
	if best is None:
		return None
	# Refit on the inliers (SVD).
	p = points[best]
	centre = p.mean(0)
	normal = np.linalg.svd(p - centre, full_matrices=False)[2][-1]
	return normal, centre, best_n / n


def plane_for(depth, conf, K, lower, rng):
	H, W = depth.shape
	fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
	v0 = int(H * (1 - lower))
	vs, us = np.mgrid[v0:H, 0:W]
	z = depth[v0:H]
	good = (z > 0) & (conf[v0:H] >= np.median(conf[v0:H]))
	pts = np.stack([(us - cx) * z / fx, (vs - cy) * z / fy, z], -1)[good]
	if len(pts) < 500:
		return None
	pts = pts[rng.choice(len(pts), min(len(pts), 6000), replace=False)]
	found = ransac_plane(pts, 0.015 * float(np.median(pts[:, 2])), rng)
	if found is None:
		return None
	normal, centre, inlier_fraction = found
	if normal[1] > 0:	# camera y points down: the floor's up is -y
		normal = -normal
	height = float(abs(centre @ normal))
	up = normal
	pitch = math.degrees(math.asin(np.clip(-up[2], -1, 1)))	# camera looking down: up tips toward -z
	roll = math.degrees(math.atan2(up[0], -up[1]))
	return dict(up=up.tolist(), pitch=pitch, roll=roll, height=height, inliers=inlier_fraction,
		fov=math.degrees(2 * math.atan(W / (2 * fx))))


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('media')
	ap.add_argument('--samples', type=int, default=12)
	ap.add_argument('--size', type=int, default=518, help='long side of the model input')
	ap.add_argument('--lower', type=float, default=0.45, help='fraction of the image (from the bottom) searched')
	a = ap.parse_args()
	session = ort.InferenceSession(str(MODEL), providers=['CPUExecutionProvider'])
	rng = np.random.default_rng(0)
	results = []
	for i, bgr in enumerate(frames(a.media, a.samples)):
		depth, conf, K, size = infer(session, bgr, a.size)
		r = plane_for(depth, conf, K, a.lower, rng)
		if r is None:
			print(f'{i:2d}: no plane')
			continue
		results.append(r)
		print(f'{i:2d}: pitch {r["pitch"]:6.1f}  roll {r["roll"]:6.1f}  height {r["height"]:.3f}  '
			f'inliers {r["inliers"]:.2f}  fov {r["fov"]:.1f}')
	if not results:
		return
	ups = np.array([r['up'] for r in results])
	heights_all = np.array([r['height'] for r in results])
	# Robust average: start from the per-axis median, drop samples more than 10 degrees away, re-average.
	mean = np.median(ups, 0)
	mean /= np.linalg.norm(mean)
	keep = np.degrees(np.arccos(np.clip(ups @ mean, -1, 1))) < 10
	if keep.sum() == 0:
		keep[:] = True
	mean = ups[keep].mean(0)
	mean /= np.linalg.norm(mean)
	spread = np.degrees(np.arccos(np.clip(ups[keep] @ mean, -1, 1)))
	heights = heights_all[keep]
	print(f'kept {int(keep.sum())} of {len(keep)} samples')
	summary = dict(samples=len(results), up=mean.tolist(), pitch=math.degrees(math.asin(-mean[2])),
		roll=math.degrees(math.atan2(mean[0], -mean[1])), spread_deg_median=float(np.median(spread)),
		spread_deg_max=float(spread.max()), height_median=float(np.median(heights)),
		height_cv=float(heights.std() / heights.mean()), fov_median=float(np.median([r['fov'] for r in results])))
	print('mean:', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items() if k != 'up'})
	out = ROOT / 'build' / 'floor-plane-spike.json'
	out.parent.mkdir(exist_ok=True)
	out.write_text(json.dumps(dict(media=str(a.media), summary=summary, samples=results), indent=1))


if __name__ == '__main__':
	main()
