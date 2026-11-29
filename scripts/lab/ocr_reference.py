"""PaddleOCR (PP-OCRv5) reference on the CPU: the pipeline OnnxTOP's OCR mode ports to C++.

	python scripts/lab/ocr_reference.py [image] [--make-test]

Needs onnxruntime, numpy, opencv-python-headless (a throwaway venv; not a project dependency).
--make-test renders docs/images/sources/text.jpg (lines at a few sizes and angles) first.
Prints one line per text box: score, text, the four corners (source px, top-down).
"""

import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / 'models/onnx/paddleocr'
DET_SIDE = 960		# long side limit, multiples of 32
DB_THRESH, BOX_THRESH, UNCLIP = 0.3, 0.6, 1.5
REC_H, REC_W = 48, 480


def make_test(path):
	img = np.full((720, 1280, 3), 235, np.uint8)
	cv2.rectangle(img, (60, 420), (620, 680), (60, 90, 160), -1)
	lines = [
		('TouchDesigner OCR test', (60, 110), 1.6, (20, 20, 20), 3),
		('PaddleOCR v5 on the GPU, 30 fps?', (60, 190), 1.0, (40, 40, 40), 2),
		('small print: 0123456789 #@$%', (60, 250), 0.6, (60, 60, 60), 1),
		('EXIT', (120, 560), 3.0, (255, 255, 255), 6),
	]
	for text, org, scale, color, thick in lines:
		cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
	# A rotated label.
	label = np.full((90, 520, 3), 235, np.uint8)
	cv2.putText(label, 'Rotated label 15 deg', (10, 60), cv2.FONT_HERSHEY_DUPLEX, 1.3, (30, 30, 120), 2, cv2.LINE_AA)
	m = cv2.getRotationMatrix2D((260, 45), 15, 1.0)
	rot = cv2.warpAffine(label, m, (520, 300 // 2 + 60), borderValue=(235, 235, 235))
	img[330:330 + rot.shape[0], 700:700 + rot.shape[1]] = rot
	cv2.imwrite(str(path), img)


def det_input(img):
	h, w = img.shape[:2]
	s = min(1.0, DET_SIDE / max(h, w))
	rh, rw = max(32, round(h * s / 32) * 32), max(32, round(w * s / 32) * 32)
	x = cv2.resize(img, (rw, rh)).astype(np.float32) / 255.0	# BGR, as PaddleOCR reads it
	x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
	return x.transpose(2, 0, 1)[None].astype(np.float32), (w / rw, h / rh)


def min_rect(points):
	"""cv2.minAreaRect as 4 corners ordered tl, tr, br, bl (PaddleOCR's get_mini_boxes)."""
	rect = cv2.minAreaRect(points)
	p = sorted(cv2.boxPoints(rect).tolist(), key=lambda q: q[0])
	(a, b), (c, d) = sorted(p[:2], key=lambda q: q[1]), sorted(p[2:], key=lambda q: q[1])
	return np.array([a, c, d, b], np.float32), min(rect[1])


def db_boxes(prob, scale):
	"""DB post-processing: threshold, components, min-area rect, box score, unclip. For a rectangle,
	PaddleOCR's polygon offset (distance area * ratio / perimeter) then min-area rect is the rect
	grown by that distance on each side, which is what the C++ does."""
	mask = (prob > DB_THRESH).astype(np.uint8)
	contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
	out = []
	for c in contours[:1000]:
		box, side = min_rect(c.reshape(-1, 2).astype(np.float32))
		if side < 3:
			continue
		poly = np.zeros_like(mask)
		cv2.fillPoly(poly, [box.astype(np.int32)], 1)
		score = float(prob[poly > 0].mean()) if poly.any() else 0.0
		if score < BOX_THRESH:
			continue
		rect = cv2.minAreaRect(box)
		(cx, cy), (w, h), a = rect
		d = w * h * UNCLIP / (2 * (w + h))
		box, side = min_rect(cv2.boxPoints(((cx, cy), (w + 2 * d, h + 2 * d), a)).astype(np.float32))
		if side < 5:
			continue
		out.append((box * scale, score))
	out.sort(key=lambda b: (round(b[0][0][1] / 10), b[0][0][0]))
	return out


def crop(img, box):
	w = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3])))
	h = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
	dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
	c = cv2.warpPerspective(img, cv2.getPerspectiveTransform(box.astype(np.float32), dst), (w, h),
		borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
	if h / max(w, 1) >= 1.5:
		c = np.rot90(c)
	return c


def rec_batch(crops):
	x = np.zeros((len(crops), 3, REC_H, REC_W), np.float32)
	for i, c in enumerate(crops):
		h, w = c.shape[:2]
		rw = min(REC_W, max(1, math.ceil(REC_H * w / h)))
		r = cv2.resize(c, (rw, REC_H)).astype(np.float32) / 255.0
		x[i, :, :, :rw] = ((r - 0.5) / 0.5).transpose(2, 0, 1)
	return x


def ctc(logits, chars):
	out = []
	for seq in logits:
		idx, prob = seq.argmax(1), seq.max(1)
		text, confs, last = [], [], -1
		for i, p in zip(idx, prob):
			if i != last and i != 0:
				text.append(chars[i])
				confs.append(p)
			last = i
		out.append((''.join(text), float(np.mean(confs)) if confs else 0.0))
	return out


def main():
	args = [a for a in sys.argv[1:] if not a.startswith('--')]
	path = Path(args[0]) if args else ROOT / 'docs/images/sources/text.jpg'
	if '--make-test' in sys.argv:
		make_test(path)
	chars = ['<blank>'] + (MODELS / 'ppocrv5_en_dict.txt').read_text(encoding='utf-8').splitlines() + [' ']
	det = ort.InferenceSession(str(MODELS / 'PP-OCRv5_mobile_det.onnx'), providers=['CPUExecutionProvider'])
	rec = ort.InferenceSession(str(MODELS / 'en_PP-OCRv5_mobile_rec.onnx'), providers=['CPUExecutionProvider'])
	img = cv2.imread(str(path))
	t0 = time.perf_counter()
	x, scale = det_input(img)
	prob = det.run(None, {'x': x})[0][0, 0]
	t1 = time.perf_counter()
	boxes = db_boxes(prob, scale)
	crops = [crop(img, b) for b, _ in boxes]
	texts = ctc(rec.run(None, {'x': rec_batch(crops)})[0], chars) if crops else []
	t2 = time.perf_counter()
	print(f'det {x.shape[3]}x{x.shape[2]} {1000 * (t1 - t0):.0f} ms, rec {len(crops)} x {REC_W} {1000 * (t2 - t1):.0f} ms, '
		f'{len(chars)} classes, logits T={rec.get_outputs()[0].shape}')
	for (b, s), (t, c) in zip(boxes, texts):
		print(f'{s:.2f} {c:.2f} {t!r} {np.round(b).astype(int).tolist()}')


if __name__ == '__main__':
	main()
