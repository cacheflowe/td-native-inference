"""Rotation filter trade-off on a recorded tracks clip (C++ solver via puppet_replay.dll): jitter
(geodesic angular acceleration, deg/frame^2, median over the main bones) against tracking error to a
centred 9-frame mean of the unfiltered rotations (a zero-lag reference; deg RMS), for cutoff / speed pairs.

	python scripts/lab/rotfilter_sweep.py [clip]     (default holistic_gpu_img6560, frames 100-700)
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tests import test_puppet_cpp as T  # noqa: E402

SKIP = ('Index', 'Middle', 'Ring', 'Pinky', 'Thumb', 'Toe', 'Eye', 'Jaw')


def angle(a, b):
	"""Geodesic angle (degrees) between rotation matrix stacks (..., 3, 3)."""
	tr = np.einsum('...ij,...ij->...', a, b)
	return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def run(bones, rows, cutoff, speed, depth=1.0, lead=0.0):
	e = T.CppEngine(bones, T.DEFAULTS)
	lib = e.lib()
	lib.pup_set_rotfilter.argtypes = [T.ctypes.c_void_p, T.ctypes.c_double, T.ctypes.c_double, T.ctypes.c_double]
	lib.pup_set_rotfilter(e.h, cutoff, speed, 1.0)
	lib.pup_set_depthscale.argtypes = [T.ctypes.c_void_p, T.ctypes.c_double]
	lib.pup_set_depthscale(e.h, depth)
	lib.pup_set_lead.argtypes = [T.ctypes.c_void_p, T.ctypes.c_double]
	lib.pup_set_lead(e.h, lead)
	out = []
	for r in rows:
		ch, _ = e.cook(r['tracks'], r['f'] / T.RATE)
		out.append(T._bone_matrices(ch))
	e.close()
	names = [n for n in out[0] if n.split('_')[-1] and not any(k in n for k in SKIP) and out[0][n] is not None]
	return names, np.array([[m[n] for n in names] for m in out])		# (frames, bones, 3, 3)


def main():
	clip = sys.argv[1] if len(sys.argv) > 1 else 'holistic_gpu_img6560'
	path = ROOT / 'build' / 'tracking' / f'{clip}.jsonl.gz'
	rows = [json.loads(line) for line in gzip.open(path if path.exists() else T.FIXTURES / f'{clip}.jsonl.gz', 'rt')][1:]
	rows = [r for r in rows if r.get('tracks') and not r['tracks'].startswith('error')][100:700]
	bones = T.rigs()['ybot']
	names, base = run(bones, rows, 0.0, 0.0)
	# Zero-lag reference: chordal mean over 9 frames, projected back to a rotation.
	ref = np.empty_like(base)
	for t in range(len(base)):
		s = base[max(0, t - 4):t + 5].mean(0)
		u, _, vt = np.linalg.svd(s)
		ref[t] = u @ vt
	def metrics(R):
		d = np.einsum('tbji,tbjk->tbik', R[:-1], R[1:])		# R_t^T R_{t+1}
		jit = angle(d[:-1], d[1:])							# change between consecutive turns
		err = angle(R, ref)
		return float(np.median(jit)), float(np.sqrt((err ** 2).mean()))
	print(f'{len(rows)} frames, {len(names)} bones')
	print('cutoff speed | jitter deg/frame^2 | error vs centred mean deg RMS')
	print(f'  off        | {metrics(base)[0]:.3f} | {metrics(base)[1]:.2f}')
	print('depth scale (landmark filter, rotation filter off) | jitter | error')
	for depth in (1.0, 0.7, 0.5, 0.35, 0.25):
		_, R = run(bones, rows, 0.0, 0.0, depth)
		j, e = metrics(R)
		print(f'  {depth:>4} | {j:.3f} | {e:.2f}')
	print('lead ms (rotation filter 1.5 / 2) | jitter | error vs now | error vs the pose lead ms ahead')
	fps = T.RATE
	_, R0 = run(bones, rows, 1.5, 2.0, 1.0, 0.0)
	for lead in (0, 17, 33, 50, 67, 100):
		_, R = run(bones, rows, 1.5, 2.0, 1.0, float(lead))
		j, e = metrics(R)
		k = int(round(lead / 1000.0 * fps))
		ahead = float(np.sqrt((angle(R[:len(R) - k], ref[k:]) ** 2).mean()))
		base = float(np.sqrt((angle(R0[:len(R0) - k], ref[k:]) ** 2).mean()))
		print(f'  {lead:>4} | {j:.3f} | {e:.2f} | {ahead:.2f} (no lead: {base:.2f})')
	for cutoff in (0.5, 1.0, 2.0, 4.0):
		for speed in (0.0, 1.0, 3.0, 8.0):
			_, R = run(bones, rows, cutoff, speed)
			j, e = metrics(R)
			print(f'  {cutoff:>4} {speed:>4} | {j:.3f} | {e:.2f}')


if __name__ == '__main__':
	main()
