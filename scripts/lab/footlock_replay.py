"""Foot Lock on a recorded tracks fixture (the C++ solver through puppet_replay.dll): foot slide while
a foot is locked, with Foot Lock off and on. Prints one line per rig/clip.

	python scripts/lab/footlock_replay.py [clip]      (default holistic_gpu_dancer)
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPEED = 0.3
DEPTH = 1.0
LEAD = 0.0
LEGIK = 1
sys.path.insert(0, str(ROOT))
from tests import test_puppet_cpp as T  # noqa: E402


def cook_clip(bones, clip, foot, floor_auto=True):
	eng = T.CppEngine(bones, T.DEFAULTS)
	lib = eng.lib()
	lib.pup_set_lead.argtypes = [T.ctypes.c_void_p, T.ctypes.c_double]
	lib.pup_set_lead(eng.h, LEAD)
	lib.pup_set_footlock.argtypes = [T.ctypes.c_void_p, T.ctypes.c_int, T.ctypes.c_int, T.ctypes.c_double, T.ctypes.c_double, T.ctypes.c_int]
	lib.pup_set_depthscale.argtypes = [T.ctypes.c_void_p, T.ctypes.c_double]
	lib.pup_set_depthscale(eng.h, DEPTH)
	lib.pup_set_footlock(eng.h, int(foot), int(floor_auto), 0.0, SPEED, LEGIK)
	rows = [json.loads(line) for line in gzip.open((ROOT / 'build' / 'tracking' / f'{clip}.jsonl.gz') if (ROOT / 'build' / 'tracking' / f'{clip}.jsonl.gz').exists() else (T.FIXTURES / f'{clip}.jsonl.gz'), 'rt')][1:]
	out = []
	for r in rows:
		if not r.get('tracks') or r['tracks'].startswith('error'):
			continue
		channels, _ = eng.cook(r['tracks'], r['f'] / T.RATE)
		out.append((r['f'] / T.RATE, channels))
	eng.close()
	return out


def main():
	clip = sys.argv[1] if len(sys.argv) > 1 else 'holistic_gpu_dancer'
	for rig_name, bones in T.rigs().items():
		if rig_name.startswith('hand'):
			continue
		off = cook_clip(bones, clip, False)
		on = cook_clip(bones, clip, True)
		names = {s: [n for n in bones if n.endswith(f'{s}ToeBase')] or [n for n in bones if n.endswith(f'{s}Foot')]
			for s in ('Left', 'Right')}
		# Simple two-pass: the lock mask from the 'on' run, slide measured in both.
		mask = {'Left': [], 'Right': []}
		for _, ch in on:
			d = dict(ch)
			mask['Left'].append(d.get('lock_l', 0) > 0.5)
			mask['Right'].append(d.get('lock_r', 0) > 0.5)
		report = [f'{rig_name}/{clip}: {len(on)} solves']
		for label, run in (('off', off), ('on', on)):
			for side in ('Left', 'Right'):
				pts = np.array([T._posed(bones, ch)[names[side][0]] for _, ch in run])
				m = np.array(mask[side])
				step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
				both = m[1:] & m[:-1]
				report.append(f'{label} {side[0]}: locked {int(m.sum())}, slide {step[both].sum():.1f}')
		print(' | '.join(report))


if __name__ == '__main__':
	main()
