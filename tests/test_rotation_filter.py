"""The rotation filter (C++ RotationFilter via puppet_replay.dll) on the recorded dancer tracks: it must
lower the bones' angular jitter, keep every rotation a proper rotation, and be off at cutoff 0.
Sweep for tuning: scripts/lab/rotfilter_sweep.py. Build first: cpp/Puppet/build.cmd.

	python -m unittest tests.test_rotation_filter
"""
import gzip
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts' / 'lab'))
from tests import test_puppet_cpp as T  # noqa: E402

import rotfilter_sweep as S  # noqa: E402


class RotationFilterTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls):
		if not T.DLL.exists():
			raise unittest.SkipTest('build cpp/Puppet first')
		rows = [json.loads(line) for line in gzip.open(T.FIXTURES / 'holistic_gpu_dancer.jsonl.gz', 'rt')][1:]
		cls.rows = [r for r in rows if r.get('tracks') and not r['tracks'].startswith('error')]
		cls.bones = T.rigs()['synthetic']

	def jitter(self, R):
		d = np.einsum('tbji,tbjk->tbik', R[:-1], R[1:])
		return float(np.mean(S.angle(d[:-1], d[1:])))

	def test_lowers_jitter(self):
		_, off = S.run(self.bones, self.rows, 0.0, 0.0)
		_, on = S.run(self.bones, self.rows, 1.5, 2.0)
		self.assertLess(self.jitter(on), 0.9 * self.jitter(off))

	def test_rotations_stay_rotations(self):
		_, on = S.run(self.bones, self.rows, 1.5, 2.0)
		self.assertTrue(np.isfinite(on).all())
		eye = np.einsum('tbij,tbkj->tbik', on, on)
		self.assertLess(float(np.abs(eye - np.eye(3)).max()), 1e-6)

	def test_off_is_unchanged(self):
		_, a = S.run(self.bones, self.rows, 0.0, 5.0)
		_, b = S.run(self.bones, self.rows, 0.0, 0.0)
		self.assertTrue(np.array_equal(a, b))


if __name__ == '__main__':
	unittest.main()
