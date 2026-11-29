"""The C++ foot lock (cpp/Puppet/src/FootLock.cpp, via puppet_replay.dll) on a synthetic walk with known
planted frames: it must lock stance feet, hold them still, never lock a lifted foot, release without a
pop and keep the pelvis drop bounded. Build first: cpp\\Puppet\\build.cmd.

	python -m unittest tests.test_foot_lock
"""
import ctypes
import math
import unittest
from pathlib import Path

import numpy as np

DLL = Path(__file__).resolve().parents[1] / 'cpp' / 'Puppet' / 'build' / 'puppet_replay.dll'
RATE = 60.0
REACH = 0.88


def load():
	lib = ctypes.CDLL(str(DLL))
	lib.fl_create.restype = ctypes.c_void_p
	lib.fl_destroy.argtypes = [ctypes.c_void_p]
	lib.fl_update.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
		ctypes.POINTER(ctypes.c_double)]
	return lib


def walk(seconds=6.0, drift=0.03, noise=0.0005, seed=1):
	"""Soles (frames, 2, 3) and the truth: True where a foot is on the ground. 1 s gait cycle, 60% stance,
	a 0.6 m stride; the estimate drifts `drift` m/s along the walking direction while planted."""
	rng = np.random.default_rng(seed)
	n = int(seconds * RATE)
	soles = np.zeros((n, 2, 3))
	planted = np.zeros((n, 2), bool)
	hips = np.zeros((n, 2, 3))
	speed = 0.6 / 1.0 / 0.6 * 0.6	# body speed: stride / cycle = 0.6 m/s... per foot step 0.6 m per 1 s
	for i in range(n):
		t = i / RATE
		for foot in range(2):
			phase = (t / 1.0 + 0.5 * foot) % 1.0
			cycle = int(t / 1.0 + 0.5 * foot)
			x0 = 0.6 * cycle * 2 - (0.0 if foot == 0 else 0.0)
			if phase < 0.6:	# stance: fixed in the world, drifting a little
				x, y, planted[i, foot] = x0 + drift * (phase * 1.0), 0.01, True
			else:	# swing: forward 1.2 m (two steps of the other foot), lifted 10 cm
				s = (phase - 0.6) / 0.4
				ease = s * s * (3 - 2 * s)
				x, y = x0 + drift * 0.6 + 1.2 * ease, 0.01 + 0.10 * math.sin(math.pi * s)
			soles[i, foot] = (x + (0.1 if foot else -0.1) * 0, y, 0.09 if foot else -0.09)
		mid = soles[i, :, 0].mean()
		hips[i] = [(mid, 0.88, 0.09), (mid, 0.88, -0.09)]
	soles += rng.normal(0, noise, soles.shape)
	return soles, hips, planted


def run(soles, hips, enabled=1, dts=None):
	lib = load()
	h = lib.fl_create()
	out = (ctypes.c_double * 11)()
	res = []
	for i in range(len(soles)):
		frame = np.concatenate([np.concatenate([soles[i, f], hips[i, f], [REACH]]) for f in range(2)])
		arr = (ctypes.c_double * 14)(*frame)
		lib.fl_update(h, 1 / RATE if dts is None else dts[i], enabled, arr, out)
		res.append(list(out))
	lib.fl_destroy(h)
	return np.array(res)


class FootLockTest(unittest.TestCase):
	@classmethod
	def setUpClass(cls):
		if not DLL.exists():
			raise unittest.SkipTest('build cpp/Puppet first')

	def setUp(self):
		self.soles, self.hips, self.planted = walk()
		self.r = run(self.soles, self.hips)
		self.locked = self.r[:, [1, 6]] > 0.5
		self.target = np.stack([self.r[:, 3:6], self.r[:, 8:11]], axis=1)

	def test_locks_most_of_the_stance(self):
		warm = slice(int(2 * RATE), None)	# past the first cycle
		stance = self.planted[warm]
		self.assertGreater((self.locked[warm] & stance).sum() / stance.sum(), 0.6)

	def test_locks_through_jitter(self):
		# 1.5 mm of jitter per frame at 60 Hz (the lock needs a pre-filtered input: ~3 mm defeats it).
		soles, hips, planted = walk(noise=0.0015)
		locked = run(soles, hips)[:, [1, 6]] > 0.5
		self.assertGreater((locked[120:] & planted[120:]).sum() / planted[120:].sum(), 0.6)
		self.assertEqual(int((locked & (soles[:, :, 1] > 0.07)).sum()), 0)

	def test_never_locks_a_lifted_foot(self):
		lifted = self.soles[:, :, 1] > 0.07
		self.assertEqual(int((self.locked & lifted).sum()), 0)

	def test_locked_foot_holds_still(self):
		# Within one lock, the target doesn't follow the input's drift / noise.
		worst = 0.0
		for foot in range(2):
			run_start = None
			for i in range(1, len(self.locked)):
				settled = self.locked[i, foot] and self.locked[i - 1, foot] and i - (run_start or i) > 0.2 * RATE
				if self.locked[i, foot] and not self.locked[i - 1, foot]:
					run_start = i
				if settled:
					worst = max(worst, float(np.linalg.norm(self.target[i, foot] - self.target[i - 1, foot])))
		self.assertLess(worst, 1e-4)

	def test_no_pop_at_lock_or_release(self):
		step = np.linalg.norm(np.diff(self.soles, axis=0), axis=2)
		jump = np.linalg.norm(np.diff(self.target, axis=0), axis=2)
		# The target never jumps more than the foot itself can move in a frame, plus a margin.
		self.assertLess(float((jump - 1.5 * step).max()), 0.01)

	def test_pelvis_bounded(self):
		shift = self.r[:, 0]
		self.assertLessEqual(float(shift.max()), 1e-9)
		self.assertGreaterEqual(float(shift.min()), -0.04 - 1e-9)

	def test_disabled_never_locks(self):
		r = run(self.soles, self.hips, enabled=0)
		self.assertEqual(int((r[:, [1, 6]] > 0.5).sum()), 0)

	def test_gap_resets(self):
		dts = np.full(len(self.soles), 1 / RATE)
		dts[200] = 1.0
		r = run(self.soles, self.hips, dts=dts)
		self.assertTrue(np.isfinite(r).all())


if __name__ == '__main__':
	unittest.main()
