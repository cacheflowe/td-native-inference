"""python/gnm_body.py: the skinned body against Google's own gnm.shape.gnm_numpy (tests/data/gnm_body/google.json,
written by r3f-examples' scripts/prepare-gnm-body-assets.py --test-vectors), and the Puppet CHOP's solver driving it
on the recorded Holistic tracks. Needs models/gnm_body/ and, for the second part, cpp\\Puppet\\build.cmd.

	python -m unittest tests.test_gnm_body
"""
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'python'), str(ROOT / 'tests')]

import gnm_body	# noqa: E402
import gnm_body_wear as wear	# noqa: E402
import test_puppet_cpp as puppet	# noqa: E402

FOLDER = ROOT / 'models' / 'gnm_body'
GOOGLE = ROOT / 'tests' / 'data' / 'gnm_body' / 'google.json'


def channels_for(body, turns):
	"""The solver's channels for world-aligned joint rotations."""
	names, values = [], []
	for j, bone in enumerate(body.bone_names):
		parent = np.eye(3) if body.parents[j] < 0 else body.frames[body.parents[j]]
		names += [f'{bone}_r{a}' for a in 'xyz']
		values += list(gnm_body.matrix_euler(parent.T @ turns[j] @ body.frames[j]))
	return names, values


def rest_bones(body):
	return {r[0]: {'parent': r[1] or None, 't': [float(v) for v in r[2:5]], 'r': [float(v) for v in r[5:8]]}
		for r in body.rest_rows()[1:]}


@unittest.skipUnless((FOLDER / 'gnm_body.json').exists(), 'models/gnm_body/ is not here')
class Model(unittest.TestCase):
	@classmethod
	def setUpClass(cls):
		cls.body = gnm_body.GNMBody(str(FOLDER))

	def setUp(self):
		self.body.set_joints(self.body.joint_template)

	def test_matches_google(self):
		data = json.loads(GOOGLE.read_text())
		at, capped = np.array(data['indices']), np.array(data['cappedWeight'])
		for case in data['cases']:
			rest, joints = self.body.bake(case['identity'])
			self.body.set_joints(joints)
			np.testing.assert_allclose(joints, case['joints'], atol=1e-5)
			r = np.array(case['rotations'])
			angle = np.linalg.norm(r, axis=1)
			turns = gnm_body.axis_angle(r / np.maximum(angle, 1e-12)[:, None], angle)
			m = self.body.matrices(*channels_for(self.body, turns), move_roll=False)
			error = np.linalg.norm(self.body.positions(rest, m, case['expression'])[at] - case['positions'], axis=1) * 1000
			with self.subTest(case['name'], exact=error[capped == 0].max(), capped=error[capped > 0].max()):
				self.assertLess(error[capped == 0].max(), 0.1)	# mm
				self.assertLess(error[capped > 0].max(), 6)	# more than 4 influences

	def test_rest_is_identity(self):
		m = self.body.matrices([], [])
		np.testing.assert_allclose(m, np.broadcast_to(np.eye(3, 4), m.shape), atol=1e-5)

	def test_forearm_roll_moves_to_the_hand(self):
		"""The hand stays, the elbow end of the forearm loses the roll, the helpers spread it."""
		turns = np.broadcast_to(np.eye(3), (self.body.J, 3, 3)).copy()
		elbow = self.body.at['left_elbow']
		axis = self.body.frames[elbow, :, 2]
		turns[elbow] = gnm_body.axis_angle([axis], [1.2])[0]
		channels = channels_for(self.body, turns)
		plain, moved = self.body.matrices(*channels, move_roll=False), self.body.matrices(*channels)
		names = self.body.manifest['rig']['names']
		np.testing.assert_allclose(moved[names.index('left_hand')], plain[names.index('left_hand')], atol=1e-5)
		rolls = [gnm_body.twist_angle(moved[[names.index(n)], :, :3], axis[None])[0]
			for n in ['left_elbow'] + [f'left_elbow_twist_{i}' for i in (1, 2, 3)]]
		np.testing.assert_allclose(rolls, [0, 0.3, 0.6, 0.9], atol=1e-6)

	def test_height(self):
		for height in (1.5, 1.748, 2.0):
			rest, _ = self.body.bake(self.body.identity(height=height))
			self.assertAlmostEqual(float(rest[:, 1].max()), height, delta=0.01)

	def test_face(self):
		w, gaze = gnm_body.face_weights({'jawOpen': 0.75, 'mouthSmileLeft': 0.5, 'eyeLookOutLeft': 1.0}, self.body.shape_names)
		at = self.body.shape_names.index
		self.assertAlmostEqual(w[at('jaw_drop')], 1)
		self.assertAlmostEqual(w[at('lip_corner_puller_l')], 0.5)
		self.assertGreater(gaze[0][0], 0)
		w, _ = gnm_body.face_weights({'mouthSmileLeft': 0.5}, self.body.shape_names, mirror=True)
		self.assertAlmostEqual(w[at('lip_corner_puller_r')], 0.5)
		self.assertAlmostEqual(w[at('lip_corner_puller_l')], 0)


@unittest.skipUnless((FOLDER / 'gnm_body.json').exists() and puppet.DLL.exists(), 'needs the model and puppet_replay.dll')
class Solver(unittest.TestCase):
	"""The Puppet CHOP's solver on GNM's rest pose table."""
	@classmethod
	def setUpClass(cls):
		cls.body = gnm_body.GNMBody(str(FOLDER))
		cls.bones = rest_bones(cls.body)

	def solves(self, clip, settings):
		engine = puppet.CppEngine(self.bones, settings)
		self.assertEqual(engine.kind, 1)
		try:
			for time, text in puppet.frames(clip):
				channels, warning = engine.cook(text, time)
				if text and 'pose_left_shoulder_wx' in text and not warning:
					yield text, channels
		finally:
			engine.close()

	def drawn(self, channels):
		"""Joint positions as the mesh shows them: each joint moved by its own bone's skinning matrix."""
		m = self.body.matrices([n for n, _ in channels], [v for _, v in channels])
		return np.einsum('jab,jb->ja', m[:64, :, :3], self.body.rest) + m[:64, :, 3]

	def test_mesh_follows_the_solver(self):
		"""The skinning lands on the solver's own forward kinematics, Match Proportions included."""
		checked = 0
		for match in (0.0, 1.0):
			for i, (_, channels) in enumerate(self.solves('holistic_gpu_dancer', dict(puppet.DEFAULTS, match=match))):
				if i % 20:
					continue
				posed = puppet._posed(self.bones, channels)
				error = np.abs(self.drawn(channels) - np.array([posed[n] for n in self.body.bone_names]))
				self.assertLess(error.max(), 1e-6)
				checked += 1
		self.assertGreaterEqual(checked, 4)

	def test_lands_on_the_person(self):
		out = {}
		for match in (0.0, 1.0):
			out[match] = self.reprojection(dict(puppet.DEFAULTS, match=match, smoothing=0.0))
		print(f'\nmedian px from the keypoints (1280 wide): own proportions {out[0.0]:.1f}, matched {out[1.0]:.1f}')
		self.assertLess(out[1.0], out[0.0])
		self.assertLess(out[1.0], 20)

	def reprojection(self, settings, clip='holistic_gpu_dancer'):
		tan_h = math.tan(math.radians(settings['fov']) / 2)
		tan_v = tan_h * puppet.IMAGE[1] / puppet.IMAGE[0]
		errors = []
		for i, (text, channels) in enumerate(self.solves(clip, settings)):
			if i < 20:
				continue
			lines = [line.split('\t') for line in text.splitlines()]
			row = dict(zip(lines[0], lines[1]))
			at = self.drawn(channels)
			for mp, bone in puppet.PLACE_JOINTS:
				if float(row.get(f'pose_{mp}_conf', 0) or 0) < 0.5:
					continue
				x, y, z = at[self.body.bone_names.index(bone.replace('mixamorig_', ''))]
				u, v = 0.5 + 0.5 * x / (-z * tan_h), 0.5 + 0.5 * y / (-z * tan_v)
				errors.append(math.hypot((u - float(row[f'pose_{mp}_x'])) * puppet.IMAGE[0], (v - float(row[f'pose_{mp}_y'])) * puppet.IMAGE[1]))
		return float(np.median(errors))


@unittest.skipUnless((FOLDER / 'gnm_body.json').exists(), 'models/gnm_body/ is not here')
class Wear(unittest.TestCase):
	@classmethod
	def setUpClass(cls):
		cls.body = gnm_body.GNMBody(str(FOLDER))
		cls.rest, cls.joints = cls.body.bake(cls.body.identity(height=1.75))

	def test_band_stays_off_the_skin(self):
		skin = np.unique(self.body.triangles[self.body.part_index()[self.body.triangles[:, 0]] == 8])
		n = wear.normals(self.rest, self.body.triangles)
		for route in wear.ROUTES:
			p = wear.band_path(self.body, self.rest, self.joints, route, skin_normals=n)
			at, d = wear._nearest(p['points'], self.rest[skin].astype(float))
			with self.subTest(route, points=len(p['points'])):
				self.assertLess(len(p['points']), wear.MAX_POINTS)
				outside = ((p['points'] - self.rest[skin[at[:, 0]]]) * n[skin[at[:, 0]]]).sum(1)
				self.assertGreater(outside.min(), 0.005)	# m
				self.assertLess(np.sqrt(d[:, 0]).max(), 0.12)
				np.testing.assert_allclose(p['weights'].sum(1), 1, atol=1e-6)
				# letters stand up on the torso: N x T
				t = np.gradient(p['points'], axis=0)
				self.assertGreater(np.median(np.cross(p['normals'], t)[:60, 1]), 0)

	def test_plants_root_on_clothes_only(self):
		spots = wear.plant_spots(self.body)
		where, how = wear.plant_textures(self.body, spots, self.rest, self.joints, 'feet')
		root = np.einsum('nk,nkc->nc', spots['bary'], self.rest[spots['triangle']])
		self.assertLess(root[:, 1].max(), self.joints[self.body.at['head'], 1])
		low = where.reshape(-1, 4)[root[:, 1] < 0.3, 3].mean()
		self.assertLess(low, where.reshape(-1, 4)[root[:, 1] > 1.2, 3].mean())	# feet up
		for kind in ('flowers', 'crystals', 'tendrils'):
			p, n, k = wear.plant(kind)
			self.assertEqual(len(p) % 3, 0)
			self.assertLess(np.abs(np.linalg.norm(n, axis=1) - 1).max(), 1e-3)


def _spine(body, channels):
	"""Hips to chest, the left collarbone's and the chest's turns, and how far the left arm is above its rest pose."""
	names, values = zip(*channels)
	m = body.matrices(names, values)
	rig = body.manifest['rig']['names']
	up = m[rig.index('spine_3'), :, :3] @ [0, 1, 0]
	chest = m[rig.index('spine_3'), :, :3]
	arm = wear._unit(body.rest[body.at['left_elbow']] - body.rest[body.at['left_arm']])
	lift = math.asin((chest.T @ m[rig.index('left_arm'), :, :3] @ arm)[1]) - math.asin(arm[1])
	return up, m[rig.index('left_shoulder'), :, :3], chest, lift


@unittest.skipUnless((FOLDER / 'gnm_body.json').exists(), 'models/gnm_body/ is not here')
class Corrections(unittest.TestCase):
	def test_lean_and_collarbone(self):
		body = gnm_body.GNMBody(str(FOLDER))
		base = {'hand': 'body', 'mirror': False, 'placement': 'center', 'fov': 50.0, 'smoothing': 0.0, 'cutoff': 0.0, 'speed': 0.0,
			'slope': 1.0, 'limits': False, 'twist': 0.0, 'relax': False}
		lean, clavicle = 0.2, 0.25
		def compare(clip, fix, measure):
			engines = [puppet.CppEngine(rest_bones(body), {**base, 'fix': f}) for f in ((0.0, 0.0, 0.0), fix)]
			out = []
			for time, text in puppet.frames(clip):
				cooks = [e.cook(text, time) for e in engines]
				if not cooks[0][1] and cooks[0][0]:
					plain, fixed = (_spine(body, c[0]) for c in cooks)
					if abs(plain[0][1] - 1) > 1e-6:	# someone is tracked
						out.append(measure(plain, fixed))
			return np.array(out)
		angle = lambda c: math.acos(np.clip(c, -1, 1))
		turned = compare('holistic_gpu_dancer', (lean, 0.0, 0.0), lambda a, b: (angle(a[0] @ b[0]), b[0][2] - a[0][2]))
		self.assertAlmostEqual(float(np.median(turned[:, 0])), lean, delta=0.06)
		self.assertLess(np.median(turned[:, 1]), 0)	# away from the camera
		collar = compare('holistic_gpu_chestup', (0.0, clavicle, 0.0), 
			lambda a, b: (angle((np.trace(b[2].T @ b[1]) - 1) / 2), a[3]))
		self.assertGreater(collar[:, 1].max(), 0.3)	# someone raises the left arm
		np.testing.assert_allclose(collar[:, 0], clavicle * np.maximum(0, collar[:, 1]), atol=0.01)


if __name__ == '__main__':
	unittest.main()
