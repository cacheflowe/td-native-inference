"""bone_map.auto_map: a humanoid rig's bones onto Mixamo's names from their rest positions.

	python -m unittest tests.test_bone_map

The synthetic Mixamo T-pose (test_puppet_cpp's SPEC) is renamed to opaque names, given helper bones
and IK controls, or turned to face -Z, and must map back. build/skeletons.json (dumped from the lab's
FBX COMPs; the characters aren't committed) adds the Y Bot and the FIT reference rig when present.
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
sys.path.insert(0, str(ROOT / 'tests'))

import bone_map  # noqa: E402
from test_puppet_cpp import SPEC  # noqa: E402

P = bone_map.PREFIX


def opaque(spec):
	"""SPEC with every bone renamed jnt_<i>: nothing to go on but positions. Returns (bones, {new: Mixamo})."""
	names = {n: f'jnt_{i}' for i, (n, _, _) in enumerate(spec)}
	bones = [{'name': names[n], 'parent': names[p] if p else '', 'pos': list(pos)} for n, p, pos in spec]
	return bones, {names[n]: P + n for n, _, _ in spec}


class AutoMap(unittest.TestCase):
	def test_opaque_names(self):
		bones, expected = opaque(SPEC)
		mapping, notes = bone_map.auto_map(bones)
		self.assertEqual(mapping, expected)
		self.assertEqual(notes, [])

	def test_helpers_and_controls(self):
		"""A zero-length null above each thigh, an extra spine bone and a separate IK control tree."""
		bones, expected = opaque(SPEC)
		by = {b['name']: b for b in bones}
		inverse = {v[len(P):]: k for k, v in expected.items()}
		for side in ('Left', 'Right'):
			up = by[inverse[side + 'UpLeg']]
			bones.append({'name': side + '_leg_null', 'parent': up['parent'], 'pos': list(up['pos'])})
			up['parent'] = side + '_leg_null'
		spine1 = by[inverse['Spine1']]
		bones.append({'name': 'spine_extra', 'parent': spine1['name'], 'pos': [0, 128, -1]})
		by[inverse['Spine2']]['parent'] = 'spine_extra'
		bones += [{'name': 'ctrl_root', 'parent': '', 'pos': [0, 0, 0]},
			{'name': 'ctrl_foot_L', 'parent': 'ctrl_root', 'pos': [9, -5, 0]},
			{'name': 'ctrl_hand_L', 'parent': 'ctrl_root', 'pos': [120, 145, 0]}]
		mapping, _ = bone_map.auto_map(bones)
		for side in ('Left', 'Right'):	# the null sits on the thigh: the first of the pair carries it
			expected[side + '_leg_null'] = expected.pop(inverse[side + 'UpLeg'])
		self.assertEqual(mapping, expected)

	def test_facing_minus_z(self):
		turned = [(n, p, (-pos[0], pos[1], -pos[2])) for n, p, pos in SPEC]
		bones, expected = opaque(turned)
		mapping, notes = bone_map.auto_map(bones)
		self.assertEqual(mapping, expected)
		self.assertTrue(any('-Z' in n for n in notes))

	def test_no_body(self):
		mapping, notes = bone_map.auto_map([{'name': 'a', 'parent': '', 'pos': [0, 0, 0]}])
		self.assertEqual(mapping, {})
		self.assertTrue(notes)


DUMP = ROOT / 'build' / 'skeletons.json'


@unittest.skipUnless(DUMP.exists(), 'build/skeletons.json not dumped')
class DumpedRigs(unittest.TestCase):
	def bones(self, name):
		rigs = json.loads(DUMP.read_text())
		if name not in rigs:
			self.skipTest(name)
		return [b for b in rigs[name] if b['type'] == 'nullCOMP']

	def test_ybot_maps_onto_itself(self):
		mapping, notes = bone_map.auto_map(self.bones('ybot'))
		self.assertEqual(len(mapping), 65)
		self.assertEqual({k: v for k, v in mapping.items() if k != v}, {})
		self.assertEqual(notes, [])

	def test_fit_reference(self):
		mapping, notes = bone_map.auto_map(self.bones('261119_FitReference_01'))
		expect = {'Spine_IK_00_jnt': 'Hips', 'Spine_IK_04_jnt': 'Spine2', 'L_Hip_jnt': 'LeftUpLeg',
			'R_Knee_jnt': 'RightLeg', 'L_IK_Shoulder_jnt': 'LeftArm', 'R_IK_Elbow_jnt': 'RightForeArm',
			'L_IK_Hand_jnt': 'LeftHand', 'L_IK_Finger_Index_Middle_jnt': 'LeftHandIndex1',
			'R_IK_Finger_Pinky_Tip_jnt': 'RightHandPinky4', 'Head_null': 'Head'}
		self.assertEqual({k: mapping.get(k) for k in expect}, {k: P + v for k, v in expect.items()})
		self.assertEqual(notes, [])


if __name__ == '__main__':
	unittest.main()
