"""Google's GNM Body v4 (a parametric human: body, hands, face, eyes, teeth, tongue) as a puppet for the Puppet CHOP.

The solver (cpp/Puppet) turns tracked landmarks into bone rotations for any rig given as a rest pose table, so this
module only holds what is particular to GNM: the model file, the body's shape, the rest pose table (GNM's joints
under Mixamo's names), one skinning matrix per bone from the solver's channels, and the 68 face shapes from
MediaPipe's blendshapes. No TouchDesigner in here: tests/test_gnm_body.py checks it against Google's own code.

The model files (models/gnm_body/, 48 MB) are the ones r3f-examples' body puppet reads, made there by
scripts/prepare-gnm-body-assets.py. Units are metres, +y up, the body faces +z, its left is +x, feet on y = 0. The
rest pose is an A-pose.

A pose is 64 control joints plus 24 helpers that spread a limb's roll along it (no candy-wrapper wrists). GNM keeps
the forearm's roll in the HAND joint and the helpers read it there; the solver rolls the forearm bone itself, so
matrices() moves that roll down to the hand. The hand and all below it stay where the solver put them.
"""
import json
import os

import numpy as np

FOLDER = 'models/gnm_body'
FILES = ('gnm_body.json', 'gnm_body_core.bin', 'gnm_body_shape.bin', 'gnm_body_face.bin')
GRID = 193  # 193^2 = 37249 >= 37105 vertices: vertex v is texel (v % GRID, v // GRID)
BONES = 88
SHAPES = 68
_TYPES = {'float32': np.float32, 'float16': np.float16, 'uint16': np.uint16, 'uint32': np.uint32}
PARTS = {'skel': 'core', 'body': 'shape', 'hand': 'shape', 'eyes': 'shape', 'face': 'face', 'teeth': 'face'}
HEIGHT_SIGMA = 0.01  # m

_TORSO = {'hips': 'Hips', 'spine_1': 'Spine', 'spine_2': 'Spine1', 'spine_3': 'Spine2', 'neck': 'Neck', 'head': 'Head'}
_LIMBS = {'shoulder': 'Shoulder', 'arm': 'Arm', 'elbow': 'ForeArm', 'hand': 'Hand', 'leg': 'UpLeg', 'knee': 'Leg',
	'foot': 'Foot', 'toe_base': 'ToeBase'}


def mixamo_name(joint):
	"""GNM's joint name -> the Mixamo name the solver looks for (left_hand_index_1 -> LeftHandIndex1)."""
	if joint in _TORSO:
		return _TORSO[joint]
	side, _, rest = joint.partition('_')
	if rest in _LIMBS:
		return side.capitalize() + _LIMBS[rest]
	return side.capitalize() + ''.join(w.capitalize() for w in rest.split('_'))  # fingers, eyes


def euler_matrices(degrees):
	"""(n, 3) Euler angles as TouchDesigner's xyz order (Rz Ry Rx) -> (n, 3, 3)."""
	a = np.radians(np.asarray(degrees, float))
	(cx, cy, cz), (sx, sy, sz) = np.cos(a).T, np.sin(a).T
	return np.stack([cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx,
		sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx, -sy, cy * sx, cy * cx], -1).reshape(-1, 3, 3)


def matrix_euler(m):
	"""One rotation matrix -> TouchDesigner's xyz Euler degrees."""
	s = -m[2, 0]
	if abs(s) < 0.99999:
		out = np.arctan2(m[2, 1], m[2, 2]), np.arcsin(s), np.arctan2(m[1, 0], m[0, 0])
	else:
		out = np.arctan2(-m[1, 2], m[1, 1]), np.copysign(np.pi / 2, s), 0.0
	return np.degrees(out)


def axis_angle(axis, angle):
	"""(n, 3) unit axes, (n,) radians -> (n, 3, 3)."""
	x, y, z = np.asarray(axis, float).T
	c, s = np.cos(angle), np.sin(angle)
	k = 1 - c
	return np.stack([c + x * x * k, x * y * k - z * s, x * z * k + y * s, y * x * k + z * s, c + y * y * k, y * z * k - x * s,
		z * x * k - y * s, z * y * k + x * s, c + z * z * k], -1).reshape(-1, 3, 3)


def twist_angle(m, axis):
	"""How far each rotation in m (n, 3, 3) turns about its axis (n, 3): the twist of its swing-twist split."""
	w = 1 + np.trace(m, axis1=1, axis2=2)
	v = np.stack([m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], -1)
	angle = 2 * np.arctan2((v * axis).sum(-1), w)  # both parts of the quaternion times 4w, w >= 0
	return np.where(w < 1e-9, 0.0, angle)


class Channels:
	"""Which of the solver's channels go where: worked out once per channel list, then a cook is array indexing."""

	def __init__(self, body, names):
		self.names = names if isinstance(names, tuple) else tuple(names)
		at = {n: i for i, n in enumerate(names)}

		def pick(axes):
			return np.array([[at.get(f'{b}_{a}', -1) for a in axes] for b in body.bone_names])

		self.r, self.s, self.t = pick(('rx', 'ry', 'rz')), pick(('sx', 'sy', 'sz')), pick(('tx', 'ty', 'tz'))
		self.pt, self.ps = pick(('ptx', 'pty', 'ptz')), pick(('psx', 'psy', 'psz'))
		self.root = np.array([at.get(f'root_{a}', -1) for a in ('tx', 'ty', 'tz')])

	@staticmethod
	def read(values, index, default):
		return np.where(index >= 0, values[index], default)


class GNMBody:
	def __init__(self, folder=FOLDER):
		self.folder = folder
		with open(os.path.join(folder, 'gnm_body.json')) as f:
			self.manifest = m = json.load(f)
		self.blocks = {}
		self._views = {}
		self._load('core')
		core = self._views['core']
		self.V = m['vertexCount']
		self.joints = m['jointNames']
		self.parents = np.array(m['jointParents'])
		self.J = len(self.joints)
		self.at = {n: i for i, n in enumerate(self.joints)}
		self.bone_names = [mixamo_name(n) for n in self.joints]
		self.template, self.triangles = core['template'], core['triangles'].astype(np.int64)
		self.skin_index, self.skin_weight = core['skinIndex'], core['skinWeight']
		self.joint_template, self.joint_basis = core['jointTemplate'].astype(float), core['jointIdentityBasis'].astype(float)
		self.frames = core['boneFrames'].astype(float)  # columns: 1 the flexion axis, 2 along the bone
		self.pca = core['skeletalPca'].astype(float)
		self.shape_names = m['expressionNames']
		self.regions = {}
		for i, n in enumerate(m['identityNames']):
			first, count = self.regions.get(n.split('_')[0], (i, 0))
			self.regions[n.split('_')[0]] = (first, count + 1)

		rig = m['rig']
		self.control = np.array(rig['control'])
		driver = np.array(rig['twistDriver'])
		self.twisted = np.nonzero(driver >= 0)[0]
		self.driver = driver[self.twisted]
		self.twist_scale = np.array(rig['twistFraction'])[self.twisted] - (self.driver == self.control[self.twisted])
		self.twist_axis = self.frames[self.control[self.twisted], :, 2]
		self.fore = np.array([self.at['left_elbow'], self.at['right_elbow']])
		self.hands = np.array([self.at['left_hand'], self.at['right_hand']])
		self.eyes = [self.at['left_eye'], self.at['right_eye']]
		self.levels = self._levels()
		self._channels = None
		self.set_joints(self.joint_template)

	def _levels(self):
		"""Joints by depth, so forward kinematics runs a level at a time (13 steps, not 64)."""
		depth = np.zeros(self.J, int)
		for j in self._order():
			if self.parents[j] >= 0:
				depth[j] = depth[self.parents[j]] + 1
		return [np.nonzero(depth == d)[0] for d in range(depth.max() + 1)]

	def _order(self):
		done, order = {-1}, []
		while len(order) < self.J:
			for j in range(self.J):
				if j not in done and self.parents[j] in done:
					done.add(j)
					order.append(j)
		return order

	# ---- the model file

	def _load(self, part):
		if part in self._views:
			return
		f = self.manifest['files'][part]
		raw = np.fromfile(os.path.join(self.folder, f['file']), np.uint8)
		self._views[part] = views = {}
		for name, v in f['views'].items():
			t, size = _TYPES[v['dtype']], int(np.prod(v['shape']))
			views[name] = np.frombuffer(raw, t, size, v['offset']).reshape(v['shape'])
		self.blocks[part] = [(b['first'], b['count'], views[b['key'] + '.vertices'], views[b['key'] + '.deltas']) for b in f['blocks']]

	# ---- the body's shape (once per change)

	def identity(self, height=None, weight=0.0, build=0.0, skel=None):
		"""352 coefficients: bone lengths for a height in metres (they change together the way real people's do),
		and the first two soft-tissue components."""
		beta = np.zeros(len(self.manifest['identityNames']))
		if skel is not None:
			beta[:self.pca.shape[0]] = skel
		elif height:
			beta[:self.pca.shape[0]] = self.skeleton_for(height)
		first = self.regions['body'][0]
		beta[first], beta[first + 1] = weight, build
		return beta

	def skeleton_for(self, height):
		"""The most likely bone lengths of someone this tall: latents ~ N(0, 1), crown height linear in them."""
		crown = int(np.argmax(self.template[:, 1]))
		per_bone = np.zeros(self.pca.shape[0])
		for first, _, vertices, deltas in self.blocks['core']:
			hit = np.nonzero(vertices == crown)[0]
			if len(hit):
				per_bone[first] = deltas[0, hit[0], 1]
		a = self.pca @ per_bone
		z = a * (height - self.template[crown, 1]) / (a @ a + HEIGHT_SIGMA ** 2)
		return z @ self.pca

	def bake(self, beta):
		"""Rest vertices and joints of an identity; loads the shape / face files it needs."""
		beta = np.asarray(beta, float)
		for region, (first, count) in self.regions.items():
			if np.any(beta[first:first + count]):
				self._load(PARTS[region])
		out = self.template.astype(np.float32).copy()
		for blocks in self.blocks.values():
			for first, count, vertices, deltas in blocks:
				for c in np.nonzero(beta[first:first + count])[0]:
					out[vertices] += np.float32(beta[first + c]) * deltas[c]
		return out, self.joint_template + np.tensordot(beta, self.joint_basis, 1)

	def set_joints(self, joints):
		"""The rest joints the pose works from (bake's)."""
		self.rest = joints = np.asarray(joints, float)
		p = self.parents
		root = p < 0
		frames = np.where(root[:, None, None], np.eye(3), self.frames[p])
		self.local_rest = np.einsum('jba,jbc->jac', frames, self.frames)
		self.local_t = np.einsum('jba,jb->ja', frames, joints - np.where(root[:, None], 0.0, joints[p]))
		self.rest_euler = np.array([matrix_euler(m) for m in self.local_rest])

	def rest_rows(self):
		"""The Puppet CHOP's Rest Pose table. Bones rest in GNM's bone frames, not at identity: Match Proportions
		stretches a bone along one of its own axes, which has to run along the limb."""
		rows = [['name', 'parent', 'tx', 'ty', 'tz', 'rx', 'ry', 'rz', 's']]
		for j, name in enumerate(self.bone_names):
			p = self.parents[j]
			values = [*self.local_t[j], *self.rest_euler[j], 1.0]
			rows.append([name, self.bone_names[p] if p >= 0 else ''] + [repr(float(v)) for v in values])
		return rows

	# ---- the pose (every solve)

	def matrices(self, names, values, gaze=None, move_roll=True):
		"""(88, 3, 4) matrices taking rest vertices to the posed body, from the solver's channels. A bone without
		channels rests. gaze: ((yaw, pitch), (yaw, pitch)) radians for the left and right eye; + is the body's left,
		and down."""
		if len(names) == 0:
			names, values = ("none",), (0.0,)
		if self._channels is None or self._channels.names is not names and self._channels.names != tuple(names):
			self._channels = Channels(self, names)
		c, values = self._channels, np.asarray(values, float)
		local = np.zeros((self.J, 4, 4))
		rotation = euler_matrices(c.read(values, c.r, self.rest_euler))
		local[:, :3, :3] = rotation * c.read(values, c.s, 1.0)[:, None, :]
		local[:, :3, 3] = c.read(values, c.t, self.local_t)
		pre_s = c.read(values, c.ps, 1.0)  # Match Proportions: a child undoes its parent's stretch
		local[:, :3] *= pre_s[:, :, None]
		local[:, :3, 3] += c.read(values, c.pt, 0.0)
		local[:, 3, 3] = 1
		local[self.parents < 0, :3, 3] += c.read(values, c.root, 0.0)

		# Each joint's own turn, world-aligned (GNM's frame: rest = identity), for the rolls.
		parent_frames = np.where((self.parents < 0)[:, None, None], np.eye(3), self.frames[self.parents])
		turn = parent_frames @ rotation @ self.frames.transpose(0, 2, 1)
		roll = twist_angle(turn[self.fore], self.frames[self.fore, :, 2]) * bool(move_roll)
		axis = self.frames[self.fore, :, 2]
		back, down = axis_angle(axis, -roll), axis_angle(axis, roll)
		turn[self.fore] = turn[self.fore] @ back
		turn[self.hands] = down @ turn[self.hands]
		if gaze is not None:
			for j, (yaw, pitch) in zip(self.eyes, gaze):
				turn[j] = euler_matrices([[np.degrees(pitch), np.degrees(yaw), 0]])[0] @ turn[j]
				local[j, :3, :3] = self.frames[self.parents[j]].T @ turn[j] @ self.frames[j]

		world = np.empty_like(local)
		for level in self.levels:
			p = self.parents[level]
			world[level] = local[level] if p[0] < 0 else world[p] @ local[level]
		# world . rest^-1, with a roll about the bone in front where a bone has one
		spin = np.broadcast_to(np.eye(3), (BONES, 3, 3)).copy()
		spin[self.fore] = back
		half = twist_angle(turn[self.driver], self.twist_axis) * self.twist_scale
		spin[self.twisted] = axis_angle(self.twist_axis, half)
		fore = np.isin(self.control[self.twisted], self.fore)  # these sit on the forearm: its roll came off too
		spin[self.twisted[fore]] = back[(self.control[self.twisted[fore]] == self.fore[1]).astype(int)] @ spin[self.twisted[fore]]
		c = self.control
		linear = world[c, :3, :3] @ self.frames[c].transpose(0, 2, 1) @ spin
		out = np.empty((BONES, 3, 4))
		out[:, :, :3] = linear
		out[:, :, 3] = world[c, :3, 3] - np.einsum('jab,jb->ja', linear, self.rest[c])
		return out

	def sole_height(self, matrices):
		"""Height of the lowest point of the posed soles: under the heels and the toes."""
		low = np.inf
		for side in ('left', 'right'):
			for joint, forward in (('foot', -0.04), ('toe_base', 0.07)):
				j = self.at[f'{side}_{joint}']
				x, _, z = self.rest[j]
				low = min(low, float(matrices[j, 1] @ (x, 0.0, z + forward, 1.0)))
		return low

	def positions(self, rest, matrices, weights=None):
		"""The deformer on the CPU (tests): face shapes, then skinning."""
		v = np.asarray(rest, float)
		if weights is not None:
			core = self._views['core']
			v = v.copy()
			v[core['faceVertices']] += np.tensordot(np.asarray(weights, float), core['facePositions'].astype(float), 1)
		m = np.einsum('vk,vkab->vab', self.skin_weight.astype(float), matrices[self.skin_index])
		return np.einsum('vab,vb->va', m[:, :, :3], v) + m[:, :, 3]

	# ---- textures (once)

	def to_grid(self, a, dtype=np.float32, fill=0.0):
		"""(V, c) -> (GRID, GRID, 4), row 0 = vertices 0..GRID-1: numpy's first row is GLSL's texel row 0."""
		a = np.asarray(a)
		out = np.full((GRID * GRID, 4), fill, dtype)
		out[:self.V, :a.shape[1]] = a
		return out.reshape(GRID, GRID, 4)

	def shape_atlas(self):
		"""The face shapes, one GRID tile each, side by side."""
		core = self._views['core']
		out = np.zeros((GRID, GRID * SHAPES, 4), np.float16)
		full = np.zeros((self.V, 3), np.float16)
		for k in range(SHAPES):
			full[core['faceVertices']] = core['facePositions'][k]
			out[:, k * GRID:(k + 1) * GRID] = self.to_grid(full, np.float16)
		return out

	def neighbor_atlas(self, tiles=8):
		"""The normals pass: each vertex's triangles as their other two corners, -1 = none, 2 triangles a texel."""
		corners = np.concatenate([self.triangles, np.roll(self.triangles, -1, 1), np.roll(self.triangles, -2, 1)])
		corners = corners[np.argsort(corners[:, 0], kind='stable')]
		start = np.searchsorted(corners[:, 0], np.arange(self.V))
		slot = np.arange(len(corners)) - start[corners[:, 0]]
		assert slot.max() < tiles * 2, 'a vertex has more triangles than the atlas holds'
		slots = np.full((self.V, tiles * 2, 2), -1, np.float32)
		slots[corners[:, 0], slot] = corners[:, 1:]
		slots = slots.reshape(self.V, tiles, 4)
		return np.concatenate([self.to_grid(slots[:, t], fill=-1.0) for t in range(tiles)], 1)

	def bare_mask(self):
		"""1 on the head and hands, 0 on the rest, where the body wears its suit. GNM Body is a bare figure: drawn
		over a real person it must never look like seeing through their clothes."""
		names = self.manifest['rig']['names']
		bare = np.array([1.0 if n in ('head', 'left_eye', 'right_eye') or '_hand' in n else 0.75 if n == 'neck' else 0.0
			for n in names])
		s = np.clip(((self.skin_weight * bare[self.skin_index]).sum(1) - 0.42) / 0.16, 0, 1)
		return s * s * (3 - 2 * s)

	def part_index(self):
		"""Per vertex, which material it is (the manifest's groups: pupil 0 ... skin 8)."""
		out = np.zeros(self.V)
		for i, g in enumerate(self.manifest['groups']):
			out[self.triangles[g['start'] // 3:(g['start'] + g['count']) // 3]] = i
		return out

	def write_obj(self, path):
		"""The mesh TouchDesigner draws: every point's uv is its texel in the deformer's textures."""
		uv = np.stack([np.arange(self.V) % GRID + 0.5, np.arange(self.V) // GRID + 0.5], 1) / GRID
		skip = next(i for i, g in enumerate(self.manifest['groups']) if g['name'] == 'cornea')  # a clear shell: not drawn
		g = self.manifest['groups'][skip]
		tris = np.delete(self.triangles, np.s_[g['start'] // 3:(g['start'] + g['count']) // 3], 0) + 1
		with open(path, 'w') as f:
			f.writelines('v %.6f %.6f %.6f\n' % tuple(p) for p in self.template)
			f.writelines('vt %.7f %.7f\n' % tuple(p) for p in uv)
			f.writelines('f %d/%d %d/%d %d/%d\n' % (a, a, b, b, c, c) for a, b, c in tris)


# ---------------------------------------------------------------- the face

# MediaPipe's 52 ARKit scores -> GNM's 68 OpenXR shapes, both FACS, so by meaning (r3f-examples' arkitToOpenxr.js).
# MediaPipe has no tongue, lip tightener or cheek suck.
_SIDED = {'browDown': 'brow_lowerer', 'browOuterUp': 'outer_brow_raiser', 'cheekSquint': 'cheek_raiser', 'eyeBlink': 'eyes_closed',
	'eyeLookDown': 'eyes_look_down', 'eyeLookUp': 'eyes_look_up', 'eyeSquint': 'lid_tightener', 'eyeWide': 'upper_lid_raiser',
	'mouthDimple': 'dimpler', 'mouthFrown': 'lip_corner_depressor', 'mouthLowerDown': 'lower_lip_depressor',
	'mouthPress': 'lip_pressor', 'mouthSmile': 'lip_corner_puller', 'mouthStretch': 'lip_stretcher',
	'mouthUpperUp': 'upper_lip_raiser', 'noseSneer': 'nose_wrinkler'}
ARKIT = {'browInnerUp': ('inner_brow_raiser_l', 'inner_brow_raiser_r'), 'cheekPuff': ('cheek_puff_l', 'cheek_puff_r'),
	'eyeLookOutLeft': ('eyes_look_left_l',), 'eyeLookInLeft': ('eyes_look_right_l',), 'eyeLookInRight': ('eyes_look_left_r',),
	'eyeLookOutRight': ('eyes_look_right_r',), 'jawForward': ('jaw_thrust',), 'jawLeft': ('jaw_sideways_left',),
	'jawRight': ('jaw_sideways_right',), 'jawOpen': ('jaw_drop',), 'mouthClose': ('lips_toward',),
	'mouthFunnel': ('lip_funneler_lb', 'lip_funneler_lt', 'lip_funneler_rb', 'lip_funneler_rt'), 'mouthLeft': ('mouth_left',),
	'mouthRight': ('mouth_right',), 'mouthPucker': ('lip_pucker_l', 'lip_pucker_r'), 'mouthRollLower': ('lip_suck_lb', 'lip_suck_rb'),
	'mouthRollUpper': ('lip_suck_lt', 'lip_suck_rt'), 'mouthShrugLower': ('chin_raiser_b',), 'mouthShrugUpper': ('chin_raiser_t',)}
for _a, _o in _SIDED.items():
	ARKIT[_a + 'Left'], ARKIT[_a + 'Right'] = (_o + '_l',), (_o + '_r',)
# MediaPipe under-reports some scores and rests others above 0 (measured on renders of the GNM head).
NEUTRAL = {'eyeBlinkLeft': 0.2, 'eyeBlinkRight': 0.2}
MAXIMUM = {'eyeBlinkLeft': 0.6, 'eyeBlinkRight': 0.6, 'jawOpen': 0.75}
MAX_YAW, MAX_PITCH = 0.45, 0.3  # radians


def swap_side(name):
	return name[:-4] + 'Right' if name.endswith('Left') else name[:-5] + 'Left' if name.endswith('Right') else name


def normalized(scores, mirror=False):
	"""{ARKit name: 0..1} for the puppet's own sides."""
	out = {}
	for name in ARKIT:
		source = swap_side(name) if mirror else name
		low = NEUTRAL.get(source, 0.0)
		out[name] = min(1.0, max(0.0, (scores.get(source, 0.0) - low) / (MAXIMUM.get(source, 1.0) - low)))
	return out


def face_weights(scores, shape_names, mirror=False, gain=1.0):
	"""MediaPipe's scores -> (68 shape weights, gaze for matrices())."""
	s = normalized(scores, mirror)
	at = {n: i for i, n in enumerate(shape_names)}
	out = np.zeros(len(shape_names))
	for name, targets in ARKIT.items():
		for t in targets:
			out[at[t]] = max(out[at[t]], s[name] * gain)

	def eye(yaw, side):
		return yaw * MAX_YAW, (s['eyeLookDown' + side] - s['eyeLookUp' + side]) * MAX_PITCH

	return out, (eye(s['eyeLookOutLeft'] - s['eyeLookInLeft'], 'Left'), eye(s['eyeLookInRight'] - s['eyeLookOutRight'], 'Right'))
