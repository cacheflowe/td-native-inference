"""What the GNM Body puppet can wear: where a ribbon runs around the body and where plants root on it. Ported from
r3f-examples' src/body/augments (bandPath.js, growth.js). numpy only, no TouchDesigner: tests/test_gnm_body.py.

Both are worked out once per body shape on the rest pose. The ribbon's points are tied to the bones under them, so it
follows the body like clothing; a plant is tied to the triangle it grows from, so it stands on the posed skin.
"""
import math
import re

import numpy as np

ROUTES = ('torso', 'rightarm', 'leftarm')
INFLUENCES = 8
STEP = 0.0125  # m between the ribbon's points
MAX_POINTS = 2048
ARM_WIDTH = 0.62  # the ribbon's width on the arm, x the torso's
PLANTS = 6000
ROOT_GRID = (80, 75)  # the roots' textures: 80 x 75 = PLANTS


def _unit(v):
	v = np.asarray(v, float)
	return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _smooth01(t):
	t = np.clip(t, 0, 1)
	return t * t * (3 - 2 * t)


def _blur(a, sigma, keep_ends=False):
	"""Each row averaged with its neighbours. keep_ends: the reach shrinks toward the ends, which stay put."""
	n, r = len(a), math.ceil(sigma * 2.5)
	k = np.arange(-r, r + 1)
	at = np.arange(n)[:, None] + k
	w = np.broadcast_to(np.exp(-(k * k) / (2 * sigma * sigma)), at.shape).copy()
	if keep_ends:
		w[np.abs(k)[None] > np.minimum(np.minimum(r, np.arange(n)), np.arange(n)[::-1])[:, None]] = 0
	return np.einsum('nk,nkc->nc', w, a[np.clip(at, 0, n - 1)]) / w.sum(1, keepdims=True)


def _resample(line, step):
	length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line[:, :3], axis=0), axis=1))])
	at = np.arange(0, length[-1], step)
	return np.stack([np.interp(at, length, line[:, c]) for c in range(line.shape[1])], 1)


def normals(vertices, triangles):
	"""Area-weighted vertex normals."""
	a, b, c = (vertices[triangles[:, i]].astype(float) for i in range(3))
	face = np.cross(b - a, c - a)
	out = np.zeros((len(vertices), 3))
	for i in range(3):
		for k in range(3):
			out[:, k] += np.bincount(triangles[:, i], face[:, k], len(vertices))
	return _unit(out)


def _nearest(points, cloud, k=6, chunk=128):
	"""Indices into cloud and squared distances of each point's k nearest."""
	at, dist = [], []
	for first in range(0, len(points), chunk):
		d = ((points[first:first + chunk, None] - cloud[None]) ** 2).sum(-1)
		i = np.argpartition(d, k, 1)[:, :k]
		d = np.take_along_axis(d, i, 1)
		order = np.argsort(d, 1)
		at.append(np.take_along_axis(i, order, 1))
		dist.append(np.take_along_axis(d, order, 1))
	return np.concatenate(at), np.concatenate(dist)


def band_path(body, vertices, joints, route='torso', turns=2.0, width=0.1, gap=0.03, skin_normals=None):
	"""A helix up the torso and, if asked, over a shoulder and down that arm. Letters stand along N x T (N outward, T along
	the path), so text reads for someone looking at the body from outside.
	-> dict: points, normals (rest pose, m), widths, u (arc length / width), bones, weights (INFLUENCES each)."""
	names = body.manifest['rig']['names']
	joint = lambda n: np.array(joints[body.at[n]], float)
	side = {'rightarm': 'right', 'leftarm': 'left'}.get(route)
	skin = body.triangles[body.part_index()[body.triangles[:, 0]] == 8]
	used = np.unique(skin)[::2]

	def share(pattern):
		on = np.array([bool(re.search(pattern, n)) for n in names], float)
		return used[(body.skin_weight[used] * on[body.skin_index[used]]).sum(1) > 0.5]

	P = np.asarray(vertices, float)
	N = normals(vertices, body.triangles) if skin_normals is None else skin_normals
	torso = share(r'^(hips|spine|neck|left_shoulder|right_shoulder)|^(left|right)_leg$')
	arm = share(f'^{side}_(arm|elbow)') if side else np.zeros(0, int)

	def reach(ids, c, axis, d, half):
		"""How far the skin reaches from c along d, within half a band of the plane across axis."""
		q = P[ids] - c
		near = np.abs(q @ axis) < half
		return max(0.0, float((q[near] @ d).max())) if near.any() else 0.0

	hips, chest = joint('hips'), joint('spine_3')
	y0, y1 = hips[1] + 0.01 + width / 2, chest[1] + 0.09 - width / 2
	# It ends at the back heading for the right shoulder, or at the front heading for the left one.
	end = math.pi if side == 'right' else 2 * math.pi if side == 'left' else 0.6
	up = np.array([0.0, 1.0, 0.0])
	line = []
	n = max(8, math.ceil(turns * 72))
	for i in range(n + 1):
		t = i / n
		a = end - (1 - t) * turns * 2 * math.pi
		c = np.array([0, y0 + (y1 - y0) * t, hips[2] + (chest[2] - hips[2]) * t])
		d = np.array([math.sin(a), 0, math.cos(a)])
		line.append([*(c + d * (reach(torso, c, up, d, width / 2) + gap)), 0.0])

	if side:
		J = [joint(f'{side}_{j}') for j in ('arm', 'elbow', 'hand')]
		L = [np.linalg.norm(J[1] - J[0]), np.linalg.norm(J[2] - J[1])]
		turns_arm, w = turns * 1.15, width * ARM_WIDTH
		s0, s1 = L[0] * 0.42, L[0] + L[1] - w * 0.4
		m = max(9, math.ceil(turns_arm * 72))
		helix = []
		for i in range(m + 1):
			t = i / m
			s = s0 + (s1 - s0) * t
			c = J[0] + (J[1] - J[0]) * s / L[0] if s < L[0] else J[1] + (J[2] - J[1]) * (s - L[0]) / L[1]
			bend = _smooth01((s - L[0]) / 0.08 + 0.5)
			axis = _unit(_unit(J[1] - J[0]) * (1 - bend) + _unit(J[2] - J[1]) * bend)
			top = -axis  # letters stand toward the shoulder
			e1 = _unit(np.array([0, 0, 1.0]) - top * top[2])
			e2 = np.cross(top, e1)
			a = (0 if side == 'right' else math.pi) + 0.35 + t * turns_arm * 2 * math.pi
			d = e1 * math.cos(a) + e2 * math.sin(a)
			helix.append([*(c + d * (reach(arm, c, axis, d, w / 2) + gap * 0.7)), 1.0])
		helix = np.array(helix)
		# One point on top of the shoulder, and a smooth curve through it.
		peak = np.array([math.copysign(abs(J[0][0]) * 0.72, J[0][0]), 0, J[0][2]])
		both = P[np.concatenate([torso, arm])]
		peak[1] = both[np.hypot(both[:, 0] - peak[0], both[:, 2] - peak[2]) < 0.03, 1].max() + gap
		line = np.array(line)
		A, B = line[-1, :3], helix[0, :3]
		ta, tb, tt = _unit(A - line[-8, :3]), _unit(helix[8, :3] - B), _unit(B - A)

		def curve(a, from_dir, b, to_dir, wa, wb):
			l = np.linalg.norm(b - a) * 0.42
			t = (np.arange(1, 30) / 30)[:, None]
			u = 1 - t
			p = u ** 3 * a + 3 * u * u * t * (a + from_dir * l) + 3 * u * t * t * (b - to_dir * l) + t ** 3 * b
			return np.concatenate([p, wa + (wb - wa) * t], 1)
		line = np.concatenate([line, curve(A, ta, peak, tt, 0, 0.5), [[*peak, 0.5]], curve(peak, tt, B, tb, 0.5, 1), helix])

	line = _blur(_resample(np.array(line, float), STEP), 2.5, True)
	sets = [torso, np.concatenate([torso, arm]), arm]

	def near(line):
		"""The 6 nearest skin vertices: the torso's for the torso's part, the arm's for the arm's."""
		which = np.where(line[:, 3] < 0.05, 0, np.where(line[:, 3] > 0.95, 2, 1))
		at, dist = np.zeros((len(line), 6), int), np.zeros((len(line), 6))
		for k, ids in enumerate(sets):
			rows = np.nonzero(which == k)[0]
			if len(rows):
				i, dist[rows] = _nearest(line[rows, :3], P[ids])
				at[rows] = ids[i]
		return at, dist

	for _ in range(3):  # keep it off the skin
		v = near(line)[0][:, 0]
		out = ((line[:, :3] - P[v]) * N[v]).sum(1)
		want = gap * np.where(line[:, 3] > 0.95, 0.6, 0.85)
		line[:, :3] += N[v] * np.maximum(0, want - out)[:, None]
		line = _blur(line, 1.5, True)
	at, dist = near(line)
	outward = _blur(_unit(N[at].sum(1)), 5)
	ties = np.zeros((len(line), len(names)))
	for k in range(6):
		for j in range(4):
			np.add.at(ties, (np.arange(len(line)), body.skin_index[at[:, k], j].astype(int)),
				body.skin_weight[at[:, k], j] / (dist[:, k] + 1e-4))
	ties = _blur(ties / ties.sum(1, keepdims=True), 4)

	line = line[:MAX_POINTS]
	count = len(line)
	T = _unit(line[np.minimum(np.arange(count) + 1, count - 1), :3] - line[np.maximum(np.arange(count) - 1, 0), :3])
	outward, ties = outward[:count], ties[:count]
	outward = _unit(outward - T * (outward * T).sum(1, keepdims=True))
	widths = width * (1 + (ARM_WIDTH - 1) * _smooth01(line[:, 3]))
	step = np.linalg.norm(np.diff(line[:, :3], axis=0), axis=1)
	bones = np.argsort(-ties, 1)[:, :INFLUENCES]
	weights = np.take_along_axis(ties, bones, 1)
	return {'points': line[:, :3], 'normals': outward, 'widths': widths, 'u': np.concatenate([[0], np.cumsum(step / widths[1:])]),
		'bones': bones, 'weights': weights / weights.sum(1, keepdims=True)}


def band_texture(path):
	"""(6, MAX_POINTS, 4): rest point + width, normal + u, bones 0-3, bones 4-7, weights 0-3, weights 4-7. The last point is
	repeated to the end, so the ribbon's spare length folds up on it."""
	rows = [np.column_stack([path['points'], path['widths']]), np.column_stack([path['normals'], path['u']]),
		path['bones'][:, :4], path['bones'][:, 4:], path['weights'][:, :4], path['weights'][:, 4:]]
	at = np.minimum(np.arange(MAX_POINTS), len(path['points']) - 1)
	return np.stack([np.asarray(r, np.float32)[at] for r in rows])


# ---------------------------------------------------------------- growth

def plant_spots(body, count=PLANTS, seed=7):
	"""Fixed spots on the skin, evenly per area, none on the head, neck or hands."""
	names = body.manifest['rig']['names']
	bare = np.array([bool(re.search(r'_hand|^(neck|head|left_eye|right_eye)$', n)) for n in names], float)
	skin = body.triangles[body.part_index()[body.triangles[:, 0]] == 8]
	on = (body.skin_weight * bare[body.skin_index]).sum(1) / body.skin_weight.sum(1)
	skin = skin[on[skin[:, 0]] <= 0.3]
	a, b, c = (body.template[skin[:, i]].astype(float) for i in range(3))
	area = np.cumsum(np.linalg.norm(np.cross(b - a, c - a), axis=1))
	rng = np.random.default_rng(seed)
	tri = skin[np.minimum(np.searchsorted(area, rng.random(count) * area[-1]), len(skin) - 1)]
	u, w = rng.random((2, count))
	over = u + w > 1
	u[over], w[over] = 1 - u[over], 1 - w[over]
	return {'triangle': tri, 'bary': np.stack([1 - u - w, u, w], 1), 'random': rng.random((count, 4))}


def _clump(p):
	x, y, z = p.T
	return 0.5 + (np.sin(x * 17 + 1.3 * np.sin(y * 13)) + np.sin(y * 15 + 1.7 * np.sin(z * 19)) + np.sin(z * 18 + 1.1 * np.sin(x * 21))) / 6


def plant_textures(body, spots, vertices, joints, origin='heart'):
	"""Two (75, 80, 4) textures: triangle's three vertices + when it grows (0..1); barycentric u, v + size + random."""
	root = np.einsum('nk,nkc->nc', spots['bary'], np.asarray(vertices, float)[spots['triangle']])
	joint = lambda n: np.array(joints[body.at[n]], float)
	start = {'heart': [joint('spine_3') + (0.05, 0.03, 0.12)], 'hands': [joint('left_hand'), joint('right_hand')]}.get(origin)
	d = root[:, 1] - root[:, 1].min() if start is None else np.min([np.linalg.norm(root - p, axis=1) for p in start], 0)
	r = spots['random']
	when = np.minimum(1, d / d.max() * 0.88 + r[:, 0] * 0.12)
	thick = _smooth01((_clump(root) - 0.25) / 0.45)
	size = (0.25 + 0.95 * thick) * (0.7 + 0.6 * r[:, 3])
	shape = (ROOT_GRID[1], ROOT_GRID[0], 4)
	return (np.column_stack([spots['triangle'], when]).astype(np.float32).reshape(shape),
		np.column_stack([spots['bary'][:, 1:], size, r[:, 2]]).astype(np.float32).reshape(shape))


def plant(kind):
	"""One plant at unit size -> (positions, normals, part) per triangle corner. part: 0 solid (crystal, flower heart),
	1 petal, 2 leaf, 3 tendril. Petals and leaves lie flat as (across, along, angle); the shader opens them."""
	P, N, K = [], [], []

	def tri(p, n, k):
		P.extend(p), N.extend(n), K.extend([k] * 3)

	def quad(p, n, k):
		tri([p[0], p[1], p[2]], [n[0], n[1], n[2]], k)
		tri([p[2], p[1], p[3]], [n[2], n[1], n[3]], k)
	if kind == 'flowers':
		def blade(angle, k, w, rows=5):
			half = lambda t: w * math.sin(math.pi * min(0.97, 0.06 + 0.88 * t ** (1.25 if k == 1 else 0.8))) ** 0.8
			for i in range(rows):
				a, c = i / rows, (i + 1) / rows
				for s in (-1, 0):
					quad([((s + 1) * half(a), a, angle), (s * half(a), a, angle), ((s + 1) * half(c), c, angle), (s * half(c), c, angle)],
						[(0, 1, 0)] * 4, k)
		for i in range(6):
			blade(i / 6 * 2 * math.pi, 1, 0.29)
		for i in range(3):
			blade(i / 3 * 2 * math.pi + 0.5, 2, 0.24)
		at = lambda i, j: (math.sin(i / 5 * math.pi / 2) * math.sin(j / 10 * 2 * math.pi), math.cos(i / 5 * math.pi / 2),
			math.sin(i / 5 * math.pi / 2) * math.cos(j / 10 * 2 * math.pi))
		for i in range(5):
			for j in range(10):
				n = [at(i, j + 1), at(i, j), at(i + 1, j + 1), at(i + 1, j)]
				quad([tuple(0.17 * x for x in v) for v in n], n, 0)
	elif kind == 'crystals':
		ring = lambda r, y: np.array([(r * math.sin(i * math.pi / 3), y, r * math.cos(i * math.pi / 3)) for i in range(6)])
		for h, r, lean, turn in ((1, 0.15, 0, 0), (0.62, 0.11, 0.45, 0.9), (0.45, 0.09, 0.6, 3.6)):
			cy, sy, cx, sx = math.cos(turn), math.sin(turn), math.cos(lean), math.sin(lean)
			m = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
			lo, hi, tip = ring(r * 0.8, -0.08) @ m.T, ring(r, h * 0.72) @ m.T, m @ np.array([r * 0.25, h, 0])
			for i in range(6):
				j = (i + 1) % 6
				for f in ((lo[i], lo[j], hi[i]), (hi[i], lo[j], hi[j]), (hi[i], hi[j], tip)):
					n = tuple(_unit(np.cross(f[1] - f[0], f[2] - f[0])))
					tri([tuple(v) for v in f], [n] * 3, 0)
	else:
		rows, sides = 18, 7

		def at(i, j):
			a, t = j / sides * 2 * math.pi, i / rows
			r = 0.052 * (1 - t) ** 0.7 + 0.004
			return (math.cos(a) * r, t, math.sin(a) * r), (math.cos(a), 0, math.sin(a))
		for i in range(rows):
			for j in range(sides):
				v = [at(i, j + 1), at(i, j), at(i + 1, j + 1), at(i + 1, j)]
				quad([x[0] for x in v], [x[1] for x in v], 3)
	return np.array(P, np.float32), np.array(N, np.float32), np.array(K, np.float32)


def obj(points, point_normals, uv, triangles):
	"""The text of an OBJ with one normal and uv per point."""
	out = ['v %.6f %.6f %.6f' % tuple(p) for p in points]
	out += ['vn %.6f %.6f %.6f' % tuple(n) for n in point_normals]
	out += ['vt %.7f %.7f' % tuple(t) for t in uv]
	return '\n'.join(out + ['f ' + ' '.join(f'{i + 1}/{i + 1}/{i + 1}' for i in t) for t in triangles]) + '\n'


def plant_obj(kind):
	p, n, k = plant(kind)
	return obj(p, n, np.column_stack([k / 4, np.zeros(len(k))]), np.arange(len(p)).reshape(-1, 3))


def band_obj():
	"""Two points per ribbon point; uv = (its texel, which edge)."""
	i = np.repeat(np.arange(MAX_POINTS), 2)
	edge = np.tile([0.0, 1.0], MAX_POINTS)
	k = np.arange(MAX_POINTS - 1)[:, None] * 2
	tris = np.concatenate([k + [0, 2, 1], k + [2, 3, 1]], 1).reshape(-1, 3)
	return obj(np.column_stack([i / MAX_POINTS, edge, edge * 0]), np.tile([0.0, 0, 1], (len(i), 1)),
		np.column_stack([(i + 0.5) / MAX_POINTS, edge]), tris)
