# Shapes and physics for the GNM Head's AR elements (gnm_elements): tubes, horns, the rope tongue and the soft
# makeup masks. Ported from r3f-examples src/face/gnm/augments (Dec 21, 2026). No TouchDesigner in here.
#
# A tube is a centreline of SAMPLES points, three texture rows each: centre + radius, width axis B + flatness
# (brightness on light tubes), normal axis N + an id. Radius 0 = hidden. scripts/lab/build_face_elements.py
# has the vertex shader that draws them.
import math

import numpy as np

SAMPLES = 96
GRAVITY = 9.81
BEAM_LAYERS = [0.0012, 0.0045, 0.011]  # radii, m


def smoothstep(x):
	x = min(1.0, max(0.0, x))
	return x * x * (3 - 2 * x)


def tube(c, radius, axis, flat=1.0, closed=False, ident=0):
	"""(3, SAMPLES, 4) rows for a centreline c (SAMPLES, 3) whose width axis stays near `axis`."""
	if closed:
		t = np.roll(c[:-1], -1, 0) - np.roll(c[:-1], 1, 0)
		t = np.concatenate([t, t[:1]])
	else:
		t = np.gradient(c, axis=0)
	n = np.linalg.norm(t, axis=1, keepdims=True)
	t = np.where(n > 1e-9, t / np.maximum(n, 1e-9), [0.0, 0.0, 1.0])
	b = axis - (t @ axis)[:, None] * t
	b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
	out = np.zeros((3, SAMPLES, 4), np.float32)
	out[0, :, :3], out[0, :, 3] = c, radius
	out[1, :, :3], out[1, :, 3] = b, flat
	out[2, :, :3], out[2, :, 3] = np.cross(t, b), ident
	return out


def horn(length=0.09, radius=0.016, curl=1.3, splay=0.35, sink=0.006):
	"""Left horn (x outward), base at the origin: up and out, bending back, ridged and pointed."""
	d0 = np.array([splay, 1, 0.3]) / math.sqrt(splay ** 2 + 1 + 0.09)
	s = np.linspace(0, 1, SAMPLES)
	a = -curl * s
	d = np.stack([d0[0] + splay * 0.6 * s, d0[1] * np.cos(a) - d0[2] * np.sin(a), d0[1] * np.sin(a) + d0[2] * np.cos(a)], 1)
	d /= np.linalg.norm(d, axis=1, keepdims=True)
	c = np.cumsum(d, 0) * (length + sink) / SAMPLES - d0 * sink
	r = radius * (1 - s * 0.97) ** 0.9 * (1 + 0.035 * np.maximum(0, np.sin(s ** 0.8 * 62)) * (1 - s))
	r[-1] = 0
	return c, r


class Rope:
	"""Position-based chain: points 0 and 1 are pinned (the stem inside the tongue), the rest hang, swing and
	collide with chin and face. Fixed 120 Hz substeps, at most 8 a frame: real time down to 15 fps."""
	N, H, ITER, VMAX = 14, 1 / 120, 6, 0.03

	def __init__(self):
		self.x = None

	def reset(self, anchor, d, stem, seg):
		self.x = [[anchor[a] + d[a] * (0 if i == 0 else stem + (i - 1) * seg) for a in range(3)] for i in range(self.N)]
		self.p = [list(q) for q in self.x]
		self.pin, self.seg, self.acc = (list(anchor), list(self.x[1])), seg, 0.0

	def step(self, dt, anchor, tip, free, colliders, gravity=1.0, damping=0.03, bend=0.25):
		anchor, tip = [float(a) for a in anchor], [float(a) for a in tip]
		stem = math.dist(anchor, tip)
		seg = free / (self.N - 2)
		if self.x is None or math.dist(anchor, self.pin[0]) > 0.1:
			self.reset(anchor, [(b - a) / max(stem, 1e-9) for a, b in zip(anchor, tip)], stem, seg)
		self.acc = min(self.acc + dt, 8 * self.H)
		m = int(self.acc / self.H + 1e-6)
		self.acc -= m * self.H
		(a0, t0), g0 = self.pin, self.seg
		for k in range(1, m + 1):
			u = k / m  # the pins move once per frame: spread that over the substeps
			self._pins([p + (q - p) * u for p, q in zip(a0, anchor)], [p + (q - p) * u for p, q in zip(t0, tip)])
			self._substep(g0 + (seg - g0) * u, colliders, gravity, 1 - damping, bend)
		self._pins(anchor, tip)
		self.pin, self.seg = (anchor, tip), seg
		return np.array(self.x)

	def _pins(self, a, t):
		self.x[0], self.x[1], self.p[0], self.p[1] = list(a), list(t), list(a), list(t)

	def _substep(self, seg, colliders, gravity, keep, bend):
		x, p, n = self.x, self.p, self.N
		g = -GRAVITY * gravity * self.H * self.H
		for i in range(2, n):
			q, o = x[i], p[i]
			v = [(q[a] - o[a]) * keep for a in range(3)]
			s = math.hypot(*v)
			if s > self.VMAX:
				v = [c * self.VMAX / s for c in v]
			p[i] = q
			x[i] = [q[0] + v[0], q[1] + v[1] + g, q[2] + v[2]]
		stem = math.dist(x[0], x[1])
		for _ in range(self.ITER):
			for i in range(n - 2):
				self._dist(x[i], x[i + 2], stem + seg if i == 0 else 2 * seg, bend, i < 2)
			for i in range(1, n - 1):
				self._dist(x[i], x[i + 1], seg, 1.0, i < 2)
			for c, r in colliders:
				for i in range(2, n):
					q = x[i]
					d = math.dist(q, c)
					if 1e-9 < d < r:
						x[i] = [c[a] + (q[a] - c[a]) * r / d for a in range(3)]
		for i in range(1, n - 1):  # last pass root to tip: exact lengths, the tongue never stretches
			a, b = x[i], x[i + 1]
			d = math.dist(a, b)
			if d > 1e-9:
				x[i + 1] = [a[k] + (b[k] - a[k]) * seg / d for k in range(3)]

	@staticmethod
	def _dist(a, b, rest, k, a_pinned):
		dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
		d = math.sqrt(dx * dx + dy * dy + dz * dz)
		if d < 1e-9:
			b[2] += rest * k
			return
		c = (d - rest) / d * k * (1.0 if a_pinned else 0.5)
		if not a_pinned:
			a[0] += c * dx
			a[1] += c * dy
			a[2] += c * dz
		b[0] -= c * dx
		b[1] -= c * dy
		b[2] -= c * dz


def resample(x, n):
	"""Catmull-Rom through the chain, n points even by arc length."""
	s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))])
	q = np.linspace(0, s[-1], n)
	i = np.clip(np.searchsorted(s, q, side='right') - 1, 0, len(x) - 2)
	t = ((q - s[i]) / np.maximum(s[i + 1] - s[i], 1e-9))[:, None]
	P = np.concatenate([[2 * x[0] - x[1]], x, [2 * x[-1] - x[-2]]])
	a, b, c, d = P[i], P[i + 1], P[i + 2], P[i + 3]
	return 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3), s[-1]


def makeup_masks(head):
	"""(V, 4): lips, blush, eyeshadow, face; soft per-vertex masks from GNM's vertex groups. Face: the front of the
	face without the inside of the mouth, the nostrils and the eye sockets."""
	g = {k: (v > 0.5).astype(np.float32) for k, v in head.groups.items()}
	T, skin = head.T, g['skin']
	edges = np.unique(np.sort(np.concatenate([head.tris[:, [0, 1]], head.tris[:, [1, 2]], head.tris[:, [2, 0]]]), 1), axis=0)
	deg = np.bincount(edges.ravel(), minlength=head.V).astype(np.float32)
	def soften(m, times):
		for _ in range(times):
			n = np.bincount(edges[:, 0], m[edges[:, 1]], head.V) + np.bincount(edges[:, 1], m[edges[:, 0]], head.V)
			m = 0.5 * m + 0.5 * n / np.maximum(deg, 1)
		return m
	lips = np.maximum(g['upper_lip'], g['lower_lip'])
	lip_front = T[lips > 0, 2].max()
	lips = np.maximum(lips, g['mouth_sock'] * (T[:, 2] > lip_front - 0.02))  # the wet inner lip
	out = np.zeros((head.V, 4), np.float32)
	out[:, 0] = soften(lips, 1)
	for s, j in ((1, 2), (-1, 3)):
		eye = head.J[j]
		c = np.array([eye[0] + s * 0.012, eye[1] - 0.034])  # the cheek's apple, below and outside the eye
		d = ((T[:, 0] - c[0]) / 0.021) ** 2 + ((T[:, 1] - c[1]) / 0.014) ** 2
		out[:, 1] += np.exp(-d) * (T[:, 2] > eye[2] - 0.02) * skin
		d = ((T[:, 0] - eye[0] - s * 0.002) / 0.018) ** 2 + ((T[:, 1] - eye[1] - 0.009) / 0.008) ** 2
		out[:, 2] += np.exp(-d * d) * (T[:, 2] > eye[2] - 0.01) * skin
	# the hockey mask has holes for the mouth and the eyes: lips, lids and the wet inner lip count as face
	inside = np.maximum(g['mouth_sock'] * (T[:, 2] < lip_front - 0.024), g['eye_interiors'])
	face = np.maximum.reduce([g[k] for k in ('hockey_mask', 'upper_lip', 'lower_lip', 'mouth_sock', 'eye_interiors', 'left_orbital_region', 'right_orbital_region')])
	out[:, 3] = soften(face, 14) * (1 - inside)
	return np.clip(out, 0, 1)
