# AR elements for the GNM Head: the small library in /project1/GNM/elements (scripts/lab/build_face_elements.py).
#
# An element is a COMP inside `elements`. The head's Render TOP draws every Geometry COMP in it named geo*, so
# adding one is dropping a COMP in, and removing one is deleting it. It finds its head as parent.Face:
#   parent.Face.op('deform') / 'normals'   posed positions and normals, one texel per vertex (134 x 134)
#   parent.Face.op('bind') / 'region'      template-space positions (stay put while the face moves), soft masks
#   parent.Face.op('video') / 'soft' / 'env'   the camera frame being drawn, and two blurs of it
#   parent.Face.op('triggers')             what the face does, 0..1 (TRIGGERS)
# Three kinds:
#   skin layers   the skin mesh again (P.xy = the painted UVs, uv = the vertex's texel), blended on the face
#   tubes         centrelines from Python (gnm_props.tube), one instanced tube each
#   attachments   any geometry, moved by an anchor on the head (anchor())
# Each has a Trigger page; its `level` CHOP runs 0..1 from it (level()). This module is what their scripts call.
import math

import numpy as np
import td

import gnm_head
import gnm_mask
import gnm_props
import gnm_runtime as rt

EXPRESSIONS = 'models/onnx/gnm/gnm_openxr_expressions.npz'
S = gnm_props.SAMPLES

# name -> the OpenXR shapes it averages (their strongest matters for one-sided ones, see Triggers)
SHAPES = {
	'smile_l': ['lip_corner_puller_l'], 'smile_r': ['lip_corner_puller_r'],
	'brow_l': ['inner_brow_raiser_l', 'outer_brow_raiser_l'], 'brow_r': ['inner_brow_raiser_r', 'outer_brow_raiser_r'],
	'frown': ['brow_lowerer_l', 'brow_lowerer_r'], 'mouth_open': ['jaw_drop'],
	'pucker': ['lip_pucker_l', 'lip_pucker_r'], 'cheek_puff': ['cheek_puff_l', 'cheek_puff_r'],
	'eye_closed_l': ['eyes_closed_l'], 'eye_closed_r': ['eyes_closed_r'], 'nose_wrinkle': ['nose_wrinkler_l', 'nose_wrinkler_r'],
}
TRIGGERS = ['smile', 'brows', 'frown', 'mouth_open', 'pucker', 'cheek_puff', 'nose_wrinkle', 'wink', 'eyes_closed', 'tongue_out']
SIDED = {'smile': ('smile_l', 'smile_r'), 'brows': ('brow_l', 'brow_r'), 'wink': ('eye_closed_l', 'eye_closed_r')}
MENU = ['always', 'off'] + TRIGGERS

# anchor presets, template space (m); x > 0 is the face's own left
ANCHORS = {'forehead': (0, 0.335, 0.125), 'brow_center': (0, 0.31, 0.125), 'nose_bridge': (0, 0.297, 0.125),
	'nose_tip': (0, 0.262, 0.147), 'cheek_left': (0.043, 0.265, 0.105), 'cheek_right': (-0.043, 0.265, 0.105),
	'chin': (0, 0.198, 0.122), 'temple_left': (0.068, 0.312, 0.065), 'temple_right': (-0.068, 0.312, 0.065),
	'ear_left': (0.08, 0.246, 0.025), 'ear_right': (-0.08, 0.246, 0.025), 'crown': (0, 0.41, 0.0)}


class Triggers:
	"""GMR's 383 expression values -> named 0..1 triggers. Its displacement of the face is fitted with the 55
	OpenXR shapes (ridge least squares, one fixed 55 x 383 matrix), so a trigger means that shape, not some
	vertices moving. People's resting faces differ, so each is read against a slowly learned rest."""
	RIDGE, REST_UP, REST_DOWN = 0.02, 60.0, 1.5  # seconds for the rest to follow up / down

	def __init__(self, head, path=EXPRESSIONS):
		z = np.load(gnm_head.find(path))
		names, B = [str(n) for n in z['names']], z['basis']
		v = np.nonzero(head.groups['hockey_mask'] > 0.5)[0][::2]
		B = B[:, v].reshape(len(names), -1).astype(np.float64)
		G = B @ B.T
		G += np.eye(len(names)) * self.RIDGE * np.trace(G) / len(names)
		M = np.linalg.solve(G, B @ head.E[:, v].reshape(head.E.shape[0], -1).astype(np.float64).T)
		self.names = list(SHAPES)
		self.M = np.stack([M[[names.index(s) for s in SHAPES[k]]].mean(0) for k in self.names])
		# GMR closes an eye about half way (0.46 at most on Google's wink clip)
		self.gain = np.array([2.0 if n.startswith('eye_closed') else 1.0 for n in self.names])
		self.rest, self.t = None, 0.0

	def raw(self, e):
		return self.M @ np.asarray(e, np.float64)

	def __call__(self, now, e, tongue_out):
		x = self.raw(e)
		dt = min(0.2, max(0.0, now - self.t))
		self.t = now
		if self.rest is None:
			self.rest = np.clip(x, 0, 0.25)
		tau = np.where(x < self.rest, self.REST_DOWN, self.REST_UP)
		self.rest += (x - self.rest) * (1 - np.exp(-dt / tau))
		self.rest = np.clip(self.rest, 0, 0.35)  # a held expression never becomes the rest
		x = (x - self.rest) / (1 - self.rest)
		v = dict(zip(self.names, np.clip(x * self.gain, 0, 1)))
		out = dict(v, tongue_out=float(tongue_out))
		out['smile'] = (v['smile_l'] + v['smile_r']) / 2
		out['brows'] = max(v['brow_l'], v['brow_r'])
		out['wink'] = max(0.0, abs(v['eye_closed_l'] - v['eye_closed_r']))
		out['eyes_closed'] = min(v['eye_closed_l'], v['eye_closed_r'])
		return out


def cook_triggers(scriptOp, face):
	if not rt.ready(face):
		scriptOp.clear()
		scriptOp.numSamples = 1
		for n in dict.fromkeys(TRIGGERS + list(SHAPES) + ['seen']):
			scriptOp.appendChan(n)[0] = 0.0
		return
	tr = rt._get(face, 'el_triggers')
	if tr is None:
		tr = Triggers(rt.model(face))
		rt._set(face, 'el_triggers', tr)
	shown, target = rt._get(face, 'gnm_shown'), rt._get(face, 'gnm_target')
	names = list(dict.fromkeys(TRIGGERS + tr.names))
	v = dict.fromkeys(names, 0.0)
	seen = target is not None and face.op('coeffs')['found'].eval() > 0
	if seen:
		v.update(tr(td.absTime.seconds, target[0], shown[3][0]))
	scriptOp.clear()
	scriptOp.numSamples = 1
	for n in names:
		scriptOp.appendChan(n)[0] = float(v[n])
	scriptOp.appendChan('seen')[0] = float(seen)


# ---- an element's level

def _ramp(x, threshold, softness):
	return gnm_props.smoothstep((x - threshold) / max(1e-3, softness) + 0.5)


def cook_level(scriptOp, comp, face):
	"""level, level_l, level_r: 0..1 from the element's Trigger page. Linear: a steady rate, for things that
	grow; otherwise eased."""
	p, tr = comp.par, face.op('triggers')
	now = td.absTime.seconds
	st = rt._get(comp, 'level') or {'t': now, 'v': [0.0, 0.0], 'here': 0.0}
	dt = min(0.1, max(0.0, now - st['t']))
	# nobody there: whatever is on the face goes within a third of a second, however slowly it drains, and the
	# next visitor starts clean
	seen = tr['seen'].eval() > 0
	st['here'] = max(0.0, min(1.0, st['here'] + (dt * 6 if seen else -dt * 3.5)))
	if st['here'] == 0:
		st['v'] = [0.0, 0.0]
	k = str(p.Trigger)
	if not p.On or k == 'off':
		goal = [0.0, 0.0]
	elif k == 'always':
		goal = [1.0, 1.0]
	else:
		goal = [_ramp(tr[n].eval(), float(p.Threshold), float(p.Softness)) for n in SIDED.get(k, (k, k))]
		if k == 'wink':  # one side only
			goal = [g * (tr['wink'].eval() > 0.25) for g in goal]
	for i in (0, 1):
		rate = float(p.Attack if goal[i] > st['v'][i] else p.Release)
		if p.Linear:
			st['v'][i] += max(-rate * dt, min(rate * dt, goal[i] - st['v'][i]))
		else:
			st['v'][i] += (goal[i] - st['v'][i]) * (1 - math.exp(-dt * rate))
		if goal[i] == 0 and st['v'][i] < 0.002:
			st['v'][i] = 0.0
	st['t'] = now
	rt._set(comp, 'level', st)
	scriptOp.clear()
	scriptOp.numSamples = 1
	for n, x in (('level', max(st['v'])), ('level_l', st['v'][0]), ('level_r', st['v'][1])):
		scriptOp.appendChan(n)[0] = x * float(p.Amount) * st['here']


def _level(comp):
	c = comp.op('level')
	return [c[n].eval() for n in ('level', 'level_l', 'level_r')]


# ---- where things are on the drawn head

class Kit:
	"""Fixed points on the head, found once."""

	def __init__(self, head, tongue_full):
		self.head = head
		T = self.T = head.T
		self.skin = skin = np.nonzero(head.groups['skin_exterior'] > 0.5)[0]
		self.horns = [self.nearest((s * 0.045, 0.385, 0.072)) for s in (1, -1)]
		mid = skin[np.abs(T[skin, 0]) < 0.01]
		self.crown = int(mid[np.argmax(T[mid, 1])])
		chin = skin[(np.abs(T[skin, 0]) < 0.004) & (T[skin, 1] > 0.195) & (T[skin, 1] < 0.215)]
		self.chin = int(chin[np.argmax(T[chin, 2])])
		self.tris = head.tris[np.isin(head.tris, skin).all(1)]
		# the tongue: a ring at the tip and one ROOT_BACK behind it, whose centroids are its centre line
		tv = np.nonzero(head.groups['tongue'] > 0.5)[0]
		tip = tv[np.argmax(T[tv, 2] + tongue_full[0, tv, 2])]
		d = np.linalg.norm(T[tv] - T[tip], axis=1)
		self.tip_ring, self.root_ring = tv[d < 0.006], tv[np.abs(d - 0.013) < 0.002]
		self.tip_d = tongue_full[:, self.tip_ring].mean(1)
		self.root_d = tongue_full[:, self.root_ring].mean(1)
		front = T[tv[T[tv, 2] > T[tip, 2] - 0.015]]
		self.half_w = float(np.clip(np.ptp(front[:, 0]) / 2, 0.01, 0.02))
		self.half_h = float(np.clip(np.ptp(front[:, 1]) / 2, 0.004, 0.009))

	def nearest(self, p):
		return int(self.skin[np.argmin(((self.T[self.skin] - np.asarray(p)) ** 2).sum(1))])

	def patch(self, v):
		"""The vertex, and two of its triangles' corners for a surface frame that rides the expression."""
		if not hasattr(self, '_patch'):
			self._patch = {}
		if v not in self._patch:
			ring = self.skin[np.linalg.norm(self.T[self.skin] - self.T[v], axis=1) < 0.009]
			self._patch[v] = ring
		return self._patch[v]


def kit(face):
	k = rt._get(face, 'el_kit')
	if k is None:
		k = Kit(rt.model(face), rt.tongue_prep(face).full)
		rt._set(face, 'el_kit', k)
	return k


def shown(face):
	return None if rt._get(face, 'gnm_target') is None else rt._get(face, 'gnm_shown')


class Placed:
	"""The head as drawn: place() takes bind-space points riding the skull into the rendered head's space."""

	def __init__(self, face):
		self.face = face
		self.e, R, t, self.tongue = shown(face)
		self.vb = rt.bind(face)[0]
		self.joints = rt.drawn_joints(face, R, t)
		self.R, self.t, self.o = self.joints[1]

	def place(self, p):
		return (p - self.o) @ self.R.T + self.t

	def skin(self, v):
		"""Bind-space vertices with this frame's expression and snap."""
		v = np.atleast_1d(v)
		head = rt.model(self.face)
		p = self.vb[v] + (np.asarray(self.e, np.float32) @ head.E[:, v].reshape(head.E.shape[0], -1)).reshape(-1, 3)
		if self.face.par.Snapface and rt.overlay(self.face):
			p = p + rt.snap(self.face).out[v]
		return p.astype(np.float64)


def _dt(comp):
	now = td.absTime.seconds
	last = rt._get(comp, 'time', now)
	rt._set(comp, 'time', now)
	return now, min(0.1, max(0.0, now - last))


def cook_tubes(scriptOp, comp, face, rows, fill):
	"""rows tubes of gnm_props.tube; fill(out, Placed, now, dt) writes them. Hidden (radius 0) at level 0."""
	out = np.zeros((rows * 3, S, 4), np.float32)
	now, dt = _dt(comp)
	if shown(face) is not None:
		fill(out, Placed(face), now, dt)
	scriptOp.copyNumpyArray(out)


# ---- the tubes

def horns(comp, face):
	p, lv = comp.par, _level(comp)[0]
	key = tuple(float(x) for x in (p.Length, p.Thickness, p.Curl, p.Splay))
	shape = rt._get(comp, 'shape')
	if shape is None or shape[0] != key:
		shape = (key, gnm_props.horn(*key))
		rt._set(comp, 'shape', shape)
	c, r = shape[1]

	def fill(out, h, now, dt):
		if lv <= 0.01:
			return
		k = kit(face)
		# they push out of the skin: length first, then girth
		g = 1 - (1 - lv) ** 2
		for i, s in enumerate((1, -1)):
			q = h.skin(k.horns[i])[0] + c * [s, 1, 1] * g
			out[3 * i:3 * i + 3] = gnm_props.tube(h.place(q), r * (0.35 + 0.65 * lv) * min(1, lv * 6), h.R[:, 0], 0.85)
	return fill


def halo(comp, face):
	"""The ring, then two wider tubes of light around it."""
	p, lv = comp.par, _level(comp)[0]

	def fill(out, h, now, dt):
		if lv <= 0.01:
			return
		k = kit(face)
		a = np.linspace(0, 2 * math.pi, S)
		rad = float(p.Radius) * lv * (2 - lv)
		tilt = math.radians(float(p.Tilt)) + 0.05 * math.sin(now * 0.9)
		c = np.stack([np.cos(a) * rad, np.zeros(S), np.sin(a) * rad], 1)
		tr = np.array([[1, 0, 0], [0, math.cos(tilt), -math.sin(tilt)], [0, math.sin(tilt), math.cos(tilt)]])
		y = h.vb[k.crown, 1] + float(p.Height) + math.sin(now * 1.7) * 0.004 - (1 - lv) * 0.04
		c = h.place(c @ tr.T + [0, y, h.vb[k.crown, 2] - 0.01])
		for i, w in enumerate((1.0, 3.2, 8.0)):
			out[3 * i:3 * i + 3] = gnm_props.tube(c, float(p.Thickness) * w, h.R @ tr[:, 1], closed=True, ident=i)
			out[3 * i + 1, :, 3] = lv if i else 1.0
	return fill


def lasers(comp, face):
	"""Three layers (core, glow, haze) per eye, along the gaze."""
	_, l, r = _level(comp)

	def fill(out, h, now, dt):
		for i, g in enumerate((l, r)):
			if g < 0.01:
				continue
			Re, te, _ = h.joints[2 + i]
			fire = g * (0.88 + 0.12 * math.sin((now + i * 0.37) * 61) * math.sin((now + i * 0.37) * 23))
			# samples packed toward the eye: the beam runs 8 m past the camera
			c = te + np.outer(0.0115 + 8 * np.linspace(0, 1, S) ** 3, Re[:, 2])
			for j, rad in enumerate(gnm_props.BEAM_LAYERS):
				b = gnm_props.tube(c, rad * (0.6 + 0.4 * g) * float(comp.par.Width), Re[:, 0], ident=j)
				b[1, :, 3] = fire
				out[3 * (3 * i + j):3 * (3 * i + j) + 3] = b
	return fill


def rope(comp, face):
	"""The tongue unrolls while its trigger holds and the mouth is open."""
	p, lv = comp.par, _level(comp)[0]
	rp = rt._get(comp, 'rope')
	if rp is None:
		rp = gnm_props.Rope()
		rt._set(comp, 'rope', rp)

	def fill(out, h, now, dt):
		if lv < 0.02:
			rp.x = None
			return
		k = kit(face)
		w = np.asarray(h.tongue)
		place = h.place
		tip = place(h.vb[k.tip_ring].mean(0) + w @ k.tip_d)
		root = place(h.vb[k.root_ring].mean(0) + w @ k.root_d + [0, 0.004, 0])
		chin_r = 0.035
		chin = place(h.skin(k.chin)[0] + [0, 0.004, -chin_r])
		throat = place(np.array([0, 0.27, 0.035]))
		x = rp.step(dt, root, tip, lv * float(p.Length), [(chin.tolist(), chin_r + k.half_h), (throat.tolist(), 0.085 + k.half_h)],
			gravity=float(p.Gravity), bend=0.25 + 0.65 * (1 - lv) ** 0.5)
		c, total = gnm_props.resample(x, S)
		s = np.linspace(0, 1, S)
		cap = min(k.half_w * 1.2, total * 0.5)
		end = np.clip((1 - s) * total / cap, 0, 1)
		width = k.half_w * (1 - 0.2 * s) * np.sqrt(1 - (1 - end) ** 2)
		out[:] = gnm_props.tube(c, width, h.R[:, 0], k.half_h / k.half_w)
	return fill


# ---- attachments

def cook_anchor(scriptOp, comp, face):
	"""tx ty tz rx ry rz for an attachment's Geometry COMP. Ride = skull: turns with the head. skin: sits on
	the surface, moving and tilting with the expression under it."""
	names = ('tx', 'ty', 'tz', 'rx', 'ry', 'rz')
	vals = [0.0, 0.0, 100.0, 0.0, 0.0, 0.0]  # nothing to stand on yet: far behind the camera
	if shown(face) is not None:
		h, k, p = Placed(face), kit(face), comp.par
		key = str(p.Anchor)
		v = rt._get(comp, 'anchor')
		if v is None or v[0] != key:
			v = (key, k.nearest(ANCHORS[key]))
			rt._set(comp, 'anchor', v)
		v = v[1]
		R = h.R
		if str(p.Ride) == 'skin':
			q = h.skin(k.patch(v))
			c = q.mean(0)
			n = np.linalg.svd(q - c, full_matrices=False)[2][2]  # the patch's plane
			if n @ (h.vb[v] - np.array([0, 0.28, 0.02])) < 0:
				n = -n
			up = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([0.0, 0.0, -1.0])
			x = np.cross(up, n)
			x /= np.linalg.norm(x)
			F = np.stack([x, np.cross(n, x), n], 1)
			R, at = h.R @ F, h.skin(v)[0]
		else:
			F, at = np.eye(3), h.vb[v].astype(np.float64)
		off = np.array([float(p.Offsetx), float(p.Offsety), float(p.Offsetz)]) / 1000
		t = h.place(at + F @ off)
		M = td.tdu.Matrix(*[float(a) for a in np.block([[R, t[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]).T.ravel()])
		_, rot, tr = M.decompose()
		vals = [*tr, *rot]
	scriptOp.clear()
	scriptOp.numSamples = 1
	for n, x in zip(names, vals):
		scriptOp.appendChan(n)[0] = float(x)
