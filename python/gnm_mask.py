# GNM Head as a mask: everything that holds the drawn head on the face in the video. GMR gives the head
# (expression, rotations, translation); GLR's 729 landmarks, which are GNM vertices, correct and measure it.
# Ported from r3f-examples src/face (glrRoi.js, alignment.js, residualCorrection.js, maskFilter.js,
# tongueFit.js' lip gap; Dec 21, 2026), where GLR + 55 OpenXR shapes drive the head instead of GMR.
#
# Per new tracker result:
#   box      the next crop from GLR's own points (MediaPipe only finds the face)      next_box
#   align    GMR's head moved rigidly onto GLR's anchor points (gnm_tongue_fit.align)  align_pose
#   filter   One Euro, with speeds measured in image px                               Filter
#   snap     what's still off at each point, spread over the mesh                     Snap
#   measure  GLR's points against the head as drawn, px                               Points.measure / Jitter
# Conventions: OpenCV camera (x right, y down, z forward), pixels top-down, meters. No TouchDesigner in here.
import math

import numpy as np

SHOW_SIGMA = 4.0      # ROI px: above this GLR is guessing (tongue behind the lips, jaw under a collar)
GLR_EXPANSION = 0.2
REF_FOCAL_DIAG = math.hypot(1280, 720)  # filter speeds are px of a 1280 x 720 image, whatever the camera


# ---- the face box

def track_quality(sigma):
	"""GLR has no face / no-face output; its uncertainty is one. sigma: (729,) ROI px. Real faces have a
	median around 1.6, a crop without a face large flat values."""
	s = sigma[:663]
	med = float(np.median(s))
	return med <= 3.5 and float((s <= SHOW_SIGMA).mean()) >= 0.5


def next_box(xy, W, H):
	"""(cx, cy, side) in px for the next crop: the box of all points, clipped to the image, squared on its
	longer side, x1.2 (GNM's predict_from_rois; the same framing GMR expects)."""
	p = np.clip(xy, 0, [W, H])
	lo, hi = p.min(0), p.max(0)
	side = float((hi - lo).max())
	if side < 16:
		return None
	c = (lo + hi) / 2
	return float(c[0]), float(c[1]), side * (1 + GLR_EXPANSION)


# ---- rotations

def orthonormal(R):
	"""Gram-Schmidt on columns 0 and 1, as the deformer's blendRot does. R: (..., 3, 3)."""
	x = R[..., :, 0] / np.linalg.norm(R[..., :, 0], axis=-1, keepdims=True)
	y = R[..., :, 1] - (R[..., :, 1] * x).sum(-1, keepdims=True) * x
	y = y / np.linalg.norm(y, axis=-1, keepdims=True)
	return np.stack([x, y, np.cross(x, y)], -1)


def rotvec(R):
	"""Rotation vector of small rotations."""
	return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def world(parents, jb, R, t):
	"""Joint world rotations and origins; t is GMR's translation (added to the neck)."""
	Rw, tw = [], []
	for j, p in enumerate(parents):
		if p < 0:
			Rw.append(R[j])
			tw.append(jb[j] + t)
		else:
			Rw.append(Rw[p] @ R[j])
			tw.append(Rw[p] @ (jb[j] - jb[p]) + tw[p])
	return Rw, tw


def align_pose(jb, R, t, Ra, ta):
	"""GMR's neck rotation and translation after a camera-space rigid move X' = Ra X + ta: the one the tongue
	fit finds from GMR's head to GLR's anchor points (gnm_tongue_fit.align, in its frame() stats)."""
	out = np.array(R, np.float64)
	out[0] = Ra @ out[0]
	return out, Ra @ (jb[0] + t) + ta - jb[0]


# ---- GLR's points on the model

class Points:
	"""The GLR points that aren't on the tongue, posed on the CPU exactly as the deformer poses the mesh."""
	FACE, LIPS, EYES = 0, 1, 2

	def __init__(self, head, landmark_indices, tongue_points):
		idx = np.asarray(landmark_indices)
		self.points = np.setdiff1d(np.arange(len(idx)), tongue_points)
		self.verts = v = idx[self.points]
		self.head = head
		self.E = head.E[:, v].reshape(head.E.shape[0], -1).astype(np.float32)
		self.W = head.W[:, v].astype(np.float64)
		T = head.T[v]
		self.region = np.zeros(len(v), np.int64)
		self.region[(np.abs(T[:, 0]) < 0.028) & (T[:, 1] > 0.215) & (T[:, 1] < 0.27) & (T[:, 2] > 0.112)] = self.LIPS
		for j in (2, 3):
			d = T - head.J[j]
			self.region[((d[:, :2] ** 2).sum(1) < 0.021 ** 2) & (d[:, 2] > -0.01)] = self.EYES

	def pose(self, vb, jb, e, R, t, snap=None):
		"""Camera-space points and their skinning matrices. vb: the identity-baked mesh; snap: (V, 3) or None."""
		bind = (vb[self.verts] + (np.asarray(e, np.float32) @ self.E).reshape(-1, 3)).astype(np.float64)
		if snap is not None:
			bind += snap[self.verts]
		Rw, tw = world(self.head.parents, jb, R, t)
		Rj = np.array(Rw)
		off = np.array(tw) - np.einsum('jab,jb->ja', Rj, jb)
		A = (self.W.T @ Rj.reshape(4, 9)).reshape(-1, 3, 3)
		return np.einsum('nab,nb->na', A, bind) + self.W.T @ off, A

	def moved(self, X, A, snap):
		"""pose()'s points with snap added: skinning is linear in the bind position."""
		return X + np.einsum('nab,nb->na', A, snap[self.verts].astype(np.float64))

	def measure(self, px, xy, sigma_roi):
		"""Median px between the drawn head and GLR's visible points: all, p90, lips, eyes."""
		ok = sigma_roi[self.points] <= SHOW_SIGMA
		d = np.hypot(*(px - xy[self.points]).T)
		def med(m):
			return float(np.median(d[m])) if m.any() else 0.0
		return {'align': med(ok), 'p90': float(np.percentile(d[ok], 90)) if ok.any() else 0.0,
			'lips': med(ok & (self.region == self.LIPS)), 'eyes': med(ok & (self.region == self.EYES))}


def project(X, focal, W, H):
	return X[:, :2] * (focal / np.maximum(X[:, 2:3], 1e-6)) + [W / 2, H / 2]


class Jitter:
	"""Median second difference over the last three results, px: 0 for a still or steadily moving face."""

	def __init__(self):
		self.ring = []

	def push(self, px):
		self.ring = (self.ring + [np.array(px)])[-3:]
		if len(self.ring) < 3:
			return 0.0
		a, b, c = self.ring
		return float(np.median(np.hypot(*(a - 2 * b + c).T)))


# ---- snap to face

class Snap:
	"""At each GLR point on the skull the in-image shift that puts the drawn vertex on GLR's point, turned back
	through the skinning, clamped, eased, and spread to the vertices around it (Shepard weights over the 8
	nearest points within RADIUS). Measured against the uncorrected model, so it can't run away."""
	RADIUS, NEIGHBOURS, EPS = 0.025, 8, 0.0005
	MAX_SHIFT = 0.006     # m: more than this is a tracking error, not shape
	SIGMA_REF = 2.0       # ROI px (GLR's median on a clear face is 1.6): full confidence up to here, (ref / sigma)^2
	                      # above. In image px a face filling the frame counted as unsure and was corrected by a third
	EASE = 0.5            # per result

	def __init__(self, points):
		head = points.head
		self.sel = np.nonzero(points.W[1] >= 0.9)[0]  # rows of Points
		P = head.T[points.verts[self.sel]].astype(np.float64)
		rigid = np.zeros(head.V, bool)  # their own meshes: skin corrections must not dent them
		for g in ('tongue', 'eyes', 'teeth', 'gums'):
			rigid |= head.groups[g] > 0.5
		near, idx, wts, fade = [], [], [], []
		for a in range(0, head.V, 2048):
			d2 = ((head.T[a:a + 2048, None].astype(np.float64) - P[None]) ** 2).sum(2)
			k = np.argpartition(d2, self.NEIGHBOURS, axis=1)[:, :self.NEIGHBOURS]
			dk = np.take_along_axis(d2, k, 1)
			w = np.where(dk < self.RADIUS ** 2, 1 / (dk + self.EPS ** 2), 0)
			r = np.sqrt(dk.min(1))
			u = np.clip((self.RADIUS - r) / (self.RADIUS * 0.5), 0, 1)
			m = (r < self.RADIUS) & ~rigid[a:a + 2048]
			near.append(np.nonzero(m)[0] + a)
			idx.append(k[m])
			wts.append(w[m] / w[m].sum(1, keepdims=True))
			fade.append((u * u * (3 - 2 * u))[m])
		self.verts = np.concatenate(near)
		self.idx = np.concatenate(idx)
		self.wts = np.concatenate(wts).astype(np.float32)
		self.fade = np.concatenate(fade).astype(np.float32)
		self.out = np.zeros((head.V, 3), np.float32)
		self.reset()

	def reset(self):
		self.delta = np.zeros((len(self.sel), 3), np.float32)
		self.conf = np.zeros(len(self.sel), np.float32)
		self.out[:] = 0

	def update(self, points, X, A, focal, W, H, xy, sigma_roi):
		"""X, A: Points.pose without snap. Returns self.out, (V, 3) bind-space offsets."""
		s, p = self.sel, points.points[self.sel]
		z = X[s, 2]
		shift = (xy[p] - project(X[s], focal, W, H)) * (z / focal)[:, None]
		n = np.hypot(shift[:, 0], shift[:, 1])
		shift *= np.minimum(1, self.MAX_SHIFT / np.maximum(n, 1e-9))[:, None]
		d = np.einsum('nba,nb->na', A[s][:, :2], shift)  # A^T (dx, dy, 0)
		seen = sigma_roi[p] <= SHOW_SIGMA
		c = np.where(seen, np.minimum(1, (self.SIGMA_REF / np.maximum(sigma_roi[p], 1e-3)) ** 2), 0)
		self.delta[seen] += (self.EASE * (d - self.delta))[seen]
		self.conf += self.EASE * (c - self.conf)
		return self.spread()

	def fade_out(self):
		"""No GLR this frame: ease the correction away."""
		self.conf *= 1 - self.EASE * 0.3
		return self.spread()

	def spread(self):
		q = np.concatenate([self.delta * self.conf[:, None], self.conf[:, None]], 1)
		q = q.astype(np.float32)
		near = q.take(self.idx.ravel(), 0).reshape(-1, self.NEIGHBOURS, 4)
		m = np.einsum('nkc,nk->nc', near, self.wts)
		best = near[:, :, 3].max(1)
		# scaled by the best neighbour's confidence, not by the summed weight (a vertex next to an unseen point
		# gives that point nearly all the weight, and its sure neighbours would count for nothing)
		k = self.fade * best / np.maximum(m[:, 3], 1e-9)
		self.out[self.verts] = m[:, :3] * k[:, None]
		return self.out


# ---- closed lips hide the tongue

class LipGate:
	"""0 with the lips closed, 1 with them open. Behind closed lips GLR's tongue points are guesses, and a
	small tongue_out already reaches past where the lips meet. The gap is read on the midline between the
	upper lip's lowest and the lower lip's highest vertex, picked by how far jaw_drop moves them."""
	CLOSED, RAMP = 0.001, 0.003

	def __init__(self, head, jaw_drop):
		T = head.T
		m = (head.groups['skin'] > 0.5) & (np.abs(T[:, 0]) < 0.0015) & (T[:, 1] > 0.2) & (T[:, 1] < 0.25) & (T[:, 2] > 0.11)
		v = np.nonzero(m)[0]
		low = jaw_drop[v, 1] < -0.01
		self.lower = v[low][np.argmax(T[v[low], 1])]
		self.upper = v[~low][np.argmin(T[v[~low], 1])]
		self.dy = (head.E[:, self.upper, 1] - head.E[:, self.lower, 1]).astype(np.float64)

	def gap(self, vb, e):
		return float(vb[self.upper, 1] - vb[self.lower, 1] + np.asarray(e, np.float64) @ self.dy)

	def gate(self, vb, e):
		u = min(1.0, max(0.0, (self.gap(vb, e) - self.CLOSED) / self.RAMP))
		return u * u * (3 - 2 * u)


# ---- smoothing

def _alpha(cutoff, dt):
	return 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))


class Filter:
	"""One Euro with one cutoff per group (head pose, expression, eyes, tongue), its speed in image px/s:
	what the eye sees move. (Per channel, in meters and radians, a head moving 20 cm/s raised the cutoff by
	0.06 Hz, so the mask trailed by the full 1.5 Hz lag.) Velocities are low-passed signed, then sized:
	sizing first reads the trackers' noise as motion."""
	REACH, HEIGHT, EYE_R, TONGUE_M, VEL_CUTOFF = 0.1, 0.2, 0.012, 0.015, 1.0

	def __init__(self):
		self.t = None

	def __call__(self, now, e, R, t, tongue, points, mincut, beta, focal_ref):
		x = [np.asarray(e, np.float64), np.asarray(R, np.float64), np.asarray(t, np.float64), np.asarray(tongue, np.float64)]
		if mincut <= 0 or self.t is None or now - self.t > 0.5 or now < self.t:
			self.x, self.t = [a.copy() for a in x], now
			self.v = [np.zeros_like(x[0]), np.zeros((4, 3)), np.zeros(3), np.zeros_like(x[3])]
			return self.x
		dt = now - self.t
		if dt < 1e-4:
			return self.x
		self.t = now
		ad = _alpha(self.VEL_CUTOFF, dt)
		ve, vw, vt, vg = self.v
		ve += ad * ((x[0] - self.x[0]) / dt - ve)
		for j in range(4):
			vw[j] += ad * (rotvec(x[1][j] @ self.x[1][j].T) / dt - vw[j])
		vt += ad * ((x[2] - self.x[2]) / dt - vt)
		vg += ad * ((x[3] - self.x[3]) / dt - vg)
		z = max(0.05, float(x[2][2]))
		k = focal_ref / z
		pose = k * (np.hypot(vt[0], vt[1]) + self.REACH * (np.linalg.norm(vw[0]) + np.linalg.norm(vw[1])) + self.HEIGHT * abs(vt[2]) / z)
		move = np.linalg.norm((ve.astype(np.float32) @ points.E).reshape(-1, 3), axis=1)
		expr = k * float(np.percentile(move, 90))
		eyes = k * self.EYE_R * max(np.linalg.norm(vw[2]), np.linalg.norm(vw[3]))
		tong = k * self.TONGUE_M * float(np.abs(vg).max())
		self.speed = (pose, expr, eyes, tong)
		ap, ae, ay, ag = (_alpha(mincut + beta * s, dt) for s in self.speed)
		self.x[0] += ae * (x[0] - self.x[0])
		aj = np.array([ap, ap, ay, ay])[:, None, None]
		self.x[1] = orthonormal(self.x[1] + aj * (x[1] - self.x[1]))
		self.x[2] += ap * (x[2] - self.x[2])
		self.x[3] += ag * (x[3] - self.x[3])
		return self.x
