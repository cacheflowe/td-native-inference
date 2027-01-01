# Tongue from GLR: the 5 OpenXR tongue shapes (tongue_out / _left / _right / _up / _down) solved per frame
# from GLR's tongue landmarks, replacing GMR's tongue. Port of r3f-examples src/face/gnm/tongueFit.js
# (c78724b); there MediaPipe's blendshapes and a PnP give the head, here GMR does.
#
# Which GLR points are tongue: those whose GNM vertex is in the head's `tongue` vertex group (66 of 729).
# NOT "points 663..728": GLR's output is dense_663_with_tongue (663 face + 66 tongue is a COUNT); 38 tongue
# points sit among the first 663 and 38 neck / jaw skin points among the last 66.
#
# Why replace GMR's tongue rather than add to it: GMR's 383 PCA expression does move the tongue (it spans
# the OpenXR tongue shapes to 2-6 % residual) and on tongue-out frames it does stick it out (15-25 mm), but
# not where GLR sees it: 10-16 px off at sigma ~5, while the replacement lands within 2-5 px. Added on top,
# tongue_out stayed at 0 (the shapes are clamped to [0, 1] and can't take GMR's tongue back). So on the
# tongue mesh (its own component, hard 0/1 group) the deformer uses jaw0 * jaw_drop + sum tau_j * T_j
# instead of GMR's expression; jaw0 is GMR's jaw opening read off its lower teeth (least squares of GMR's
# displacement there onto jaw_drop's), so the tongue still rides the jaw when the fit is off or lost.
#
# GMR's head placement also drifts when the face changes a lot: on Google's tongue-out frames its posed
# face sat 25-38 px above GLR's points (half of that went away with black instead of edge-repeat padding of
# a crop that leaves the image). align() takes GMR's head rigidly onto GLR's anchor points (head-joint
# points expressions move least) first: 5 px.
#
# Model, per tongue point p (GNM vertex v), after align():
#   X_p(tau) = c_v + A_v * (jaw0 J_v + sum_j tau_j T_jv)   (j over the 5 tongue shapes + jaw_drop)
#   x_p      = pi(X_p)                                      (pinhole, OpenCV axes, focal from Camera FOV)
#   min sum_p rho(|x_p - obs_p|^2 / sigma_p^2) + lambda |tau|^2,  tau in [0, 1]
# c_v is the posed rest position; LBS is linear in the bind position, so A_v = sum_j w_jv * R_world_j.
# jaw_drop is a nuisance unknown, an offset on jaw0 (prior centred on 0, in [-1, 1]), used only inside the
# solve: in the browser, with it fixed a wide yawn (tongue lying low in an open mouth) read as tongue_out
# 0.7; freed, 0. Gauss-Newton on 6 unknowns, clamped to the box.
#
# No sigma gate: GLR is confident about a tongue at rest behind closed lips (sigma ~1.5 ROI px), so
# closed-mouth frames pull tau to 0 themselves; a stuck-out tongue comes back with sigma 3-7, still well
# placed, so every point is used at weight 1 / sigma^2 (the tip is the least certain and the most
# informative).
#
# Results. Browser (Google's 4 GNM sample clips, MediaPipe + tracked GLR, template head, 60 deg camera):
# tongue_out 0.7-0.9 through every tongue-out stretch, 0 at rest, in smiles, puckers and the yawn. This
# port with a per-frame GLR fit as the head (build/gnm/test_tongue_fit.py): the same stretches, 0.7-0.9.
# In TD with GMR (frames 0, 36, 48 of two clips): tongue_out 0.75-1.0 on the tongue frames, 0 at rest,
# tongue points 2-5 px. Sideways (tongue into a cheek) is weak; face-on, "out" is mostly depth, so out +
# down can split differently with the same image fit. About 2 ms a frame on the main thread.
import math

import numpy as np

import gnm_head

TONGUE_SHAPES = ['tongue_out', 'tongue_left', 'tongue_right', 'tongue_up', 'tongue_down']
SOLVED = TONGUE_SHAPES + ['jaw_drop']
TONGUE_FILE = 'models/onnx/gnm/gnm_openxr_tongue.npz'
DEFAULTS = {'iterations': 5, 'prior': 2.0, 'sigma_floor': 1.0, 'huber': 3.0, 'jaw': True, 'jaw_prior': 2.0}


def tongue_points(head, landmark_indices):
	"""GLR point indices whose GNM vertex is on the tongue mesh (66)."""
	g = head.groups['tongue']
	idx = np.asarray(landmark_indices)
	return np.nonzero(g[idx] > 0.5)[0]


class Prepared:
	"""Per-head data: tongue points and their 6 solved shapes, plus the anchor points the pose is aligned on."""

	def __init__(self, head, landmark_indices, path=TONGUE_FILE, anchor_quantile=0.5, anchor_stride=2):
		idx = np.asarray(landmark_indices)
		self.points = tongue_points(head, landmark_indices)
		self.verts = idx[self.points]
		# Anchors: head-joint points off the tongue that expressions move least (forehead, nose, eye corners)
		head_pts = np.nonzero(head.W[1, idx] >= 0.9)[0]
		head_pts = head_pts[~np.isin(head_pts, self.points)]
		energy = (head.E[:, idx[head_pts], :] ** 2).sum(axis=(0, 2))
		self.anchors = np.sort(head_pts[np.argsort(energy, kind='stable')[:round(len(head_pts) * anchor_quantile)]])[::anchor_stride]
		self.all_verts = np.concatenate([self.verts, idx[self.anchors]])
		z = np.load(gnm_head.find(path))
		names = [str(n) for n in z['names']]
		basis = z['basis'].astype(np.float32)                                 # (6, V, 3)
		self.T = np.stack([basis[names.index(s), self.verts] for s in SOLVED], 1)  # (n, 6, 3)
		self.full = np.stack([basis[names.index(s)] for s in SOLVED])        # (6, V, 3): the GPU's tiles
		self.mask = head.groups['tongue'] > 0.5                               # (V,) the tongue mesh
		# jaw0: GMR's displacement of the lower teeth projected onto jaw_drop's (every 8th vertex is plenty)
		teeth = np.nonzero(head.groups['lower_teeth_and_gums'] > 0.5)[0][::8]
		self.teeth_E = head.E[:, teeth].astype(np.float64).reshape(head.E.shape[0], -1)
		jaw = basis[names.index('jaw_drop'), teeth].astype(np.float64).ravel()
		self.teeth_jaw = jaw / (jaw @ jaw)
		self.jaw_E = self.teeth_E @ self.teeth_jaw                             # (383,)
		self.W = head.W[:, self.all_verts].T.astype(np.float64)               # (n + anchors, 4)

	def rest(self, head, beta):
		"""Identity-baked vertices (tongue, then anchors) and joints, cached per identity (baking the whole
		mesh every frame would cost more than the solve)."""
		b = np.zeros(head.I.shape[0]) if beta is None else np.asarray(beta, np.float64)
		key = b.tobytes()
		if getattr(self, '_key', None) != key:
			v = self.all_verts
			self._key = key
			self._vb = head.T[v].astype(np.float64) + np.tensordot(b, head.I[:, v].astype(np.float64), axes=1)
			self._jb = head.J.astype(np.float64) + np.tensordot(b, head.Q.astype(np.float64), axes=1)
			self._E = head.E[:, v[len(self.verts):]].astype(np.float64).reshape(head.E.shape[0], -1)  # anchors only
		return self._vb, self._jb, self._E


def jaw_opening(prep, expression):
	"""GMR's jaw opening as a jaw_drop weight (from its lower teeth)."""
	return float(np.asarray(expression, np.float64) @ prep.jaw_E)


def posed(prep, head, beta, expression, rotmats, translation):
	"""Camera-space (OpenCV) positions for GMR's frame, tongue vertices then anchors, the tongue's LBS
	matrices A_v (as GNMHead.forward, restricted to these vertices) and jaw0. The tongue rows carry no
	GMR expression, only jaw0 * jaw_drop (see the header)."""
	vb, jb, E = prep.rest(head, beta)
	R = np.asarray(rotmats, np.float64).reshape(4, 3, 3)
	Rw, tw = [], []
	for j, p in enumerate(head.parents):
		if p < 0:
			Rw.append(R[j])
			tw.append(jb[j] + np.asarray(translation, np.float64))
		else:
			Rw.append(Rw[p] @ R[j])
			tw.append(Rw[p] @ (jb[j] - jb[p]) + tw[p])
	n = len(prep.verts)
	jaw0 = jaw_opening(prep, expression)
	bind = vb.copy()
	bind[:n] += jaw0 * prep.T[:, 5]
	bind[n:] += (np.asarray(expression, np.float64) @ E).reshape(-1, 3)
	# sum_j w_j (R_j (p - o_j) + t_j) = A p + b, with A and b blended first
	Rj = np.array(Rw)
	off = np.array(tw) - np.einsum('jab,jb->ja', Rj, jb)
	A = (prep.W @ Rj.reshape(4, 9)).reshape(-1, 3, 3)
	c = np.einsum('nab,nb->na', A, bind) + prep.W @ off
	A = A[:n]
	return c, A, jaw0


def _skew(v):
	z = np.zeros(len(v))
	return np.stack([np.stack([z, -v[:, 2], v[:, 1]], 1), np.stack([v[:, 2], z, -v[:, 0]], 1),
		np.stack([-v[:, 1], v[:, 0], z], 1)], 1)


def align(prep, c, focal, cx, cy, xy, sigma, iterations=4, huber=3.0, sigma_floor=1.0):
	"""Rigid correction (R, t) of GMR's head onto GLR's anchor points: GMR's head placement is a regression
	that can sit 15-30 px off when the face changes a lot (tongue out), while GLR's points stay put, and the
	tongue shapes would otherwise soak that up (measured on Google's sample clips in TD, Dec 20, 2026).
	Rotates about the anchors' centroid. Returns (R, t, rms_px) with X' = R X + t."""
	n = len(prep.verts)
	X0 = c[n:]
	obs = xy[prep.anchors].astype(np.float64)
	s = np.maximum(sigma_floor, sigma[prep.anchors].astype(np.float64))
	w0 = 1.0 / (s * s)
	m = X0.mean(0)
	R, d = np.eye(3), np.zeros(3)
	rms = math.inf
	for it in range(iterations + 1):
		Y = (X0 - m) @ R.T
		X = Y + m + d
		iz = 1.0 / X[:, 2]
		e = obs - np.stack([focal * X[:, 0] * iz + cx, focal * X[:, 1] * iz + cy], 1)
		e2 = (e * e).sum(1)
		rms = float(np.sqrt(e2.mean()))
		if it == iterations:
			break
		r = np.sqrt(e2 * w0)
		w = w0 * np.where(r > huber, huber / np.maximum(r, 1e-12), 1.0)
		dX = np.concatenate([-_skew(Y), np.broadcast_to(np.eye(3), (len(Y), 3, 3))], 2)   # (k, 3, 6)
		Ju = focal * (dX[:, 0] * iz[:, None] - X[:, 0:1] * dX[:, 2] * (iz * iz)[:, None])
		Jv = focal * (dX[:, 1] * iz[:, None] - X[:, 1:2] * dX[:, 2] * (iz * iz)[:, None])
		H = (Ju * w[:, None]).T @ Ju + (Jv * w[:, None]).T @ Jv + 1e-6 * np.eye(6)
		g = (Ju * w[:, None]).T @ e[:, 0] + (Jv * w[:, None]).T @ e[:, 1]
		try:
			step = np.linalg.solve(H, g)
		except np.linalg.LinAlgError:
			break
		om = step[:3]
		th = float(np.linalg.norm(om))
		if th > 1e-12:
			k = om / th
			K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
			R = (np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K) @ R
		d = d + step[3:]
		if it < iterations - 1 and th < 1e-4 and np.abs(step[3:]).max() < 2e-5:
			break  # 0.02 mm: under a tenth of a pixel
	return R, m + d - R @ m, rms


def apply(prep, c, A, R, t):
	"""Tongue positions and LBS matrices after the rigid correction."""
	n = len(prep.verts)
	return c[:n] @ R.T + t, np.einsum('ab,nbc->nac', R, A)


def solve(prep, c, A, focal, cx, cy, xy, sigma, tau0=None, opts=None):
	"""tau (5) for the tongue shapes. xy: (729, 2) GLR points in image px, top-down; sigma: (729,) image
	px. Returns (tau, jaw, rms_px); tau0 is the warm start."""
	o = {**DEFAULTS, **(opts or {})}
	J = 6 if o['jaw'] else 5
	obs = xy[prep.points].astype(np.float64)
	s = np.maximum(o['sigma_floor'], sigma[prep.points].astype(np.float64))
	w0 = 1.0 / (s * s)
	D = np.einsum('nab,njb->nja', A, prep.T[:, :J])            # (n, J, 3): camera-space offset per shape
	tau = np.zeros(J)
	if tau0 is not None:
		tau[:5] = np.clip(tau0, 0, 1)
	lam = np.array([o['prior']] * 5 + [o['jaw_prior']] * (J - 5))
	rms = math.inf
	for it in range(o['iterations'] + 1):
		X = c + np.einsum('j,nja->na', tau, D)
		z = X[:, 2]
		if np.any(z <= 1e-6):
			return np.zeros(5), 0.0, math.inf
		iz = 1.0 / z
		e = obs - np.stack([focal * X[:, 0] * iz + cx, focal * X[:, 1] * iz + cy], 1)
		e2 = (e * e).sum(1)
		rms = float(np.sqrt(e2.mean()))
		if it == o['iterations']:
			break
		r = np.sqrt(e2 * w0)
		w = w0 * np.where(r > o['huber'], o['huber'] / np.maximum(r, 1e-12), 1.0)
		Ju = focal * (D[:, :, 0] * iz[:, None] - X[:, 0:1] * D[:, :, 2] * (iz * iz)[:, None])
		Jv = focal * (D[:, :, 1] * iz[:, None] - X[:, 1:2] * D[:, :, 2] * (iz * iz)[:, None])
		H = (Ju * w[:, None]).T @ Ju + (Jv * w[:, None]).T @ Jv + np.diag(lam)
		g = (Ju * w[:, None]).T @ e[:, 0] + (Jv * w[:, None]).T @ e[:, 1] - lam * tau
		try:
			d = np.linalg.solve(H, g)
		except np.linalg.LinAlgError:
			break
		tau = np.clip(tau + d, [0] * 5 + [-1] * (J - 5), 1)
	return tau[:5].copy(), float(tau[5]) if J > 5 else 0.0, rms


def frame(prep, head, beta, expression, rotmats, translation, focal, cx, cy, xy, sigma, tau0=None, opts=None):
	"""One frame: GMR's values + GLR's points -> (tau (5), jaw0, stats). xy / sigma None (no GLR): tau 0,
	the tongue rides GMR's jaw."""
	c, A, jaw0 = posed(prep, head, beta, expression, rotmats, translation)
	if xy is None:
		return np.zeros(5), jaw0, {}
	R, t, anchor_rms = align(prep, c, focal, cx, cy, xy, sigma)
	c, A = apply(prep, c, A, R, t)
	tau, jaw, rms = solve(prep, c, A, focal, cx, cy, xy, sigma, tau0, opts)
	return tau, jaw0, {'anchor_px': anchor_rms, 'tongue_px': rms, 'jaw_offset': jaw, 'R': R, 't': t}
