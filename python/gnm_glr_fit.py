# GNM identity (head shape) from GLR landmarks: a numpy port of r3f-examples' src/face/gnm/glrFit.js
# (the browser demo's fit; same model, solver and defaults), shared contract docs/gnm-face-puppet.md there.
#
# Every GLR point IS a GNM vertex (metadata landmark_indices), with its own uncertainty, so the solve
# needs no correspondence step and knows which points to trust.
#
#   x_img = project(R (T_v + B_v beta + D_v e_f) + t)   pinhole, focal from a diagonal FOV (GNM: 60 deg),
#                                                        principal point at the image center, OpenCV frame
#   minimise  sum_f sum_points huber(|x_obs - x_img| / sigma)^2 / F + prior |beta - beta0|^2
#             + sum_f expression_prior / F |e_f|^2
#
# D: the OpenXR variant's 55 surface expression shapes (models/onnx/gnm/gnm_openxr_expressions.npz,
# written by scripts/gnm/convert_models.py), each frame's weights e_f in [0, 1]: one-sided, so a shape
# can't be "un-smiled" to soak up identity. Fitting expression jointly lets every head point count
# without a held smile being read as bone.
#
# Levenberg-Marquardt over [beta (shared), per-frame pose (omega, t) and expression e], the per-frame
# blocks eliminated by Schur complement so only the K x K shape system is solved. Rotation updates are left-multiplied
# (R <- exp(omega) R). Huber IRLS on the sigma-normalised residual guards against occluded points GLR
# is still confident about.
#
# Points: every GLR point whose vertex follows the head joint (skin weight >= 0.9: neck vertices move with
# the neck bone), tongue included, every 2nd one. "663 face + 66 tongue" is a count, not an index split:
# the 66 points on the tongue mesh are interleaved (38 of them sit below index 663, and 38 points from 663
# up are jaw / neck skin), so select by vertex, never by position. A resting tongue in a closed mouth is
# placed confidently (sigma ~1.5 ROI px) and anchors the mouth: on the browser's 12 photos, index < 663
# gave 4.51 mm (sets 2.57 / 5.08), all head points without the tongue 4.72, with it 4.24 (2.52 / 4.65)
# (r3f-examples, Dec 20). On untextured renders (no visible mouth interior) the tongue points hurt.
# Every 2nd point: GLR points are dense (half the time, same accuracy). With expressions off, rigid_quantile < 1 keeps only the points expressions move least
# (the browser's first version; worse than the template on real photos, below).
#
# Browser results (r3f-examples 5a497f7, Dec 2026): 12 real photos (Google's fitter sample data: 4
# single images + 2 people x 4 views), skin RMS of the head identity displacement vs GMR camera-signature
# identity (whose own per-image spread is 1.4-1.7 mm): template 4.74 mm, rigid 35% / prior 10 6.56,
# joint expression / prior 30 4.51 (these defaults), prior 100 4.37. Prior 30 is far stronger than
# Google's ~0.006 because nothing else (no GMR init, no temporal terms) holds beta back.
# This port reproduces those numbers exactly (build/gnm/eval_glr_fit.py on the same processed photos).
#
# `beta0` (the prior's centre, and the start) lets GMR's identity seed the fit, as Google's own fitter
# does; the leading `components` are fitted, the rest keep beta0. On the same photos, leave-one-out
# (seed and fit on one view, score against the mean GMR-cam of the set's other three), the seeded fit
# is WORSE than GMR alone at every prior: 3.37 / 2.85 / 2.34 / 2.12 mm at prior 10 / 30 / 100 / 300 vs
# 2.08 mm for GMR alone. The reference is GMR itself, which favours GMR, but by this measure GLR
# landmarks don't add likeness to GMR's identity yet, so the TD component defaults to GMR's median.
# Mean expression weights on these photos: dimpler_l 0.88, dimpler_r 0.65 (as in the browser: likely a
# systematic GLR offset at the mouth corners).
import json
import math

import numpy as np

import gnm_head

DEFAULTS = {
	'components': 80,     # leading head identity components fitted (of 170)
	'prior': 30.0,        # lambda on |beta - beta0|^2 (data: sum |r|^2 / sigma^2, averaged over frames)
	'iterations': 12,
	'sigma_floor': 0.5,   # px, so a few over-confident points can't dominate
	'huber': 3.0,         # sigma units
	'fov_diagonal': 60.0,  # degrees, GNM's default camera
	'head_weight_min': 0.9,
	'limit': 4.0,         # |beta| clamp on the fitted components (sigma units of the identity prior)
	'rigid_quantile': 1.0,  # < 1: keep the points expressions move least (for expressions off)
	'expressions': True,    # fit OpenXR expression weights per frame, jointly with shape
	'expression_prior': 1.0,  # lambda_e on |e|^2 per frame (same scale as the data term)
	'point_stride': 2,
}
EXPRESSIONS = 'models/onnx/gnm/gnm_openxr_expressions.npz'
HEAD_JOINT = 1  # neck, head, left_eye, right_eye
FIT_FRAMES = 15  # cost grows with frames
MIN_FRAMES = 8


def focal_from_fov(width, height, fov_deg=60.0):
	return math.hypot(width, height) / 2 / math.tan(math.radians(fov_deg) / 2)


def select_points(head, landmark_indices, opts=None):
	"""GLR point indices used by the fit (see header)."""
	o = {**DEFAULTS, **(opts or {})}
	idx = np.asarray(landmark_indices)
	pts = np.nonzero(head.W[HEAD_JOINT, idx] >= o['head_weight_min'])[0]
	if o['rigid_quantile'] < 1:
		energy = (head.E[:, idx[pts], :] ** 2).sum(axis=(0, 2))
		keep = np.argsort(energy, kind='stable')[:round(len(pts) * o['rigid_quantile'])]
		pts = np.sort(pts[keep])
	return pts[::max(1, int(o['point_stride']))]


class Prepared:
	"""Per-point model data, built once per head model."""

	def __init__(self, head, landmark_indices, opts=None):
		self.o = {**DEFAULTS, **(opts or {})}
		self.points = select_points(head, landmark_indices, self.o)
		v = np.asarray(landmark_indices)[self.points]
		K = self.o['components']
		self.K = K
		self.tpl = head.T[v].astype(np.float64)                                     # (n, 3)
		self.basis = np.transpose(head.I[:K, v, :], (1, 2, 0)).astype(np.float64)    # (n, 3, K)
		self.dim = head.I.shape[0]
		self.D = np.zeros((len(v), 3, 0))
		self.expression_names = []
		if self.o['expressions']:
			z = np.load(gnm_head.find(self.o.get('expression_file') or EXPRESSIONS))
			self.D = np.transpose(z['basis'][:, v, :].astype(np.float64), (1, 2, 0))  # (n, 3, E)
			self.expression_names = [str(x) for x in z['names']]


def _exp_rot(w, R):
	th = float(np.linalg.norm(w))
	if th < 1e-12:
		return R
	k = w / th
	Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
	return (np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx) @ R


def _skew_rows(p):
	"""(n, 3) -> (n, 3, 3) with [p]x per row."""
	z = np.zeros(len(p))
	return np.stack([np.stack([z, -p[:, 2], p[:, 1]], 1), np.stack([p[:, 2], z, -p[:, 0]], 1),
		np.stack([-p[:, 1], p[:, 0], z], 1)], 1)


def fit(prep, frames, beta0=None, opts=None):
	"""One shared identity (+ a pose per frame) from GLR frames.

	frames: [{'xy': (729, 2) image px top-down, 'sigma': (729,) image px, 'width', 'height', 'focal'?}]
	beta0: (dim,) identity to start from and pull toward (e.g. GMR's median); None = the template.
	Returns {'identity': (dim,) float32, 'poses': [(R, t, expression weights)], 'rms_px', 'cost', 'iterations', 'peak',
	'points', 'frames'}."""
	o = {**prep.o, **(opts or {})}
	K, pts = prep.K, prep.points
	n, F = len(pts), len(frames)
	if not F:
		raise ValueError('gnm_glr_fit: no frames')
	scale = 1.0 / F
	b0 = np.zeros(prep.dim) if beta0 is None else np.asarray(beta0, np.float64).copy()
	mean = b0[:K].copy()
	cams = [(f.get('focal') or focal_from_fov(f['width'], f['height'], o['fov_diagonal']), f['width'] / 2,
		f['height'] / 2) for f in frames]
	obs, wts = [], []
	for f in frames:
		xy = np.asarray(f['xy'], np.float64)[pts]
		s = np.maximum(o['sigma_floor'], np.asarray(f['sigma'], np.float64)[pts])
		w = np.where(np.isfinite(xy).all(1) & np.isfinite(s), 1 / (s * s), 0.0)
		obs.append(np.nan_to_num(xy))
		wts.append(w)
	B = prep.basis
	D = prep.D if o['expressions'] else prep.D[:, :, :0]
	E = D.shape[2]
	P = 6 + E
	e_prior = o['expression_prior'] * scale

	def shape(b):
		return prep.tpl + B @ b

	beta = np.clip(mean.copy(), -o['limit'], o['limit'])
	X = shape(beta)
	poses = []
	for (f, cx, cy), xy, w in zip(cams, obs, wts):
		m = w > 0
		mx, my, mz = X[m].mean(0)
		ux, uy = xy[m].mean(0)
		sm = ((X[m, :2] - (mx, my)) ** 2).sum()
		su = ((xy[m] - (ux, uy)) ** 2).sum()
		Z = f * math.sqrt(sm) / math.sqrt(su)
		poses.append((np.diag([1.0, -1.0, -1.0]), np.array([(ux - cx) * Z / f - mx, (uy - cy) * Z / f + my, Z + mz]),
			np.zeros(E)))

	def residuals(X, R, t, cam, xy, w0):
		f, cx, cy = cam
		Xc = X @ R.T + t
		z = Xc[:, 2]
		if np.any(z[w0 > 0] <= 1e-6):
			return None
		uv = f * Xc[:, :2] / z[:, None] + (cx, cy)
		e = xy - uv
		r = np.sqrt((e ** 2).sum(1) * w0)
		return Xc, e, r

	def total_cost(b, ps):
		X = shape(b)
		c = o['prior'] * float(((b - mean) ** 2).sum())
		h = o['huber']
		for (R, t, e), cam, xy, w0 in zip(ps, cams, obs, wts):
			c += e_prior * float(e @ e)
			res = residuals(X + D @ e, R, t, cam, xy, w0)
			if res is None:
				return math.inf
			r = res[2]
			c += scale * float(np.where(r > h, 2 * h * r - h * h, r * r).sum())
		return c

	mu = 1e-3
	cost = total_cost(beta, poses)
	it = 0
	while it < o['iterations']:
		X = shape(beta)
		Hbb = np.zeros((K, K))
		gb = np.zeros(K)
		per = []
		for (R, t, ex), cam, xy, w0 in zip(poses, cams, obs, wts):
			f = cam[0]
			Xc, e, r = residuals(X + D @ ex, R, t, cam, xy, w0)
			wi = w0 * np.where(r > o['huber'], o['huber'] / np.maximum(r, 1e-12), 1.0) * scale
			iz = 1 / Xc[:, 2]
			Juv = np.zeros((n, 2, 3))  # d(u, v) / dXc
			Juv[:, 0, 0] = f * iz
			Juv[:, 0, 2] = -f * Xc[:, 0] * iz * iz
			Juv[:, 1, 1] = f * iz
			Juv[:, 1, 2] = -f * Xc[:, 1] * iz * iz
			Lc = np.concatenate([-_skew_rows(Xc - t), np.broadcast_to(np.eye(3), (n, 3, 3)),
				np.einsum('jk,nke->nje', R, D)], 2)       # dXc/d(omega, t, e)
			Jl = Juv @ Lc                                    # (n, 2, P)
			Jb = np.einsum('nij,jk,nkb->nib', Juv, R, B)    # (n, 2, K)
			Jlw = Jl * wi[:, None, None]
			Jbw = Jb * wi[:, None, None]
			Hll = np.einsum('nia,nib->ab', Jlw, Jl)
			Hlb = np.einsum('nia,nib->ab', Jlw, Jb)
			gl = np.einsum('nia,ni->a', Jlw, e)
			Hll[6:, 6:] += e_prior * np.eye(E)
			gl[6:] -= e_prior * ex
			Hbb += np.einsum('nia,nib->ab', Jbw, Jb)
			gb += np.einsum('nia,ni->a', Jbw, e)
			per.append((Hll, Hlb, gl))
		Hbb += o['prior'] * np.eye(K)
		gb -= o['prior'] * (beta - mean)
		accepted = False
		for _ in range(8):
			S = Hbb + np.diag(np.diag(Hbb)) * mu
			rhs = gb.copy()
			solved = []
			try:
				for Hll, Hlb, gl in per:
					H = Hll + np.diag(np.diag(Hll)) * mu + 1e-9 * np.eye(P)
					Wb = np.linalg.solve(H, Hlb)
					wg = np.linalg.solve(H, gl)
					S -= Hlb.T @ Wb
					rhs -= Hlb.T @ wg
					solved.append((Wb, wg))
				db = np.linalg.solve(S, rhs)
			except np.linalg.LinAlgError:
				mu *= 10
				continue
			nb = np.clip(beta + db, -o['limit'], o['limit'])
			nps = []
			for (Wb, wg), (R, t, ex) in zip(solved, poses):
				dl = wg - Wb @ db
				nps.append((_exp_rot(dl[:3], R), t + dl[3:6], np.clip(ex + dl[6:], 0, 1)))
			nc = total_cost(nb, nps)
			if nc < cost:
				accepted = True
				rel = (cost - nc) / cost
				beta, poses, cost = nb, nps, nc
				mu = max(1e-7, mu / 10)
				if rel < 1e-6:
					it = o['iterations']
				break
			mu *= 10
		it += 1
		if not accepted:
			break

	X = shape(beta)
	se, cnt = 0.0, 0
	for (R, t, ex), cam, xy, w0 in zip(poses, cams, obs, wts):
		e = residuals(X + D @ ex, R, t, cam, xy, w0)[1]
		m = w0 > 0
		se += float((e[m] ** 2).sum())
		cnt += int(m.sum())
	identity = b0.copy()
	identity[:K] = beta
	return {'identity': identity.astype(np.float32), 'poses': poses, 'expression_names': prep.expression_names, 'rms_px': math.sqrt(se / max(1, cnt)),
		'cost': cost, 'iterations': it, 'peak': float(np.abs(beta).max()), 'points': n, 'frames': F}


def evenly(items, count):
	if len(items) <= count:
		return list(items)
	return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]


if __name__ == '__main__':
	# Compare this point selection with the browser's (OpenXR-ranked), when the OpenXR head is cached.
	import os
	import sys
	sys.path.insert(0, os.path.dirname(__file__))
	import gnm_head
	head = gnm_head.GNMHead('models/onnx/gnm/gnm_head.npz')
	with open('models/onnx/gnm/glr_head_small_v4_0.metadata.json') as f:
		idx = json.load(f)['signatures'][0]['tasks'][0]['landmarks']['landmark_indices']
	mine = set(select_points(head, idx).tolist())
	xr = os.path.expanduser('~/.cache/gnm/models/v4_0/gnm_openxr_head.npz')
	if os.path.exists(xr):
		E = np.load(xr)['expression_basis']
		a = np.asarray(idx)
		base = np.nonzero(head.W[HEAD_JOINT, a] >= 0.9)[0]
		en = (E[:, a[base], :] ** 2).sum(axis=(0, 2))
		theirs = set(np.sort(base[np.argsort(en, kind='stable')[:round(len(base) * 0.35)]]).tolist())
		print(f'points {len(mine)}, shared with the OpenXR choice {len(mine & theirs)} of {len(theirs)}')
	else:
		print(f'points {len(mine)}')
