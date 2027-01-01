# GNM Head runtime in TouchDesigner: called from the GNM COMP's Script TOPs / CHOP (see
# scripts/lab/build_gnm.py). Loads gnm_head.npz once per COMP (kept in memory, never in comp.storage), uploads
# the static textures, parses GMR's Info DAT row into channels and captures the identity, and draws GLR's
# landmarks as a debug overlay.
# Per tracker result it parses the rows and, in Overlay, holds the head on GLR's points (gnm_mask); per frame
# it smooths. The AR elements are gnm_elements. Everything else cooks on load or on capture.
import json
import math

import numpy as np
import td

import gnm_glr_fit
import gnm_head
import gnm_mask
import gnm_props
import gnm_tongue_fit

NUM_E, NUM_R, NUM_T, NUM_I = 383, 36, 3, 253
# GMR's outputs in the Info DAT row, in ONNX output order: expression, rotmats, translation, identity
SLICES = {'e': (0, NUM_E), 'r': (NUM_E, NUM_E + NUM_R), 't': (NUM_E + NUM_R, NUM_E + NUM_R + NUM_T),
	'i': (NUM_E + NUM_R + NUM_T, NUM_E + NUM_R + NUM_T + NUM_I)}
TONGUE_CHANS = gnm_tongue_fit.TONGUE_SHAPES + ['tongue_jaw']
IDENTITY_ROT = np.tile(np.eye(3, dtype=np.float32), (4, 1, 1)).ravel()


def log(msg):
	print(f'[GNMHead] {msg}')


# Runtime state per COMP, in memory only: comp.storage is pickled into the .toe / tox (the model
# alone made the lab tox 62 MB, and a NaN filter state survived a restart).
_STATE = {}
_OLD_KEYS = ('gnm_model', 'gnm_joints', 'gnm_last', 'gnm_filter', 'gnm_capture')


def _get(comp, key, default=None):
	return _STATE.get((comp.path, key), default)


def _set(comp, key, value):
	_STATE[(comp.path, key)] = value


def _drop(comp, key):
	_STATE.pop((comp.path, key), None)


def single_thread():
	"""numpy's OpenBLAS to one thread. Its pool (14 here) fights TouchDesigner and the models for cores: a
	0.3 ms product stalled for up to 13 ms (Dec 22, 2026), and nothing per frame is big enough to gain."""
	import ctypes
	import glob
	import os
	for f in glob.glob(os.path.join(os.path.dirname(os.path.dirname(np.__file__)), 'numpy.libs', '*openblas*.dll')):
		lib = ctypes.CDLL(f)
		for name in ('scipy_openblas_set_num_threads64_', 'openblas_set_num_threads64_', 'openblas_set_num_threads'):
			if hasattr(lib, name):
				getattr(lib, name)(1)
				return


def ready(comp):
	"""The model files are there (a demo's Download page). The lab has no such parameter."""
	p = getattr(comp.par, 'Modelready', None)
	return p is None or bool(p.eval())


def model_file(comp, path):
	"""For a File In: the file, or nothing while it downloads (and evaluated again when it's there)."""
	return gnm_head.find(path) if ready(comp) else ''


def model(comp):
	head = _get(comp, 'gnm_model')
	if head is None:
		for k in _OLD_KEYS:  # left in storage by earlier versions
			comp.unstore(k)
		path = comp.par.Modeldata.eval() if hasattr(comp.par, 'Modeldata') else 'models/onnx/gnm/gnm_head.npz'
		single_thread()
		head = gnm_head.GNMHead(path)
		_set(comp, 'gnm_model', head)
		log(f'loaded {path}: {head.V} vertices')
	return head


def beta(comp):
	"""The locked identity: the beta table (one row of 253 values), or zeros."""
	t = comp.op('beta')
	if t is None or t.numRows < 1 or t.numCols < NUM_I:
		return np.zeros(NUM_I, np.float32)
	return np.array([float(c.val) for c in t.row(0)[:NUM_I]], np.float32)


# ---- Script TOP callbacks (cook once; force a cook to refresh)

def cook_bind(scriptOp, comp):
	head = model(comp)
	vb, jb = head.bake(beta(comp))
	# alpha = the tongue mesh: the deformer gives it the GLR tongue fit instead of GMR's expression
	scriptOp.copyNumpyArray(head.to_grid(np.concatenate([vb, tongue_prep(comp).mask[:, None]], 1), 4))
	_set(comp, 'gnm_joints', jb)
	_set(comp, 'gnm_bind', vb)
	_drop(comp, 'gnm_snap')  # corrections measured on the old shape
	deform = comp.op('deform')
	if deform is not None:
		for j in range(4):
			for a, x in zip('xyz', jb[j]):
				deform.par[f'vec{j}value{a}'] = float(x)


def cook_basis(scriptOp, comp):
	"""The 383 expression tiles, then the 5 OpenXR tongue shapes and jaw_drop (tiles 383..388,
	gnm_tongue_fit)."""
	head = model(comp)
	atlas = head.basis_atlas().astype(np.float32)
	g, tx = gnm_head.GRID, gnm_head.TILES_X
	for j, d in enumerate(tongue_prep(comp).full):
		k = gnm_head.NUM_EXPRESSION + j
		atlas[(k // tx) * g:(k // tx + 1) * g, (k % tx) * g:(k % tx + 1) * g] = head.to_grid(d, 4)
	scriptOp.copyNumpyArray(atlas)


def cook_skin(scriptOp, comp):
	scriptOp.copyNumpyArray(model(comp).skin_texture())


def cook_neighbors(scriptOp, comp):
	scriptOp.copyNumpyArray(model(comp).neighbor_atlas())


# ---- Script CHOP: the per-frame solve. Channels r0..r35, t0..t2, tongue_*, found and the measurements m_*;
# the deformer's 428 values go out as one channel (cook_coef_seq): naming every one cost 4 ms a frame

STATS = ['align', 'p90', 'lips', 'eyes', 'gmr_align', 'jitter', 'jitter_glr', 'lip_gap', 'ms', 'results']


def camera(comp):
	"""(focal px, W, H) of the source, from Camera FOV."""
	src = comp.op('src')
	W, H = (src.width, src.height) if src is not None else (1, 1)
	return gnm_glr_fit.focal_from_fov(W, H, float(getattr(comp.par, 'Camerafov', 60))), W, H


def overlay(comp):
	return str(getattr(comp.par, 'Mode', '')) == 'overlay'


def bind(comp):
	"""Identity-baked vertices and joints."""
	vb = _get(comp, 'gnm_bind')
	if vb is None:
		vb, jb = model(comp).bake(beta(comp))
		_set(comp, 'gnm_bind', vb)
		_set(comp, 'gnm_joints', jb)
	return vb, np.asarray(_get(comp, 'gnm_joints'), np.float64)


def points(comp):
	pts = _get(comp, 'gnm_points')
	if pts is None:
		pts = gnm_mask.Points(model(comp), glr_task()['landmark_indices'], tongue_prep(comp).points)
		_set(comp, 'gnm_points', pts)
	return pts


def snap(comp):
	st = _get(comp, 'gnm_snap')
	if st is None:
		st = gnm_mask.Snap(points(comp))
		_set(comp, 'gnm_snap', st)
	return st


# ---- frames: both models run in the background (OnnxTOP, Wait for Result off), so results arrive a frame or
# two late and not together. The roi DAT names each camera frame, the models hand the name back with their
# results, GMR's and GLR's of one frame are solved together, and the video shows exactly that frame.

VIDEO_SLOTS = 16  # the video Cache TOP's size: frame f is written to slot f % VIDEO_SLOTS
GLR_HISTORY = 8


def frame_id(comp):
	"""Changes when the source shows a new image, so a 30 fps camera isn't tracked 60 times a second."""
	info = comp.op('cam_info' if float(comp.op('src').par.index) >= 0.5 else 'still_info')
	length, index, shown = info['length'], info['true_index'], info['frames_displayed']
	if index is not None and length is not None:  # a Movie File In
		if length.eval() > 1:
			return int(index.eval())
	elif shown is not None:  # a Video Device In
		return int(shown.eval())
	return td.absTime.frame // 2


def feeding(comp):
	"""The Video Device In / Movie File In behind the demo's input, for frame_id; '' when it isn't one (30 a second
	then). Walked again every second: rewiring upstream doesn't tell us."""
	now = td.absTime.seconds
	path, at = _get(comp, 'gnm_feeding', ('', -10.0))
	if 0 <= now - at < 1.0:
		return path
	o, path = comp.op('still'), ''
	for _ in range(64):
		if o is None:
			break
		if o.OPType in ('videodeviceinTOP', 'moviefileinTOP'):
			path = o.path
			break
		if o.OPType == 'inTOP':
			c = o.parent().inputConnectors
			k = sorted((x for x in o.parent().children if x.OPType == 'inTOP'), key=lambda x: (x.par.connectorder.eval(), x.name)).index(o)
			c = c[k].connections if k < len(c) else []
			o = (c[0].outOP or c[0].owner) if c else None
		elif o.isCOMP:
			o = next((x for x in o.children if x.OPType == 'outTOP'), None)
		elif o.OPType == 'selectTOP':
			o = o.par.top.eval()
		elif o.OPType == 'switchTOP' and o.inputs:
			o = o.inputs[max(0, min(len(o.inputs) - 1, int(o.par.index.eval())))]
		else:
			o = o.inputs[0] if o.inputs else None
	_set(comp, 'gnm_feeding', (path, now))
	return path


def parse(info):
	"""(frame or None, the row's values after id) of a one-face Info DAT; None without a face. One split of
	the text: reading 2,193 cells one by one took longer than the solve needs them for."""
	if info is None or info.numRows < 2:
		return None
	row = info.text.split('\n', 2)[1].split('\t')
	frame = None
	if info[0, info.numCols - 1] == 'frame':
		frame = int(float(row.pop() or 0))
	try:
		v = np.array(row[1:], np.float64)
	except ValueError:
		return None
	return (frame, v) if np.all(np.isfinite(v)) else None  # a focal of 1 gives an infinite translation


def new_result(comp):
	"""(GMR's 675 values, GLR's points or None, frame) once per camera frame, else None."""
	g = comp.op('glr')
	hist = _get(comp, 'gnm_glr_hist')
	if hist is None:
		hist = {}
		_set(comp, 'gnm_glr_hist', hist)
	_, W, H = camera(comp)
	glr_info = comp.op('glr_info')
	key = str(glr_info[1, glr_info.numCols - 1]) if glr_info.numRows > 1 else None
	if key is not None and key != _get(comp, 'gnm_glr_key'):
		_set(comp, 'gnm_glr_key', key)
		p = parse(glr_info)
		if p is not None:
			hist[p[0]] = glr_decode(comp, p[1], W, H)
			for f in list(hist)[:-GLR_HISTORY]:
				del hist[f]
	gmr_info = comp.op('gmr_info')
	n = SLICES['i'][1]
	if gmr_info.numRows < 2 or gmr_info.numCols < 6 + n:
		_drop(comp, 'gnm_gmr_key')
		return None
	key = str(gmr_info[1, gmr_info.numCols - 1])
	if key != _get(comp, 'gnm_gmr_key'):
		_set(comp, 'gnm_gmr_key', key)
		p = parse(gmr_info)
		_set(comp, 'gnm_waiting', None if p is None else (p[0], p[1][5:5 + n], td.absTime.frame))
	wait = _get(comp, 'gnm_waiting')
	if wait is None:
		return None
	f, vals, since = wait
	if g.par.Active.eval() and f not in hist and td.absTime.frame - since < 4:
		return None  # GLR's half of this frame is still on its way
	_set(comp, 'gnm_waiting', None)
	return vals, hist.get(f), f


def cook_coefficients(scriptOp, comp):
	import time
	if not ready(comp):
		values = dict(found=0.0, slot=frame_id(comp) % VIDEO_SLOTS)
		scriptOp.clear()
		scriptOp.numSamples = 1
		for name, v in values.items():
			scriptOp.appendChan(name)[0] = v
		return
	res = new_result(comp)
	t0 = time.perf_counter()  # from here on it's ours: reading the Info DATs above runs the models
	found = comp.op('gmr_info').numRows > 1
	new = res is not None
	stats = _get(comp, 'gnm_mask_stats', {})
	target = _get(comp, 'gnm_target')
	masked = overlay(comp) and bool(getattr(comp.par, 'Snapface', False))
	focal, W, H = camera(comp)
	glr = None
	if new:
		vals, glr, f = res
		capture_frame(comp, vals, glr, W, H)
		target = solve(comp, vals, glr, masked, focal, W, H, stats)
		_set(comp, 'gnm_target', target)
		_set(comp, 'gnm_shown_frame', f)
		_set(comp, 'gnm_rev', _get(comp, 'gnm_rev', 0) + 1)
		stats['results'] = _get(comp, 'gnm_rev')
	if target is None:  # no face yet: rest
		target = [np.zeros(NUM_E), np.tile(np.eye(3), (4, 1, 1)), np.zeros(3), np.zeros(6)]
	# no face: the last target holds (the smoothing glides there)
	filt = _get(comp, 'gnm_filter')
	if not isinstance(filt, gnm_mask.Filter):
		filt = gnm_mask.Filter()
		_set(comp, 'gnm_filter', filt)
	shown = _get(comp, 'gnm_shown')
	# Over the video the head moves with the video's frames, so it's smoothed once per result; on its own
	# it glides at the full frame rate.
	if new or shown is None or not overlay(comp):
		p = comp.par
		ref = focal * gnm_mask.REF_FOCAL_DIAG / math.hypot(W, H)
		shown = filt(td.absTime.seconds, *target, points(comp), float(getattr(p, 'Mincutoff', 1.5)),
			float(getattr(p, 'Beta', 0.15)), ref)
		_set(comp, 'gnm_shown', shown)
	e, R, t, tg = shown
	if new:
		correct(comp, e, R, t, glr, masked, focal, W, H, stats)
		stats['ms'] = (time.perf_counter() - t0) * 1000
	elif not found:
		snap(comp).fade_out()
	frame = frame_id(comp) if not found else _get(comp, 'gnm_shown_frame')
	_set(comp, 'gnm_mask_stats', stats)
	names = [f'r{i}' for i in range(NUM_R)] + [f't{i}' for i in range(NUM_T)] + TONGUE_CHANS + ['found', 'slot'] + [f'm_{k}' for k in STATS]
	vals = np.concatenate([R.ravel(), t, tg, [1.0 if found else 0.0, (frame if frame is not None else frame_id(comp)) % VIDEO_SLOTS],
		[float(stats.get(k, 0.0)) for k in STATS]])
	scriptOp.clear()
	scriptOp.numSamples = 1
	for name, v in zip(names, vals.tolist()):
		scriptOp.appendChan(name)[0] = v


def cook_coef_seq(scriptOp, comp):
	"""One channel for the deformer: 383 expression, 36 rotmats, 3 translation, 5 tongue shapes, jaw."""
	shown = _get(comp, 'gnm_shown')
	scriptOp.clear()
	v = np.zeros(NUM_E + NUM_R + NUM_T + 6) if shown is None else np.concatenate([np.ravel(a) for a in shown])
	scriptOp.numSamples = len(v)
	scriptOp.appendChan('coef').vals = v.tolist()


def solve(comp, vals, glr, masked, focal, W, H, stats):
	"""One tracker result -> [expression, rotmats, translation, tongue], before smoothing."""
	e = vals[slice(*SLICES['e'])]
	R = vals[slice(*SLICES['r'])].reshape(4, 3, 3)
	t = vals[slice(*SLICES['t'])]
	vb, jb = bind(comp)
	pts = points(comp)
	tg, tongue_stats = tongue(comp, vals, glr)
	gate = _get(comp, 'gnm_lips')
	if gate is None:
		gate = gnm_mask.LipGate(model(comp), tongue_prep(comp).full[5])
		_set(comp, 'gnm_lips', gate)
	tg[:5] *= gate.gate(vb, e)
	stats['lip_gap'] = gate.gap(vb, e) * 1000
	if glr is not None and overlay(comp):
		xy, sr, _ = glr
		if int(stats.get('results', 0)) % 10 == 0:  # GMR on its own, only for the readout
			X, _ = pts.pose(vb, jb, e, R, t)
			stats['gmr_align'] = pts.measure(gnm_mask.project(X, focal, W, H), xy, sr)['align']
		if masked:
			fit = tongue_stats if tongue_stats else fit_tongue(comp, vals, glr)[1]
			if np.all(np.isfinite(fit['R'])) and np.all(np.isfinite(fit['t'])) and fit['anchor_px'] < 0.15 * W:
				R, t = gnm_mask.align_pose(jb, R, t, fit['R'], fit['t'])
	return [np.array(e), np.array(R), np.array(t), tg]


def correct(comp, e, R, t, glr, masked, focal, W, H, stats):
	"""After smoothing: snap the head as drawn onto GLR's points, and measure it."""
	st = snap(comp)
	if glr is None or not overlay(comp):
		st.fade_out()
		return
	xy, sr, _ = glr
	vb, jb = bind(comp)
	pts = points(comp)
	X, A = pts.pose(vb, jb, e, R, t)
	if masked:
		st.update(pts, X, A, focal, W, H, xy, sr)
		X = pts.moved(X, A, st.out)
	else:
		st.reset()
	px = gnm_mask.project(X, focal, W, H)
	stats.update(pts.measure(px, xy, sr))
	jit = _get(comp, 'gnm_jitter')
	if jit is None:
		jit = (gnm_mask.Jitter(), gnm_mask.Jitter())
		_set(comp, 'gnm_jitter', jit)
	stats['jitter'], stats['jitter_glr'] = jit[0].push(px), jit[1].push(xy[pts.points])


def cook_snap(scriptOp, comp):
	"""GRID x GRID bind-space offsets for the deformer (gnm_mask.Snap)."""
	rev = (_get(comp, 'gnm_rev'), float(snap(comp).conf.sum()))
	if rev == _get(comp, 'gnm_snap_rev') and scriptOp.width > 1:
		return  # no new result: the texture stands
	_set(comp, 'gnm_snap_rev', rev)
	scriptOp.copyNumpyArray(model(comp).to_grid(snap(comp).out, 4))


CHECK_EVERY = 2.0  # s


# ---- the face box (roi DAT): GLR's own points frame the next crop, MediaPipe finds the face

def next_roi(comp, find, W, H):
	"""(cx, cy, side) in px top-down for the next crop, or None. find(): MediaPipe's box in the same form or
	None. While GLR tracks, the face wrapper doesn't cook at all (its MediaPipe and tracker would run every
	frame, read or not); every CHECK_EVERY seconds it wakes for a moment to confirm there's a face there."""
	now = td.absTime.seconds
	face = comp.op('face')
	box, t = _get(comp, 'gnm_box', (None, 0.0))
	if box is not None and now - t > 0.25:
		box = None
	_set(comp, 'gnm_tracking', box is not None)
	if box is None:
		_drop(comp, 'gnm_check')
		face.allowCooking = True
		return find()
	check = _get(comp, 'gnm_check')  # {'at': next check, 'since': awake since, 'off': disagreeing since}
	if check is None:
		check = {'at': now + CHECK_EVERY, 'since': None, 'off': None}
		_set(comp, 'gnm_check', check)
	if check['since'] is None and now >= check['at']:
		check['since'] = now
	if check['since'] is not None and now - check['since'] > 0.15:  # time for a fresh result
		found = find()
		if found is not None and math.hypot(box[0] - found[0], box[1] - found[1]) > 0.6 * box[2]:
			check['off'] = check['off'] or now  # for half a second trust the track, then MediaPipe
			if now - check['off'] > 0.5:
				_drop(comp, 'gnm_check')
				_drop(comp, 'gnm_box')
				return found
		else:
			check.update(at=now + CHECK_EVERY, since=None, off=None)
	face.allowCooking = check['since'] is not None or not overlay(comp)  # the other modes can show its keypoints
	return box


# ---- where the drawn head is (gnm_elements)

def drawn_joints(comp, R, t):
	"""[(R, t, origin)] per joint in the rendered head's space: the deformer's own chain."""
	p = comp.par
	_, jb = bind(comp)
	F = np.diag([1.0, -1.0, -1.0])
	over = overlay(comp)
	mix = [float(p.Headpose) if over else float(p.Neckpose), float(p.Headpose), float(p.Eyes), float(p.Eyes)]
	L = np.array([F @ R[0], R[1], R[2], R[3]])
	L = gnm_mask.orthonormal(np.eye(3) + (L - np.eye(3)) * np.array(mix)[:, None, None])
	Rw, tw = gnm_mask.world(model(comp).parents, jb, L, np.zeros(3))
	shift = F @ (jb[0] + t) - jb[0] if over else np.zeros(3)
	return [(Rw[j], tw[j] + shift, jb[j]) for j in range(4)]


def cook_makeup(scriptOp, comp):
	head = model(comp)
	scriptOp.copyNumpyArray(head.to_grid(gnm_props.makeup_masks(head), 4))


# ---- Tongue from GLR (gnm_tongue_fit): GMR has the head, GLR's 66 tongue points give the 5 tongue shapes

def tongue_prep(comp):
	prep = _get(comp, 'gnm_tongue_prep')
	if prep is None:
		prep = gnm_tongue_fit.Prepared(model(comp), glr_task()['landmark_indices'])
		_set(comp, 'gnm_tongue_prep', prep)
	return prep


def tongue(comp, vals, glr):
	"""tongue_* (5) and tongue_jaw for this frame: the tongue mesh's weights instead of GMR's expression.
	GMR's raw values pose the head, GLR's points (same ROI, same frame) pull the tongue shapes; without GLR
	the tongue only rides GMR's jaw. Zeros when Tongue is off (the deformer then keeps GMR's tongue).
	Also returns the fit's stats: its rigid move R, t of GMR's head onto GLR (empty without GLR)."""
	if not getattr(comp.par, 'Tongue', False):
		return np.zeros(6), {}
	tg, stats = fit_tongue(comp, vals, glr)
	if not np.all(np.isfinite(tg)):
		return np.zeros(6), stats
	_set(comp, 'gnm_tongue', tg[:5].copy())
	_set(comp, 'gnm_tongue_stats', stats)
	return tg, stats


def fit_tongue(comp, vals, glr):
	xy, sigma = (glr[0], glr[2]) if glr is not None else (None, None)
	focal, W, H = camera(comp)
	tau, jaw0, stats = gnm_tongue_fit.frame(tongue_prep(comp), model(comp), beta(comp), vals[slice(*SLICES['e'])],
		vals[slice(*SLICES['r'])], vals[slice(*SLICES['t'])], focal, W / 2, H / 2, xy, sigma, _get(comp, 'gnm_tongue'))
	return np.append(tau, jaw0), stats


# ---- identity capture

def start_capture(comp, frames):
	_set(comp, 'gnm_capture', {'left': int(frames), 'rows': [], 'glr': []})
	log(f'capturing identity over {frames} frames')


def capture_frame(comp, vals, glr, W, H):
	cap = _get(comp, 'gnm_capture')
	if not cap or cap['left'] <= 0:
		return
	a, b = SLICES['i']
	cap['rows'].append(vals[a:b])
	if glr is not None:  # points in image px top-down, sigma in image px (gnm_glr_fit)
		cap['glr'].append({'xy': glr[0], 'sigma': glr[2], 'width': W, 'height': H})
	cap['left'] -= 1
	if cap['left'] == 0:
		finish_capture(comp)


def finish_capture(comp):
	cap = _get(comp, 'gnm_capture')
	rows = np.array(cap['rows'], np.float32) if cap else np.zeros((0, NUM_I))
	_drop(comp, 'gnm_capture')
	if not len(rows):
		log('capture: no face seen')
		return
	b = np.median(rows, axis=0)
	method = str(getattr(comp.par, 'Identitysource', 'gmr'))
	glr = cap['glr'] if cap else []
	source = 'gmr'
	summary = f'GMR median of {len(rows)} frames (spread {float(rows.std(0).mean()):.3f})'
	if method != 'gmr':
		if len(glr) < gnm_glr_fit.MIN_FRAMES:
			log(f'capture: {len(glr)} GLR frames (need {gnm_glr_fit.MIN_FRAMES}; is GLR running?), using GMR')
		else:
			r = fit_glr_identity(comp, gnm_glr_fit.evenly(glr, gnm_glr_fit.FIT_FRAMES),
				b if method == 'gmr_glr' else None)
			b = r['identity']
			source = 'gmr+glr-fit' if method == 'gmr_glr' else 'glr-fit'
			summary = (f"{source}: {r['frames']} frames x {r['points']} points, reprojection "
				f"{r['rms_px']:.2f} px, peak |beta| {r['peak']:.2f}, {r['ms']:.0f} ms")
	_set(comp, 'gnm_identity_source', source)
	_set(comp, 'gnm_capture_summary', summary)
	t = comp.op('beta')
	t.clear()
	t.appendRow([f'{x:.6f}' for x in b])
	comp.op('bind').cook(force=True)
	log(f'identity locked: {summary}')


def fit_glr_identity(comp, frames, beta0=None):
	"""gnm_glr_fit on captured GLR frames, with the tracker's camera (Camera FOV)."""
	import time
	prep = _get(comp, 'gnm_glr_prep')
	if prep is None:
		prep = gnm_glr_fit.Prepared(model(comp), glr_task()['landmark_indices'])
		_set(comp, 'gnm_glr_prep', prep)
	fov = float(getattr(comp.par, 'Camerafov', 60))
	t0 = time.perf_counter()
	r = gnm_glr_fit.fit(prep, frames, beta0, {'fov_diagonal': fov})
	r['ms'] = (time.perf_counter() - t0) * 1000
	return r


def set_identity(comp, b):
	t = comp.op('beta')
	t.clear()
	if b is not None:
		t.appendRow([f'{float(x):.6f}' for x in b])
	comp.op('bind').cook(force=True)


# ---- person files (*.gnm.json): the identity contract shared with the browser puppet
# (r3f-examples src/face/gnm/personFile.js). formatVersion 1:
#   {"format": "gnm-person", "formatVersion": 1, "name", "created", "model": "gnm_head_v4_0",
#    "identity": {"basis": "gnm_head_v4_0", "coefficients": [253], "source": "gmr" | ...} | null,
#    "calibration": {...} | null}
# Never clamp identity on load: GMR returns values far outside GNM's nominal +-3 on low-variance
# components (about -40 on an eyeball component = 0.37 mm), and they're right. Unknown keys are kept.
PERSON_FORMAT, PERSON_VERSION, IDENTITY_BASIS = 'gnm-person', 1, 'gnm_head_v4_0'


def save_person(comp, path, name=None, source=None):
	import datetime, json, os
	b = beta(comp)
	now = datetime.datetime.now()
	person = {'format': PERSON_FORMAT, 'formatVersion': PERSON_VERSION,
		'name': name or now.strftime('visitor-%Y-%m-%d-%H%M'), 'created': now.astimezone().isoformat(),
		'model': IDENTITY_BASIS,
		'identity': {'basis': IDENTITY_BASIS, 'coefficients': [round(float(x), 5) for x in b], 'source': source or _get(comp, 'gnm_identity_source', 'gmr')}
		if np.any(b) else None, 'calibration': None}
	os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
	with open(path, 'w') as f:
		json.dump(person, f)
	log(f'saved person {path}')
	return person


def load_person(comp, path):
	import json
	with open(path) as f:
		p = json.load(f)
	if p.get('format') != PERSON_FORMAT or p.get('formatVersion', 0) > PERSON_VERSION:
		raise ValueError(f'{path}: not a {PERSON_FORMAT} v{PERSON_VERSION} file')
	ident = p.get('identity')
	if ident:
		c = ident.get('coefficients', [])
		if ident.get('basis') != IDENTITY_BASIS or len(c) != NUM_I:
			raise ValueError(f'{path}: identity must be {NUM_I} coefficients of {IDENTITY_BASIS}')
	set_identity(comp, ident['coefficients'] if ident else None)
	_set(comp, 'gnm_identity_source', ident.get('source', 'gmr') if ident else None)
	log(f"loaded person {p.get('name')} ({ident.get('source') if ident else 'template'})")
	return p


def reset_identity(comp):
	comp.op('beta').clear()
	comp.op('bind').cook(force=True)
	log('identity reset to the template')


# ---- GLR (GNM Landmark Regressor) debug overlay
# OnnxTOP's Landmark Crops Info DAT row: id, roi_x, roi_y, roi_w, roi_h, roi_angle (center / size as
# fractions of the image, top-down, radians), then o0_* = landmarks_pixel (729 x, y in ROI pixels of the
# 448 crop) and o1_* = landmarks_variances (729, ROI px^2). Point i is GNM vertex landmark_indices[i];
# 663 face + 66 tongue points by count, interleaved (go by the vertex's mesh group, not the index).
# The 637 edges are Google's `connectivity` (the lines GNM's own viewer draws). sigma = sqrt(variance):
# ~1.6 ROI px on a clear face; points above ~4 are hidden (tongue behind the lips, jaw under a collar), as in GNM's viewer and the r3f-examples browser demo.
GLR_SIZE = 448
GLR_POINTS = 729
GLR_META = 'models/onnx/gnm/glr_head_small_v4_0.metadata.json'
_GLR_TASK = {}


def glr_task(path=GLR_META):
	if path not in _GLR_TASK:
		with open(gnm_head.find(path)) as f:
			_GLR_TASK[path] = json.load(f)['signatures'][0]['tasks'][0]['landmarks']
	return _GLR_TASK[path]


def cook_glr_edges(scriptOp, comp):
	"""637 x 1 texture: the edge's two point indices in r, g."""
	e = glr_task()['connectivity']
	a = np.zeros((1, len(e), 4), np.float32)
	a[0, :, 0] = [c['first'] for c in e]
	a[0, :, 1] = [c['second'] for c in e]
	a[0, :, 3] = 1
	scriptOp.copyNumpyArray(a)


def glr_decode(comp, v, W, H):
	"""One GLR result: (xy image px top-down, sigma ROI px, sigma image px), or None when it lost the face.
	Also frames the next crop (next_roi)."""
	if len(v) < 5 + 3 * GLR_POINTS:
		return None
	cx, cy, w, h, ang = v[:5]
	p = v[5:5 + 2 * GLR_POINTS].reshape(-1, 2) / GLR_SIZE - 0.5
	dx, dy = p[:, 0] * w * W, p[:, 1] * h * H
	c, s = math.cos(ang), math.sin(ang)
	xy = np.stack([cx * W + dx * c - dy * s, cy * H + dx * s + dy * c], 1).astype(np.float32)
	sigma = np.sqrt(np.maximum(v[5 + 2 * GLR_POINTS:5 + 3 * GLR_POINTS], 0)).astype(np.float32)
	if not gnm_mask.track_quality(sigma):
		return None
	box = gnm_mask.next_box(xy, W, H)
	if box is not None:
		_set(comp, 'gnm_box', (box, td.absTime.seconds))
	res = xy, sigma, sigma * float(w) * W / GLR_SIZE
	_set(comp, 'gnm_glr_last', res)
	return res


def cook_glr_points(scriptOp, comp, info, src):
	"""730 x 1 texture: per point (x, y) in `src`'s pixels bottom-up, sigma (ROI px), 1; texel 729 the points'
	bounding box (x0, y0, x1, y1) padded, so the drawing shader skips everything outside it."""
	a = np.zeros((1, GLR_POINTS + 1, 4), np.float32)
	a[0, GLR_POINTS] = (1, 1, 0, 0)  # empty box: nothing drawn
	res = _get(comp, 'gnm_glr_last') if info.numRows > 1 else None
	if res is not None:
		xy, sigma, _ = res
		xy = xy * (src.height / max(1, camera(comp)[2]))  # drawn at the output's size
		a[0, :GLR_POINTS, 0] = xy[:, 0]
		a[0, :GLR_POINTS, 1] = src.height - xy[:, 1]
		a[0, :GLR_POINTS, 2] = sigma
		a[0, :GLR_POINTS, 3] = 1
		pad = 8
		lo, hi = a[0, :GLR_POINTS, :2].min(0) - pad, a[0, :GLR_POINTS, :2].max(0) + pad
		a[0, GLR_POINTS] = (lo[0], lo[1], hi[0], hi[1])
	scriptOp.copyNumpyArray(a)
