# GNM Head runtime in TouchDesigner: called from the GNM COMP's Script TOPs / CHOP (see
# scripts/lab/build_gnm.py). Loads gnm_head.npz once per COMP (kept in memory, never in comp.storage), uploads
# the static textures, parses GMR's Info DAT row into channels and captures the identity, and draws GLR's
# landmarks as a debug overlay.
# Per frame this only parses one row (675 numbers); everything else cooks on load or on capture.
import json
import math

import numpy as np
import td

import gnm_glr_fit
import gnm_head
import gnm_tongue_fit

NUM_E, NUM_R, NUM_T, NUM_I = 383, 36, 3, 253
# GMR's outputs in the Info DAT row, in ONNX output order: expression, rotmats, translation, identity
SLICES = {'e': (0, NUM_E), 'r': (NUM_E, NUM_E + NUM_R), 't': (NUM_E + NUM_R, NUM_E + NUM_R + NUM_T),
	'i': (NUM_E + NUM_R + NUM_T, NUM_E + NUM_R + NUM_T + NUM_I)}
TONGUE_CHANS = gnm_tongue_fit.TONGUE_SHAPES + ['tongue_jaw']  # after e / r / t in coef_seq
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


def model(comp):
	head = _get(comp, 'gnm_model')
	if head is None:
		for k in _OLD_KEYS:  # left in storage by earlier versions
			comp.unstore(k)
		path = comp.par.Modeldata.eval() if hasattr(comp.par, 'Modeldata') else 'models/onnx/gnm/gnm_head.npz'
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


# ---- Script CHOP: GMR Info DAT row -> channels (e0.., r0..r35, t0..t2, i0..)

def cook_coefficients(scriptOp, comp, info):
	scriptOp.clear()
	scriptOp.numSamples = 1
	names = [f'{k}{i}' for k, (a, b) in SLICES.items() for i in range(b - a)]
	vals = None
	if info is not None and info.numRows > 1 and info.numCols >= 6 + SLICES['i'][1]:
		try:
			vals = [float(c.val) for c in info.row(1)[6:6 + SLICES['i'][1]]]
		except ValueError:
			vals = None
		if vals is not None and not np.all(np.isfinite(vals)):
			vals = None  # e.g. a camera_to_image of the identity (focal 1) gives inf translation
	found = vals is not None
	if not found:
		# no face: hold the last values (the smoothing glides there) or rest
		vals = _get(comp, 'gnm_last')
		if vals is None:
			vals = [0.0] * SLICES['i'][1]
			vals[SLICES['r'][0]:SLICES['r'][1]] = IDENTITY_ROT.tolist()
	else:
		_set(comp, 'gnm_last', vals)
		capture_frame(comp, vals)
	# no face: hold the tongue too (as the head is held), not snap it back to rest
	tg = tongue(comp, vals) if found else _get(comp, 'gnm_tongue_out', np.zeros(6))
	_set(comp, 'gnm_tongue_out', tg)
	vals = smooth(comp, np.concatenate([np.asarray(vals, np.float32), np.asarray(tg, np.float32)]))
	for n, v in zip(names + TONGUE_CHANS, vals):
		scriptOp.appendChan(n)[0] = float(v)
	scriptOp.appendChan('found')[0] = 1.0 if found else 0.0


# ---- Tongue from GLR (gnm_tongue_fit): GMR has the head, GLR's 66 tongue points give the 5 tongue shapes

def tongue_prep(comp):
	prep = _get(comp, 'gnm_tongue_prep')
	if prep is None:
		prep = gnm_tongue_fit.Prepared(model(comp), glr_task()['landmark_indices'])
		_set(comp, 'gnm_tongue_prep', prep)
	return prep


def tongue(comp, vals):
	"""tongue_* (5) and tongue_jaw for this frame: the tongue mesh's weights instead of GMR's expression.
	GMR's raw values pose the head, GLR's points (same ROI, same frame) pull the tongue shapes; without GLR
	the tongue only rides GMR's jaw. Zeros when Tongue is off (the deformer then keeps GMR's tongue)."""
	if not getattr(comp.par, 'Tongue', False):
		return np.zeros(6)
	v = np.asarray(vals, np.float64)
	xy = sigma = None
	info, src = comp.op('glr_info'), comp.op('src')
	W, H = (src.width, src.height) if src is not None else (1, 1)
	res = glr_points(info, W, H) if info is not None and src is not None else None
	if res is not None:
		xy, sigma = res
		sigma = sigma * float(info[1, 'roi_w']) * W / GLR_SIZE
	focal = gnm_glr_fit.focal_from_fov(W, H, float(getattr(comp.par, 'Camerafov', 60)))
	tau, jaw0, stats = gnm_tongue_fit.frame(tongue_prep(comp), model(comp), beta(comp), v[slice(*SLICES['e'])],
		v[slice(*SLICES['r'])], v[slice(*SLICES['t'])], focal, W / 2, H / 2, xy, sigma, _get(comp, 'gnm_tongue'))
	if not (np.all(np.isfinite(tau)) and math.isfinite(jaw0)):
		return np.zeros(6)
	_set(comp, 'gnm_tongue', tau)
	_set(comp, 'gnm_tongue_stats', stats)
	return np.append(tau, jaw0)


# ---- One Euro filter over every channel (Casiez et al. 2012): low cutoff when still (no jitter),
# rising with speed (little lag). Min Cutoff in Hz, Beta = speed coefficient.

def _alpha(cutoff, dt):
	tau = 1.0 / (2 * np.pi * cutoff)
	return 1.0 / (1.0 + tau / dt)


def smooth(comp, x):
	p = comp.par
	mincut = float(p.Mincutoff) if hasattr(p, 'Mincutoff') else 1.5
	beta = float(p.Beta) if hasattr(p, 'Beta') else 0.3
	if mincut <= 0:
		return x
	st = _get(comp, 'gnm_filter')
	now = td.absTime.seconds
	if st is None or st['x'].shape != x.shape or now - st['t'] > 1.0 or not np.all(np.isfinite(st['x'])):
		_set(comp, 'gnm_filter', {'x': x.copy(), 'dx': np.zeros_like(x), 't': now})
		return x
	dt = max(now - st['t'], 1e-3)
	if now == st['t']:
		return st['x']
	dx = (x - st['x']) / dt
	dx = st['dx'] + _alpha(1.0, dt) * (dx - st['dx'])
	a = _alpha(mincut + beta * np.abs(dx), dt)
	y = st['x'] + a * (x - st['x'])
	_set(comp, 'gnm_filter', {'x': y, 'dx': dx, 't': now})
	return y


# ---- identity capture

def start_capture(comp, frames):
	_set(comp, 'gnm_capture', {'left': int(frames), 'rows': [], 'glr': []})
	log(f'capturing identity over {frames} frames')


def capture_frame(comp, vals):
	cap = _get(comp, 'gnm_capture')
	if not cap or cap['left'] <= 0:
		return
	a, b = SLICES['i']
	cap['rows'].append(vals[a:b])
	src = comp.op('src')
	g = glr_frame(comp.op('glr_info'), src.width, src.height) if src is not None else None
	if g is not None:
		cap['glr'].append(g)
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
		with open(path) as f:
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


def glr_points(info, W, H):
	"""(729, 2) image pixels top-down and (729,) sigma in ROI px, or None."""
	n = 6 + 3 * GLR_POINTS
	if info is None or info.numRows < 2 or info.numCols < n:
		return None
	try:
		v = np.array([float(c.val) for c in info.row(1)[1:n]], np.float32)
	except ValueError:
		return None
	if not np.all(np.isfinite(v)):
		return None
	cx, cy, w, h, ang = v[:5]
	p = v[5:5 + 2 * GLR_POINTS].reshape(-1, 2) / GLR_SIZE - 0.5
	dx, dy = p[:, 0] * w * W, p[:, 1] * h * H
	c, s = math.cos(ang), math.sin(ang)
	xy = np.stack([cx * W + dx * c - dy * s, cy * H + dx * s + dy * c], 1)
	return xy, np.sqrt(np.maximum(v[5 + 2 * GLR_POINTS:], 0))


def glr_frame(info, W, H):
	"""One capture frame for gnm_glr_fit: points in image px top-down, sigma in image px."""
	res = glr_points(info, W, H)
	if res is None:
		return None
	xy, sigma = res
	side = float(info[1, 'roi_w']) * W  # the crop is square in pixels
	return {'xy': xy, 'sigma': sigma * side / GLR_SIZE, 'width': W, 'height': H}


def cook_glr_points(scriptOp, comp, info, src):
	"""730 x 1 texture: per point (x, y) in pixels bottom-up, sigma (ROI px), 1; texel 729 the points'
	bounding box (x0, y0, x1, y1) padded, so the drawing shader skips everything outside it."""
	a = np.zeros((1, GLR_POINTS + 1, 4), np.float32)
	a[0, GLR_POINTS] = (1, 1, 0, 0)  # empty box: nothing drawn
	res = glr_points(info, src.width, src.height) if src is not None else None
	if res is not None:
		xy, sigma = res
		a[0, :GLR_POINTS, 0] = xy[:, 0]
		a[0, :GLR_POINTS, 1] = src.height - xy[:, 1]
		a[0, :GLR_POINTS, 2] = sigma
		a[0, :GLR_POINTS, 3] = 1
		pad = 8
		lo, hi = a[0, :GLR_POINTS, :2].min(0) - pad, a[0, :GLR_POINTS, :2].max(0) + pad
		a[0, GLR_POINTS] = (lo[0], lo[1], hi[0], hi[1])
	scriptOp.copyNumpyArray(a)
