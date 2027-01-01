# Builds the GNM Head lab in /project1/GNM (POST to the bridge's /run). Re-runnable: the tracking
# chain is created only if missing (deleting a running OnnxTOP can crash TD); everything in BUILT is
# rebuilt. The COMP's GNM page (custom pars, created once) drives it. The coordinates below only seed new nodes:
# python/gnm_layout.py owns the layout (don't /tidy this network, it can't see the references).
#
#   still / cam -> src -> face (MediaPipeFace.tox) -> roi (Script DAT: GNM's roi_from_box)
#   src + roi -> gmr (OnnxTOP, Landmark Crops, GMR; the camera model gets Camera FOV) -> gmr_info
#   gmr_info (Info DAT, 675 values) -> coeffs (Script CHOP: solve + One Euro) -> coef_seq (one channel)
#   glr_info (GLR on the same ROI) -> coeffs' tongue_* + tongue_jaw (gnm_tongue_fit: replaces GMR's tongue)
#   bind / basis / skin / nbrs (Script TOPs, cooked once from gnm_head.npz)
#   deform (GLSL TOP: expression blend + 4-joint LBS, one texel per vertex) -> normals (GLSL TOP)
#   head (Geometry COMP: the template mesh, GLSL MAT fetching its vertex from deform / normals) -> render
#   Overlay as a face filter: snap (gnm_mask: GLR's residuals spread over the mesh) -> deform; Look = Face Filter
#   makes the head the video itself, so it hides what's behind it. The elements on top (makeup, horns, ...) are
#   scripts/lab/build_face_elements.py: run it after this. Both models run in the background; `video` keeps the
#   last camera frames and shows the one the head was solved for (gnm_runtime.new_result).
import importlib

import gnm_layout
import gnm_runtime  # noqa: F401  (fails early if python/ isn't on sys.path)

G = op(globals().get('TARGET') or '/project1/GNM')  # build_face_filter_demo.py builds the demo with the same code
BUILT = ['coeffs', 'coef_sel', 'coef_seq', 'beta', 'bind', 'basis', 'skin', 'nbrs', 'deform', 'normals',
	'deform_glsl', 'normals_glsl', 'head', 'mat', 'mat_vert', 'mat_pixel', 'mat_vertex', 'mat_pixel1', 'mat_info',
	'cam', 'render', 'cam_overlay', 'render_overlay', 'overlay', 'cam_mp', 'glr_pts', 'glr_edges', 'glr_draw', 'glr_draw_glsl', 'cam_glr', 'cam_both', 'cam_debug', 'pip_cam', 'pip', 'split_cam', 'split_bg', 'split_l', 'split', 'out',
	'snap', 'region', 'video', 'video_full', 'video_full_glsl', 'camera_image', 'debug_image', 'debug_face', 'full', 'env', 'soft', 'triggers', 'view_size', 'mirror', 'prop_tex', 'props', 'beams', 'prop_mat', 'beam_mat', 'prop_vert', 'prop_pixel', 'beam_pixel',
	'gnm_pars']
CAM_MODEL = 'models/onnx/gnm/gmr_head_cam_v4_0.onnx'     # needs OnnxTOP with Camera FOV (Dec 20, 2026)
PLAIN_MODEL = 'models/onnx/gnm/gmr_head_v4_0.onnx'
GLR_MODEL = 'models/onnx/gnm/glr_head_small_v4_0.onnx'
DEBUG_VIEWS = ['glr', 'both', 'mediapipe', 'off']
DEBUG_LABELS = ['GLR Mesh', 'GLR + MediaPipe', 'MediaPipe', 'Off']

# GLR's points (mint) and Google's contour edges (orange), drawn per pixel: input 0 sets the size, input 1
# the points (gnm_runtime.cook_glr_points), input 2 the edges. Pixels outside the points' box return early.
GLR_DRAW = '''uniform vec3 uStyle;  // point diameter px, line width px, max sigma (ROI px)
out vec4 fragColor;
vec4 P(int i) { return texelFetch(sTD2DInputs[1], ivec2(i, 0), 0); }
void main() {
	vec2 px = gl_FragCoord.xy;
	vec4 bb = P(729);
	if (px.x < bb.x || px.y < bb.y || px.x > bb.z || px.y > bb.w) { fragColor = TDOutputSwizzle(vec4(0.0)); return; }
	float dl = 1e9, dp = 1e9;
	int ne = textureSize(sTD2DInputs[2], 0).x;
	for (int e = 0; e < ne; e++) {
		vec4 ed = texelFetch(sTD2DInputs[2], ivec2(e, 0), 0);
		vec4 a = P(int(ed.x)), b = P(int(ed.y));
		if (a.z > uStyle.z || b.z > uStyle.z) continue;
		vec2 pa = px - a.xy, ba = b.xy - a.xy;
		float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
		dl = min(dl, length(pa - ba * h));
	}
	for (int i = 0; i < 729; i++) {
		vec4 p = P(i);
		if (p.z <= uStyle.z) dp = min(dp, length(px - p.xy));
	}
	float aL = 0.85 * (1.0 - smoothstep(uStyle.y * 0.5 - 0.5, uStyle.y * 0.5 + 0.5, dl));
	float aP = 1.0 - smoothstep(uStyle.x * 0.5 - 0.5, uStyle.x * 0.5 + 0.5, dp);
	vec4 c = vec4(vec3(1.0, 0.706, 0.235) * aL, aL);
	c = vec4(vec3(0.47, 1.0, 0.784) * aP, aP) + c * (1.0 - aP);  // premultiplied
	fragColor = TDOutputSwizzle(c);
}
'''

# The camera at the drawing's size: Catmull-Rom (9 bilinear reads) when it grows, so a small camera isn't blocky.
UPSCALE = '''out vec4 fragColor;
void main() {
	vec2 size = uTD2DInfos[0].res.zw, uv = vUV.st;
	if (size.y >= uTDOutputInfo.res.w) { fragColor = TDOutputSwizzle(texture(sTD2DInputs[0], uv)); return; }
	vec2 p = uv * size, c = floor(p - 0.5) + 0.5, f = p - c;
	vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
	vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f), w12 = w1 + w2;
	vec2 x[3] = vec2[3]((c - 1.0) / size, (c + w2 / w12) / size, (c + 2.0) / size), w[3] = vec2[3](w0, w12, w3);
	vec4 s = vec4(0.0);
	for (int j = 0; j < 3; j++) for (int i = 0; i < 3; i++) s += textureLod(sTD2DInputs[0], vec2(x[i].x, x[j].y), 0.0) * w[i].x * w[j].y;
	fragColor = TDOutputSwizzle(vec4(clamp(s.rgb, 0.0, 1.0), 1.0));
}
'''

# At project open these DATs cook before /project1/startup puts python/ on sys.path.
IMPORT = '''import os, sys
_py = os.path.join(project.folder, 'python')
if _py not in sys.path and os.path.exists(os.path.join(_py, 'gnm_runtime.py')):  # a tox carries its own copy
	sys.path.insert(0, _py)
import gnm_runtime
'''

ROI = IMPORT + '''
# The crop GMR and GLR share, GNM's roi_from_box: square to the longer side in pixels, expanded 0.2 around
# the center. Landmark Crops wants center/size as fractions, top-down. MediaPipe only finds the face; while
# GLR tracks it, GLR's own points frame the next crop (gnm_runtime.next_roi) and MediaPipe doesn't cook.
# With neither, the last box is held for HOLD seconds. `frame` names the camera frame (gnm_runtime.frame_id).
EXPAND = 0.2
HOLD = 0.5
_last = {}

def find():
	t, img = op('face_tracks'), op('src')
	if t.numRows < 2:
		return None
	W, H = img.width, img.height  # first track only: GMR is a single-face model
	return float(t[1, 'cx']) * W, (1 - float(t[1, 'cy'])) * H, max(float(t[1, 'w']) * W, float(t[1, 'h']) * H) * (1 + EXPAND)

def onCook(scriptOp):
	now = absTime.seconds  # cooks every frame
	absTime.frame
	img = op('src')
	W, H = img.width, img.height
	frame = gnm_runtime.frame_id(parent())
	if frame == _last.get('frame') and scriptOp.numRows:
		return  # still the same image
	_last['frame'] = frame
	scriptOp.clear()
	scriptOp.appendRow(['id', 'roi_x', 'roi_y', 'roi_w', 'roi_h', 'roi_angle', 'frame'])
	if not W:
		return
	box = gnm_runtime.next_roi(parent(), find, W, H)
	if box is not None:
		_last.update(t=now, box=box)
	elif 'box' in _last and now - _last['t'] < HOLD:
		box = _last['box']
	else:
		return
	scriptOp.appendRow([1, box[0] / W, box[1] / H, box[2] / W, box[2] / H, 0, frame])
'''

PAREXEC = IMPORT + '''

def onPulse(par):
	comp = parent()
	if par.name == 'Capture':
		gnm_runtime.start_capture(comp, comp.par.Captureframes.eval())
	elif par.name == 'Resetidentity':
		gnm_runtime.reset_identity(comp)
	elif par.name == 'Saveperson':
		gnm_runtime.save_person(comp, comp.par.Personfile.eval())
	elif par.name == 'Loadperson':
		gnm_runtime.load_person(comp, comp.par.Personfile.eval())
'''

DEFORM = '''// GNM Head deformer: one texel per vertex, v = y * 134 + x. Same math as gnm_head.GNMHead.forward.
uniform samplerBuffer uCoef;   // 383 expression, 36 rotmats (4 joints, row-major 3x3), 3 translation, 5 tongue, jaw
uniform vec3 uJ0;
uniform vec3 uJ1;
uniform vec3 uJ2;
uniform vec3 uJ3;
uniform vec4 uMix;             // x expression gain, y head pose, z eyes, w translation (0 = rest, 1 = tracked)
uniform vec4 uPose;            // x neck pose (portrait damps it so the shoulders don't swing), y Tongue (GLR) on, z Snap to Face on
#define GRID 134
#define TILES_X 122
#define NUM_E 383
#define TONGUE (NUM_E + 39)  // 5 OpenXR tongue weights + jaw_drop (gnm_tongue_fit), basis tiles NUM_E..NUM_E + 5
out vec4 fragColor;

mat3 rotmat(int j) {
	int b = NUM_E + j * 9;
	vec3 r0 = vec3(texelFetch(uCoef, b).r, texelFetch(uCoef, b + 1).r, texelFetch(uCoef, b + 2).r);
	vec3 r1 = vec3(texelFetch(uCoef, b + 3).r, texelFetch(uCoef, b + 4).r, texelFetch(uCoef, b + 5).r);
	vec3 r2 = vec3(texelFetch(uCoef, b + 6).r, texelFetch(uCoef, b + 7).r, texelFetch(uCoef, b + 8).r);
	return transpose(mat3(r0, r1, r2));
}

// Blend toward the rest pose and re-orthonormalize (the smoothing filters each element).
mat3 blendRot(mat3 R, float w) {
	mat3 M = mat3(1.0) + (R - mat3(1.0)) * clamp(w, 0.0, 1.0);
	vec3 x = normalize(M[0]);
	vec3 y = normalize(M[1] - dot(M[1], x) * x);
	return mat3(x, y, cross(x, y));
}

void main() {
	ivec2 p = ivec2(gl_FragCoord.xy);
	vec4 bind = texelFetch(sTD2DInputs[0], p, 0);
	vec3 pos = bind.xyz;
	// The tongue mesh (bind.w = 1) takes the GLR tongue fit instead of GMR's expression (gnm_tongue_fit).
	float tongue = bind.w * uPose.y;
	for (int k = 0; k < NUM_E; k++) {
		float c = texelFetch(uCoef, k).r * uMix.x * (1.0 - tongue);
		if (c != 0.0)
			pos += c * texelFetch(sTD2DInputs[1], ivec2((k % TILES_X) * GRID, (k / TILES_X) * GRID) + p, 0).xyz;
	}
	for (int j = 0; j < 6; j++) {
		float c = texelFetch(uCoef, TONGUE + j).r * uMix.x * tongue;
		int k = NUM_E + j;
		if (c != 0.0)
			pos += c * texelFetch(sTD2DInputs[1], ivec2((k % TILES_X) * GRID, (k / TILES_X) * GRID) + p, 0).xyz;
	}
	pos += texelFetch(sTD2DInputs[3], p, 0).xyz * uPose.z;  // snap to face (gnm_mask.Snap)
	// GMR poses the head in OpenCV camera space (y down, z forward); F takes it to TD's (y up, z back).
	mat3 F = mat3(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
	mat3 R0 = blendRot(F * rotmat(0), uPose.x);
	mat3 R1 = blendRot(rotmat(1), uMix.y);
	mat3 R2 = blendRot(rotmat(2), uMix.z);
	mat3 R3 = blendRot(rotmat(3), uMix.z);
	vec3 tr = vec3(texelFetch(uCoef, NUM_E + 36).r, texelFetch(uCoef, NUM_E + 37).r, texelFetch(uCoef, NUM_E + 38).r);
	// joint world transforms: neck (root) -> head -> left eye, right eye
	// uMix.w = 0: head at the origin (portrait). 1: where GMR put it, camera at the origin (overlay).
	mat3 W0 = R0;      vec3 t0 = mix(uJ0, F * (uJ0 + tr), uMix.w);
	mat3 W1 = W0 * R1; vec3 t1 = W0 * (uJ1 - uJ0) + t0;
	mat3 W2 = W1 * R2; vec3 t2 = W1 * (uJ2 - uJ1) + t1;
	mat3 W3 = W1 * R3; vec3 t3 = W1 * (uJ3 - uJ1) + t1;
	vec4 w = texelFetch(sTD2DInputs[2], p, 0);
	vec3 o = w.x * (W0 * (pos - uJ0) + t0) + w.y * (W1 * (pos - uJ1) + t1)
		+ w.z * (W2 * (pos - uJ2) + t2) + w.w * (W3 * (pos - uJ3) + t3);
	fragColor = TDOutputSwizzle(vec4(o, 1.0));
}
'''

NORMALS = '''// Area-weighted vertex normals: input 1 holds each vertex's incident triangles (the other two
// corners, -1 = none), 8 tiles of 2 triangles per texel.
#define GRID 134
#define TILES 8
out vec4 fragColor;

vec3 P(int i) { return texelFetch(sTD2DInputs[0], ivec2(i % GRID, i / GRID), 0).xyz; }

void main() {
	ivec2 p = ivec2(gl_FragCoord.xy);
	vec3 a = texelFetch(sTD2DInputs[0], p, 0).xyz;
	vec3 n = vec3(0.0);
	for (int t = 0; t < TILES; t++) {
		vec4 q = texelFetch(sTD2DInputs[1], ivec2(t * GRID, 0) + p, 0);
		if (q.x >= 0.0) n += cross(P(int(q.x + 0.5)) - a, P(int(q.y + 0.5)) - a);
		if (q.z >= 0.0) n += cross(P(int(q.z + 0.5)) - a, P(int(q.w + 0.5)) - a);
	}
	fragColor = TDOutputSwizzle(vec4(length(n) > 0.0 ? normalize(n) : vec3(0.0, 0.0, 1.0), 1.0));
}
'''

MAT_VERT = '''// The template mesh's uv[0] is its vertex's texel in the deformer textures.
uniform sampler2D sPos;
uniform sampler2D sNrm;
out Vertex {
	vec3 worldPos;
	vec3 worldNrm;
	flat int cameraIndex;
} oVert;

void main() {
	ivec2 p = ivec2(uv[0].st * 134.0);
	vec4 wp = TDDeform(texelFetch(sPos, p, 0).xyz);
	gl_Position = TDWorldToProj(wp);
	oVert.worldPos = wp.xyz;
	oVert.worldNrm = normalize(TDDeformNorm(texelFetch(sNrm, p, 0).xyz));
	oVert.cameraIndex = TDCameraIndex();
}
'''

CHROME = '''
// A studio of softboxes, tinted by the blurred camera image so the metal sits in the room.
vec3 chrome(vec3 N, vec3 V, vec3 tint) {
	vec3 R = reflect(-V, N);
	vec3 room = texture(sEnv, clamp(R.xy * 0.35 + 0.5, 0.02, 0.98)).rgb;
	float sky = smoothstep(-0.25, 0.9, R.y);
	float box = smoothstep(0.55, 0.62, R.y) * smoothstep(0.75, 0.6, abs(R.x)) + 0.8 * smoothstep(0.72, 0.8, abs(R.x)) * smoothstep(-0.5, 0.0, R.y);
	float f = pow(1.0 - max(dot(N, V), 0.0), 5.0);
	return tint * (room * 0.75 + mix(vec3(0.05), vec3(0.35, 0.38, 0.42), sky) + box * 0.75) + f * 0.4;
}
'''

MAT_PIXEL = '''uniform vec3 uColor;
uniform vec4 uLook;      // x: 0 clay, 1 chrome, 2 face filter; yz: the source's resolution
uniform sampler2D sVideo;
uniform sampler2D sEnv;
in Vertex {
	vec3 worldPos;
	vec3 worldNrm;
	flat int cameraIndex;
} iVert;
layout(location = 0) out vec4 fragColor[TD_NUM_COLOR_BUFFERS];
''' + CHROME + '''
void main() {
	TDCheckDiscard();
	vec3 N = normalize(iVert.worldNrm);
	vec3 V = normalize(uTDMats[iVert.cameraIndex].camInverse[3].xyz - iVert.worldPos);
	if (dot(N, V) < 0.0) N = -N;
	vec3 c;
	if (uLook.x > 1.5) {
		// the visitor's own face: the video behind this pixel, hiding what's behind the head
		c = texture(sVideo, gl_FragCoord.xy / uLook.yz).rgb;
	} else if (uLook.x > 0.5) {
		c = chrome(N, V, vec3(0.93, 0.95, 1.0));
	} else {
		vec3 L = normalize(vec3(0.4, 0.6, 1.0));
		float d = max(dot(N, L), 0.0);
		float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0);
		c = uColor * (0.2 + 0.8 * d) + vec3(0.35) * rim;
	}
	fragColor[0] = TDOutputSwizzle(vec4(c, 1.0));
	for (int i = 1; i < TD_NUM_COLOR_BUFFERS; i++) fragColor[i] = vec4(0.0);
}
'''

def script_cb(o, body):
	ready = '' if o.OPType == 'scriptCHOP' else 'if not gnm_runtime.ready(parent()):\n\t\treturn\n\t'  # the CHOPs answer without a model
	o.par.callbacks.eval().text = f'{IMPORT}\ndef onSetupParameters(scriptOp):\n\treturn\n\ndef onCook(scriptOp):\n\t{ready}{body}\n'


def text(name, body, x, y):
	t = G.create(textDAT, name)
	t.text = body
	t.nodeX, t.nodeY = x, y
	return t


def select(name, source):
	"""A Select TOP instead of a wire across the network."""
	s = G.create(selectTOP, name)
	s.par.top = G.relativePath(source).removeprefix('./')
	return s


MODES = ['pip', 'split', 'overlay']
MODE_LABELS = ['Picture in Picture (head, camera in the corner)', 'Split (debug camera | head)',
	'Overlay (head on the face)']


# GMR's median is the default: on Google's sample photos a GLR fit seeded from GMR scored worse than GMR
# alone (python/gnm_glr_fit.py header)
IDENTITY_SOURCES = ['gmr', 'gmr_glr', 'glr']
IDENTITY_LABELS = ['GMR', 'GMR + GLR Fit', 'GLR Fit']


def debug_par(pg):
	if not hasattr(G.par, 'Identitysource'):
		# how Capture Identity turns frames into a shape (gnm_runtime.finish_capture, gnm_glr_fit)
		pg.appendMenu('Identitysource', label='Identity Source')
		G.par.Identitysource.menuNames, G.par.Identitysource.menuLabels = IDENTITY_SOURCES, IDENTITY_LABELS
		G.par.Identitysource.default = G.par.Identitysource.val = 'gmr'
	if not hasattr(G.par, 'Tongue'):
		# the tongue from GLR's tongue points instead of GMR's (gnm_runtime.tongue); keeps GLR running
		pg.appendToggle('Tongue', label='Tongue (GLR)')
		G.par.Tongue.default = G.par.Tongue.val = True
	if hasattr(G.par, 'Debugview'):
		return
	pg.appendMenu('Debugview', label='Debug View')
	G.par.Debugview.menuNames, G.par.Debugview.menuLabels = DEBUG_VIEWS, DEBUG_LABELS
	G.par.Debugview.default = G.par.Debugview.val = 'glr'


PAGE_ORDER = ['Mode', 'Outputres', 'Outputfit', 'Pipsize', 'Debugview', 'Tongue', 'Capture', 'Identitysource', 'Captureframes',
	'Resetidentity', 'Personfile', 'Saveperson', 'Loadperson']


def output_pars(pg):
	if not hasattr(G.par, 'Outputfit'):
		p = pg.appendMenu('Outputfit', label='Output Fit (Overlay)')[0]
		p.menuNames, p.menuLabels = ['fit', 'fill'], ['Fit (the whole camera)', 'Fill (crop to the frame)']
		p.default = p.val = 'fit'
		p.help = 'How the camera fills Output Resolution when their shapes differ.'


def filter_pars():
	pages = {p.name: p for p in G.customPages}
	pg = pages.get('Face Filter') or G.appendCustomPage('Face Filter')
	def add(kind, name, label, value, lo=0, hi=1, size=None):
		if hasattr(G.par, name) or hasattr(G.par, name + 'r'):
			return
		p = getattr(pg, 'append' + kind)(name, label=label)
		vals = value if kind == 'RGB' else [value]
		for q, v in zip(p, vals):
			q.default = q.val = v
			if kind == 'Float':
				q.normMin, q.normMax = lo, hi
	if not hasattr(G.par, 'Look'):
		pg.appendMenu('Look', label='Look (Overlay)')
		G.par.Look.menuNames, G.par.Look.menuLabels = LOOKS, LOOK_LABELS
		G.par.Look.default = G.par.Look.val = 'filter'
	add('Toggle', 'Snapface', 'Snap to Face (GLR)', True)
	add('Toggle', 'Mirror', 'Mirror', True)
	if hasattr(G.par, 'Videodelay'):  # automatic now: gnm_runtime.new_result
		G.par.Videodelay.destroy()
	for n in OLD_PARS:  # moved to the elements (scripts/lab/build_face_elements.py)
		if hasattr(G.par, n) or hasattr(G.par, n + 'r'):
			getattr(G.par, n if hasattr(G.par, n) else n + 'r').destroy()
	if G.par.Beta.label != BETA_LABEL:  # was per channel unit, now per image px/s (gnm_mask.Filter)
		G.par.Beta.label = BETA_LABEL
		G.par.Beta.default = G.par.Beta.val = 0.15
		G.par.Beta.normMax = 1


OLD_PARS = ['Horns', 'Halo', 'Lasers', 'Ropetongue', 'Alwaysprops', 'Chromeprops', 'Browtrigger', 'Mouthtrigger', 'Ropelength',
	'Lipstick', 'Lipcolor', 'Blush', 'Blushcolor', 'Eyeshadow', 'Eyecolor']
LOOKS = ['clay', 'chrome', 'filter']
LOOK_LABELS = ['Clay', 'Chrome', 'Face Filter (elements on the real face)']
BETA_LABEL = 'Smoothing Speed-up (Hz per px/s)'


def sort_page(pg):
	names = list(dict.fromkeys(p.tupletName for p in pg.pars))
	pg.sort(*[n for n in PAGE_ORDER if n in names], *[n for n in names if n not in PAGE_ORDER])


def custom_pars():
	if hasattr(G.par, 'Mode'):
		G.par.Mode.menuNames, G.par.Mode.menuLabels = MODES, MODE_LABELS
		debug_par(G.customPages[0])
		output_pars(G.customPages[0])
		G.par.Identitysource.menuNames, G.par.Identitysource.menuLabels = IDENTITY_SOURCES, IDENTITY_LABELS
		G.par.Identitysource.default = 'gmr'
		sort_page(G.customPages[0])
		if not hasattr(G.par, 'Outputres'):  # added after the first build
			pg = G.customPages[0]
			p = pg.appendInt('Outputres', label='Output Resolution', size=2)
			p[0].default = p[0].val = 1920
			p[1].default = p[1].val = 1080
			p = pg.appendFloat('Pipsize', label='PiP Size')[0]
			p.default = p.val = 0.3
			pg.sort('Mode', 'Outputres', 'Pipsize')
		return
	pg = G.appendCustomPage('GNM')
	pg.appendMenu('Mode', label='Mode')
	G.par.Mode.menuNames, G.par.Mode.menuLabels = MODES, MODE_LABELS
	p = pg.appendInt('Outputres', label='Output Resolution', size=2)
	p[0].default = p[0].val = 1920
	p[1].default = p[1].val = 1080
	p = pg.appendFloat('Pipsize', label='PiP Size')[0]
	p.default = p.val = 0.3
	debug_par(pg)
	output_pars(pg)
	pg.appendPulse('Capture', label='Capture Identity')
	pg.appendInt('Captureframes', label='Capture Frames')
	G.par.Captureframes.default = G.par.Captureframes.val = 45
	pg.appendPulse('Resetidentity', label='Reset Identity')
	pg.appendFile('Personfile', label='Person File (.gnm.json)')
	G.par.Personfile.val = 'build/gnm/person.gnm.json'
	pg.appendPulse('Saveperson', label='Save Person')
	pg.appendPulse('Loadperson', label='Load Person')
	for name, label, default, lo, hi in [('Expression', 'Expression Gain', 1, 0, 2), ('Headpose', 'Head Pose', 1, 0, 1),
			('Neckpose', 'Neck Pose (Portrait)', 0.3, 0, 1), ('Eyes', 'Eye Gaze', 1, 0, 1),
			('Mincutoff', 'Smoothing Min Cutoff (Hz)', 1.5, 0, 10), ('Beta', 'Smoothing Beta', 0.3, 0, 5),
			('Camerafov', 'Camera FOV (diagonal)', 60, 10, 150)]:
		p = pg.appendFloat(name, label=label)[0]
		p.default = p.val = default
		p.normMin, p.normMax = lo, hi
	sort_page(pg)


def ensure_tracking():
	still = G.op('still') or G.create(moviefileinTOP, 'still')
	if still.OPType == 'moviefileinTOP' and not still.par.file.eval():
		still.par.file = 'docs/images/sources/face.jpg'
	cam = G.op('cam_in')
	if cam is None:
		cam = G.create(videodeviceinTOP, 'cam_in')
		cam.par.active = False  # switch src to 1 and turn this on for the webcam
	src = G.op('src') or G.create(switchTOP, 'src')
	src.inputConnectors[0].connect(still)
	src.inputConnectors[1].connect(cam)
	face = G.op('face')
	if face is None:
		face = G.loadTox('tox/MediaPipeFace.tox')
		face.name = 'face'
		face.inputConnectors[0].connect(src)
	# on its own a wrapper is off after a project open, and GMR would wait for a face forever
	face.par.Active.expr = "parent().op('gmr').par.Active"
	roi = G.op('roi') or G.create(scriptDAT, 'roi')
	roi.par.callbacks.eval().text = ROI
	roi.inputConnectors[0].disconnect()  # read on demand, or MediaPipe would run every frame
	tracks = G.op('face_tracks') or G.create(nullDAT, 'face_tracks')
	tracks.inputConnectors[0].connect(face.outputConnectors[2])
	for n, o in (('cam_info', cam), ('still_info', still)):
		if G.op(n) is None:
			G.create(infoCHOP, n).par.op = o
	gmr = G.op('gmr')
	if gmr is None:
		gmr = G.create('OnnxTOP', 'gmr')
		gmr.inputConnectors[0].connect(src)
		gmr.par.Mode = 'landmarkcrops'
		gmr.par.Inputnorm = 'byte'
		gmr.par.Fp16 = True
		gmr.par.Active = True
	gmr.par.Cropdat = roi.name  # names, not paths: the COMP has to work anywhere
	has_cam = hasattr(gmr.par, 'Camerafov')
	model = CAM_MODEL if has_cam else PLAIN_MODEL
	if gmr.par.Model.eval() != model:
		gmr.par.Model = model
	if has_cam:
		gmr.par.Camerafov.expr = 'parent().par.Camerafov'
	if G.op('gmr_info') is None:
		G.create(infoDAT, 'gmr_info').par.op = gmr
	if G.op('gmr_stats') is None:
		G.create(infoCHOP, 'gmr_stats').par.op = gmr
	# GLR on the same ROI (GNM's GLR expansion is also 0.2; its padding is constant black, Landmark Crops
	# repeats the edge: only matters when the face touches the frame's edge)
	glr = G.op('glr')
	if glr is None:
		glr = G.create('OnnxTOP', 'glr')
		glr.inputConnectors[0].connect(src)
		glr.par.Mode = 'landmarkcrops'
		glr.par.Inputnorm = 'byte'
		glr.par.Fp16 = True
		glr.par.Model = GLR_MODEL
	glr.par.Cropdat = roi.name
	gmr.par.Waitforresult = glr.par.Waitforresult = False  # in the background; gnm_runtime.new_result pairs them
	glr.par.Active.expr = ("parent().par.Debugview in ('glr', 'both') or parent().par.Identitysource != 'gmr'"
		" or parent().par.Tongue or parent().par.Mode == 'overlay'")
	if G.op('glr_info') is None:
		G.create(infoDAT, 'glr_info').par.op = glr
	return model


def build():
	custom_pars()
	filter_pars()
	model = ensure_tracking()
	for n in BUILT:
		o = G.op(n)
		if o is not None:
			o.destroy()
	for o in G.findChildren(name='*_callbacks', depth=1):
		if o.name.split('_callbacks')[0] in BUILT:
			o.destroy()

	# ---- coefficients (row band y = -300)
	beta = G.create(tableDAT, 'beta')
	beta.nodeX, beta.nodeY = 600, -450
	beta.clear()
	co = G.create(scriptCHOP, 'coeffs')
	co.nodeX, co.nodeY = 900, -300
	script_cb(co, "absTime.frame  # cook every frame: smoothing and capture\n\tgnm_runtime.cook_coefficients(scriptOp, parent())")
	seq = G.create(scriptCHOP, 'coef_seq')
	script_cb(seq, "op('coeffs')['found'].eval()  # after this frame's solve\n\tgnm_runtime.cook_coef_seq(scriptOp, parent())")
	seq.nodeX, seq.nodeY = 1200, -300

	tr = G.create(scriptCHOP, 'triggers')  # smile, brows, ...: what the elements react to
	tr.par.callbacks.eval().text = IMPORT + "import gnm_elements\n\ndef onSetupParameters(scriptOp):\n\treturn\n\ndef onCook(scriptOp):\n\top('coeffs')['found'].eval()\n\tgnm_elements.cook_triggers(scriptOp, parent())\n"
	tr.nodeX, tr.nodeY = 1350, -300
	G.par.parentshortcut = 'Face'

	# ---- static textures (y = -450), cooked once
	tops = {}
	for i, (name, fn, fmt) in enumerate([('bind', 'cook_bind', 'rgba32float'), ('basis', 'cook_basis', 'rgba16float'),
			('skin', 'cook_skin', 'rgba32float'), ('nbrs', 'cook_neighbors', 'rgba32float'), ('region', 'cook_makeup', 'rgba16float'),
			('snap', 'cook_snap', 'rgba32float'), ]):
		t = G.create(scriptTOP, name)
		t.par.format = fmt
		t.nodeX, t.nodeY = 750 + i * 150, -450
		every = "op('coeffs')['found'].eval()  # after this frame's solve\n\t" if name == 'snap' else ''
		script_cb(t, f'{every}gnm_runtime.{fn}(scriptOp, parent())')
		tops[name] = t

	# ---- deformer (y = -600)
	dg = text('deform_glsl', DEFORM, 1200, -750)
	d = G.create(glslTOP, 'deform')
	d.par.pixeldat = dg
	d.par.outputresolution = 'custom'
	d.par.resolutionw, d.par.resolutionh = 134, 134
	d.par.format = 'rgba32float'
	d.par.inputfiltertype = 'nearest'
	d.par.tops = ' '.join(tops[n].name for n in ('bind', 'basis', 'skin', 'snap'))  # it has three wires only
	d.seq.vec.numBlocks = 6
	for j in range(4):
		d.par[f'vec{j}name'] = f'uJ{j}'
	d.par.vec4name = 'uMix'
	d.par.vec4valuex.expr = 'parent().par.Expression'
	d.par.vec4valuey.expr = 'parent().par.Headpose'
	d.par.vec4valuez.expr = 'parent().par.Eyes'
	d.par.vec4valuew.expr = "1 if parent().par.Mode == 'overlay' else 0"
	d.par.vec5name = 'uPose'
	d.par.vec5valuex.expr = "parent().par.Headpose if parent().par.Mode == 'overlay' else parent().par.Neckpose"
	d.par.vec5valuey.expr = 'parent().par.Tongue'
	d.par.vec5valuez.expr = "1 if parent().par.Snapface and parent().par.Mode == 'overlay' else 0"
	d.par.array0name = 'uCoef'
	d.par.array0type = 'float'
	d.par.array0arraytype = 'texturebuffer'
	d.par.array0chop = seq
	d.nodeX, d.nodeY = 1350, -600
	ng = text('normals_glsl', NORMALS, 1500, -750)
	nm = G.create(glslTOP, 'normals')
	nm.par.pixeldat = ng
	nm.par.outputresolution = 'custom'
	nm.par.resolutionw, nm.par.resolutionh = 134, 134
	nm.par.format = 'rgba16float'
	nm.par.inputfiltertype = 'nearest'
	nm.inputConnectors[0].connect(d)
	nm.inputConnectors[1].connect(tops['nbrs'])
	nm.nodeX, nm.nodeY = 1500, -600

	# ---- render (y = -900)
	head = G.create(geometryCOMP, 'head')
	head.nodeX, head.nodeY = 1350, -900
	for c in head.children:
		c.destroy()
	f = head.create(fileinSOP, 'mesh')
	f.par.file.expr = "mod.gnm_runtime.model_file(parent.Face, 'models/onnx/gnm/gnm_head_template.obj')"
	f.render = f.display = True
	mv = text('mat_vert', MAT_VERT, 1350, -1050)
	mp = text('mat_pixel', MAT_PIXEL, 1500, -1050)
	mat = G.create(glslMAT, 'mat')
	mat.par.vdat, mat.par.pdat = mv, mp
	src = G.op('src')
	video = G.create(cacheTOP, 'video')  # what the head is drawn over: the source, as late as the tracking
	video.inputConnectors[0].connect(src)
	video.par.cachesize = gnm_runtime.VIDEO_SLOTS  # each camera frame has its slot; the solved one shows
	video.par.replace = True
	video.par.replaceindex.expr = f'mod.gnm_runtime.frame_id(parent()) % {gnm_runtime.VIDEO_SLOTS}'
	video.par.outputindex.expr = "op('coeffs')['slot']"
	env = G.create(blurTOP, 'env')
	env.inputConnectors[0].connect(video)
	env.par.outputresolution = 'custom'
	env.par.resolutionw, env.par.resolutionh = 128, 72
	env.par.size = 12
	soft = G.create(blurTOP, 'soft')  # the face without its pores: an element's detail and light come from the difference
	soft.inputConnectors[0].connect(video)
	soft.par.outputresolution = 'custom'
	soft.par.resolutionw.expr, soft.par.resolutionh.expr = "max(1, op('src').width * 360 // max(1, op('src').height))", '360'
	soft.par.size = 9
	mat.seq.vec.numBlocks = 2
	vs = G.create(constantCHOP, 'view_size')  # the overlay's: its materials can't ask the Render TOP that draws them
	vs.seq.const.numBlocks = 2
	vs.par.const0name, vs.par.const1name = 'w', 'h'
	# the camera's shape, scaled to fit (or fill) Output Resolution: everything in Overlay is drawn at this size
	scale = ("(max if parent().par.Outputfit == 'fill' else min)(parent().par.Outputres1 / max(1, op('src').width),"
		" parent().par.Outputres2 / max(1, op('src').height))")
	vs.par.const0value.expr = f"max(1, round(op('src').width * {scale}))"
	vs.par.const1value.expr = f"max(1, round(op('src').height * {scale}))"
	vf = G.create(glslTOP, 'video_full')  # what the overlay, its materials and the debug views read
	vf.par.pixeldat = text('video_full_glsl', UPSCALE, 1350, -1350)
	vf.inputConnectors[0].connect(video)
	vf.par.outputresolution = 'custom'
	vf.par.resolutionw.expr, vf.par.resolutionh.expr = "op('view_size')['w']", "op('view_size')['h']"
	mat.seq.sampler.numBlocks = 4
	for i, (n, o) in enumerate((('sVideo', vf), ('sEnv', env)), 2):
		mat.par[f'sampler{i}name'], mat.par[f'sampler{i}top'] = n, o
	mat.par.vec1name = 'uLook'
	mat.par.vec1valuex.expr = "parent().par.Look.menuIndex if parent().par.Mode == 'overlay' else min(1, parent().par.Look.menuIndex % 2)"
	mat.par.vec1valuey.expr, mat.par.vec1valuez.expr = "op('view_size')['w']", "op('view_size')['h']"
	mat.par.sampler0name, mat.par.sampler0top = 'sPos', d
	mat.par.sampler1name, mat.par.sampler1top = 'sNrm', nm
	mat.par.vec0name = 'uColor'
	mat.par.vec0valuex, mat.par.vec0valuey, mat.par.vec0valuez = 0.75, 0.62, 0.55
	mat.nodeX, mat.nodeY = 1500, -900
	head.par.material = mat
	head.par.drawpriority = 10  # first: the elements blend over it
	geo_names = 'head elements/*/geo*'  # every element dropped into `elements` draws (gnm_elements)
	# vertical FOV, so the head keeps its size as the view's width changes with the mode
	cam = G.create(cameraCOMP, 'cam')
	cam.par.tx, cam.par.ty, cam.par.tz = 0, 0.25, 0.75
	cam.par.viewanglemethod = 'vertfov'
	cam.par.fov = 30
	cam.par.near, cam.par.far = 0.01, 10
	cam.nodeX, cam.nodeY = 1200, -900
	r = G.create(renderTOP, 'render')
	r.par.camera, r.par.geometry = cam, geo_names
	r.par.outputresolution = 'custom'
	r.par.resolutionw.expr = "parent().par.Outputres1 // (2 if parent().par.Mode == 'split' else 1)"
	r.par.resolutionh.expr = 'parent().par.Outputres2'
	r.par.bgcolorr, r.par.bgcolorg, r.par.bgcolorb, r.par.bgcolora = 0.05, 0.05, 0.06, 1
	r.par.antialias = 'aa4'
	r.nodeX, r.nodeY = 1650, -900

	# ---- overlay: GMR's camera space, a camera at the origin with the tracker's FOV, over the source
	co = G.create(cameraCOMP, 'cam_overlay')
	co.par.tx, co.par.ty, co.par.tz = 0, 0, 0  # GMR's translation is from the camera; a new camera sits at z = 5
	co.par.viewanglemethod = 'vertfov'
	co.par.fov.expr = ("math.degrees(2 * math.atan(op('src').height / math.hypot(op('src').width, op('src').height)"
		" * math.tan(math.radians(parent().par.Camerafov / 2))))")
	co.par.near, co.par.far = 0.01, 10
	ro = G.create(renderTOP, 'render_overlay')
	ro.par.camera, ro.par.geometry = co, geo_names
	ro.par.outputresolution = 'custom'
	ro.par.resolutionw.expr, ro.par.resolutionh.expr = "op('view_size')['w']", "op('view_size')['h']"
	ro.par.bgcolora = 0
	ro.par.antialias = 'aa4'
	ov = G.create(overTOP, 'overlay')
	ov.inputConnectors[0].connect(ro)
	ov.inputConnectors[1].connect(select('camera_image', vf))
	mi = G.create(flipTOP, 'mirror')
	mi.inputConnectors[0].connect(ov)
	mi.par.flipx.expr = 'parent().par.Mirror'
	mi.nodeX, mi.nodeY = 1950, -1200
	fu = G.create(fitTOP, 'full')  # exactly Output Resolution, whatever the camera's shape
	fu.inputConnectors[0].connect(mi)
	fu.par.fit.expr = "'fitoutside' if parent().par.Outputfit == 'fill' else 'fitbest'"
	fu.par.bgcolora = 1
	fu.par.outputresolution = 'custom'
	fu.par.resolutionw.expr, fu.par.resolutionh.expr = 'parent().par.Outputres1', 'parent().par.Outputres2'
	fu.nodeX, fu.nodeY = 2100, -1200
	ro.nodeX, ro.nodeY = 1650, -1200
	ov.nodeX, ov.nodeY = 1800, -1200

	# ---- views: the face wrapper's debug image (keypoints on the camera) next to the head
	cam_mp = G.create(overTOP, 'cam_mp')  # the wrapper draws its keypoints on transparency
	image = select('debug_image', vf)
	cam_mp.inputConnectors[0].connect(select('debug_face', G.op('face').outputConnectors[1].outOP))
	cam_mp.inputConnectors[1].connect(image)
	gp = G.create(scriptTOP, 'glr_pts')
	gp.par.format = 'rgba32float'
	script_cb(gp, "gnm_runtime.cook_glr_points(scriptOp, parent(), op('glr_info'), op('video_full'))")
	ge = G.create(scriptTOP, 'glr_edges')
	ge.par.format = 'rgba32float'
	script_cb(ge, 'gnm_runtime.cook_glr_edges(scriptOp, parent())')
	gd = G.create(glslTOP, 'glr_draw')
	gd.par.pixeldat = text('glr_draw_glsl', GLR_DRAW, 1350, -1500)
	gd.par.format = 'rgba8fixed'
	for i, o in enumerate((image, gp, ge)):
		gd.inputConnectors[i].connect(o)
	gd.par.inputfiltertype = 'nearest'
	gd.par.vec0name = 'uStyle'
	gd.par.vec0valuex.expr = "max(2.0, op('view_size')['h'] / 240)"
	gd.par.vec0valuey.expr = "max(1.0, op('view_size')['h'] / 600)"
	gd.par.vec0valuez = 4
	glr_o = G.create(overTOP, 'cam_glr')
	glr_o.inputConnectors[0].connect(gd)
	glr_o.inputConnectors[1].connect(image)
	both = G.create(overTOP, 'cam_both')
	both.inputConnectors[0].connect(gd)
	both.inputConnectors[1].connect(cam_mp)
	debug = G.create(switchTOP, 'cam_debug')
	for i, o in enumerate((glr_o, both, cam_mp, image)):
		debug.inputConnectors[i].connect(o)
	debug.par.index.expr = 'parent().par.Debugview.menuIndex'
	for i, o in enumerate((gp, ge, gd, cam_mp, glr_o, both, debug)):
		o.nodeX, o.nodeY = 1200 + 150 * i, -1650
	pc = G.create(fitTOP, 'pip_cam')
	pc.inputConnectors[0].connect(debug)
	pc.par.outputresolution = 'custom'
	pc.par.resolutionw.expr = 'int(parent().par.Outputres1 * parent().par.Pipsize)'
	pc.par.resolutionh.expr = "int(parent().par.Outputres1 * parent().par.Pipsize * op('src').height / max(1, op('src').width))"
	pc.nodeX, pc.nodeY = 1800, -750
	pip = G.create(overTOP, 'pip')
	pip.inputConnectors[0].connect(pc)
	pip.inputConnectors[1].connect(r)
	pip.par.size = 'input2'
	pip.par.prefit = 'nativeres'
	pip.par.justifyh, pip.par.justifyv = 'right', 'bottom'
	pip.par.tunit = 'pixels'
	pip.par.tx, pip.par.ty = -24, 24
	pip.nodeX, pip.nodeY = 1950, -900
	sc = G.create(fitTOP, 'split_cam')
	sc.inputConnectors[0].connect(debug)
	sc.par.fit = 'fitbest'
	sc.par.bgcolora = 1
	sc.par.outputresolution = 'custom'
	sc.par.resolutionw.expr = 'parent().par.Outputres1 // 2'
	sc.par.resolutionh.expr = 'parent().par.Outputres2'
	sc.nodeX, sc.nodeY = 1800, -1050
	bg = G.create(constantTOP, 'split_bg')
	bg.par.outputresolution = 'custom'
	bg.par.resolutionw.expr, bg.par.resolutionh.expr = 'parent().par.Outputres1', 'parent().par.Outputres2'
	bg.par.alpha = 1
	bg.nodeX, bg.nodeY = 1800, -1200
	halves = []
	for name, top, under, side in (('split_l', sc, bg, 'left'), ('split', r, None, 'right')):
		o = G.create(overTOP, name)
		o.inputConnectors[0].connect(top)
		o.inputConnectors[1].connect(under or halves[-1])
		o.par.size = 'input2'
		o.par.prefit = 'nativeres'
		o.par.justifyh = side
		o.nodeX, o.nodeY = 1950 + 150 * len(halves), -1050
		halves.append(o)
	sp = halves[-1]
	out = G.create(switchTOP, 'out')
	for i, o in enumerate((pip, sp, fu)):
		out.inputConnectors[i].connect(o)
	out.par.index.expr = 'parent().par.Mode.menuIndex'
	out.nodeX, out.nodeY = 2250, -1050
	out.viewer = True
	o1 = G.op('out1') or G.create(outTOP, 'out1')  # kept: whatever is wired to the COMP stays wired
	o1.inputConnectors[0].connect(out)
	pe = G.create(parameterexecuteDAT, 'gnm_pars')
	pe.par.op = G
	pe.par.pars = 'Capture Resetidentity Saveperson Loadperson'
	pe.par.onpulse = True
	pe.par.valuechange = False
	pe.text = PAREXEC
	# shader DATs dock to the node that uses them (tidy keeps them together); the GLSL MAT's own defaults go
	for extra in list(mat.docked):
		if extra.valid and extra not in (mv, mp):
			extra.destroy()
	for dat, host in ((dg, d), (ng, nm), (mv, mat), (mp, mat), (gd.par.pixeldat.eval(), gd), (vf.par.pixeldat.eval(), vf)):
		dat.dock = host
	for n in ('_p', 'roi_fixed'):  # strays from earlier builds and probes
		if G.op(n) is not None:
			G.op(n).destroy()
	importlib.reload(gnm_layout)
	gnm_layout.later(G)
	res = {}
	res['model'] = model
	return res


try:
	print(build())
except Exception:
	import traceback
	print('ERR', traceback.format_exc()[-800:])
