"""Builds the GNMBodyPuppet COMP and exports tox/components/GNMBodyPuppet.tox (run inside TD through
scripts/build_gnm_body_tox.py). Build output: change this file, never the COMP.

    In TOP (the tracked image) + In DAT (a Holistic / Pose tox's out_tracks, World Landmark Columns on) + optional
    In DAT (MediaPipeFace's out_tracks, Blendshapes on)
    -> solver (the Puppet CHOP) -> rotations -> pose (88 skinning matrices + 68 face shapes) -> deform (GLSL TOP, one
    texel per vertex) -> normals -> the body (Geometry COMP, its GLSL MAT reads the textures) -> render.
Outputs: TOP 1 the puppet (transparent background), TOP 2 over the input image, TOP 3 / 4 the posed vertices' positions
and normals (one texel each: for particles, instancing, POPs), CHOP the bone rotations.
"""

import gnm_body
import gnm_body_wear_builder as wear_builder
import puppet_builder
import wrapper_builder as wb

NAME = 'GNMBodyPuppet'
GRID = 193  # gnm_body.GRID
MODULES = ('gnm_body', 'gnm_head', 'gnm_body_wear', 'gnm_body_wear_runtime')
WEAR_PARS = ('Band', 'Bandtext', 'Route', 'Turns', 'Bandwidth', 'Bandgap', 'Growth', 'Kind', 'Origin')
FIXES = (
	('Uprightfix', 'Upright Fix (deg)', 10.0, 'Takes forward lean off the torso: MediaPipe tilts a standing person toward the camera '
		'(7 to 23 degrees on our clips).', -10.0, 35.0),
	('Clavicle', 'Collarbone Share', 0.25, "How much of a raised arm's lift the collarbone takes, so the shoulder isn't crushed.", 0.0, 1.0),
	('Headpitch', 'Head Pitch Fix (deg)', 8.0, "Tips the head back: MediaPipe's nose sits about 8 degrees below its ears.", -20.0, 20.0),
)

DEFORM = f'''// GNM Body: face shapes, then linear blend skinning. One texel per vertex; same math as gnm_body.positions.
uniform samplerBuffer uPose;  // 88 bones x 12 (row-major 3x4), then 68 face shape weights
#define GRID {GRID}
#define BONES 88
#define SHAPES 68
out vec4 fragColor;

vec4 row(int i) {{
	return vec4(texelFetch(uPose, i).r, texelFetch(uPose, i + 1).r, texelFetch(uPose, i + 2).r, texelFetch(uPose, i + 3).r);
}}

void main() {{
	ivec2 p = ivec2(gl_FragCoord.xy);
	vec3 v = texelFetch(sTD2DInputs[0], p, 0).xyz;
	for (int k = 0; k < SHAPES; k++) {{
		float w = texelFetch(uPose, BONES * 12 + k).r;
		if (w > 0.001) v += w * texelFetch(sTD2DInputs[3], ivec2(k * GRID, 0) + p, 0).xyz;
	}}
	ivec4 bone = ivec4(texelFetch(sTD2DInputs[1], p, 0) + 0.5);
	vec4 weight = texelFetch(sTD2DInputs[2], p, 0);
	vec3 o = vec3(0.0);
	for (int i = 0; i < 4; i++) {{
		if (weight[i] <= 0.0) continue;
		int b = bone[i] * 12;
		o += weight[i] * vec3(dot(row(b), vec4(v, 1.0)), dot(row(b + 4), vec4(v, 1.0)), dot(row(b + 8), vec4(v, 1.0)));
	}}
	fragColor = TDOutputSwizzle(vec4(o, 1.0));
}}
'''

NORMALS = f'''// Area-weighted vertex normals: input 1 holds each vertex's triangles (the other two corners, -1 = none).
#define GRID {GRID}
#define TILES 8
out vec4 fragColor;

vec3 P(float i) {{ int k = int(i + 0.5); return texelFetch(sTD2DInputs[0], ivec2(k % GRID, k / GRID), 0).xyz; }}

void main() {{
	ivec2 p = ivec2(gl_FragCoord.xy);
	vec3 a = texelFetch(sTD2DInputs[0], p, 0).xyz, n = vec3(0.0);
	for (int t = 0; t < TILES; t++) {{
		vec4 q = texelFetch(sTD2DInputs[1], ivec2(t * GRID, 0) + p, 0);
		if (q.x >= 0.0) n += cross(P(q.x) - a, P(q.y) - a);
		if (q.z >= 0.0) n += cross(P(q.z) - a, P(q.w) - a);
	}}
	fragColor = TDOutputSwizzle(vec4(length(n) > 0.0 ? normalize(n) : vec3(0.0, 0.0, 1.0), 1.0));
}}
'''

VERTEX = f'''// The mesh's uv is its vertex's texel in the deformer's textures.
uniform sampler2D sPos;
uniform sampler2D sNrm;
uniform sampler2D sSurface;
out Vertex {{
	vec3 worldPos;
	vec3 worldNrm;
	float bare;
	flat int part;
	flat int cameraIndex;
}} oVert;

void main() {{
	ivec2 p = ivec2(uv[0].st * {GRID}.0);
	vec4 world = TDDeform(texelFetch(sPos, p, 0).xyz);
	gl_Position = TDWorldToProj(world);
	oVert.worldPos = world.xyz;
	oVert.worldNrm = normalize(TDDeformNorm(texelFetch(sNrm, p, 0).xyz));
	vec2 s = texelFetch(sSurface, p, 0).xy;
	oVert.bare = s.x;
	oVert.part = int(s.y + 0.5);
	oVert.cameraIndex = TDCameraIndex();
}}
'''

PIXEL = '''uniform float uLook;  // 0 chrome, 1 clay, 2 skin
uniform vec3 uSuit;
uniform vec3 uSkin;
uniform sampler2D sEnv;  // the input image, blurred: the room in the metal
in Vertex {
	vec3 worldPos;
	vec3 worldNrm;
	float bare;
	flat int part;
	flat int cameraIndex;
} iVert;
layout(location = 0) out vec4 fragColor[TD_NUM_COLOR_BUFFERS];

// pupil, iris, cornea (not drawn), sclera, tongue, teeth, gums, mouth, skin
const vec3 PART[8] = vec3[](vec3(0.01), vec3(0.08, 0.16, 0.27), vec3(1.0), vec3(0.86, 0.83, 0.78), vec3(0.54, 0.12, 0.14),
	vec3(0.85, 0.79, 0.66), vec3(0.46, 0.09, 0.11), vec3(0.04, 0.005, 0.006));

vec3 chrome(vec3 N, vec3 V) {
	vec3 R = reflect(-V, N);
	vec3 room = texture(sEnv, clamp(R.xy * 0.35 + 0.5, 0.02, 0.98)).rgb;
	float sky = smoothstep(-0.25, 0.9, R.y);
	float box = smoothstep(0.55, 0.62, R.y) * smoothstep(0.75, 0.6, abs(R.x))
		+ 0.8 * smoothstep(0.72, 0.8, abs(R.x)) * smoothstep(-0.5, 0.0, R.y);
	return vec3(0.93, 0.95, 1.0) * (room * 0.75 + mix(vec3(0.05), vec3(0.35, 0.38, 0.42), sky) + box * 0.75)
		+ pow(1.0 - max(dot(N, V), 0.0), 5.0) * 0.4;
}

vec3 lit(vec3 color, vec3 N, vec3 V, float gloss) {
	vec3 key = normalize(vec3(0.45, 0.7, 0.8)), fill = normalize(vec3(-0.8, 0.1, 0.5));
	float d = 0.8 * max(dot(N, key), 0.0) + 0.3 * max(dot(N, fill), 0.0) + 0.22 * (0.6 + 0.4 * N.y);
	float s = pow(max(dot(N, normalize(key + V)), 0.0), mix(8.0, 60.0, gloss)) * gloss * 0.35;
	return color * d + s + vec3(0.12) * pow(1.0 - max(dot(N, V), 0.0), 3.0);
}

void main() {
	TDCheckDiscard();
	vec3 N = normalize(iVert.worldNrm);
	vec3 V = normalize(uTDMats[iVert.cameraIndex].camInverse[3].xyz - iVert.worldPos);
	if (dot(N, V) < 0.0) N = -N;
	vec3 c;
	if (uLook < 0.5) {
		c = chrome(N, V);  // one solid statue
	} else {
		// The model is a bare figure: below the neck it wears an opaque, matte suit. Keep it that way over people.
		vec3 own = uLook < 1.5 ? vec3(0.42, 0.38, 0.33) : iVert.part < 8 ? PART[iVert.part] : uSkin;
		float bare = iVert.part < 8 ? 1.0 : iVert.bare;
		c = lit(mix(uSuit, own, bare), N, V, uLook < 1.5 ? 0.05 : mix(0.02, 0.5, bare));
		c = pow(max(c, 0.0), vec3(0.4545));
	}
	fragColor[0] = TDOutputSwizzle(vec4(c, 1.0));
	for (int i = 1; i < TD_NUM_COLOR_BUFFERS; i++) fragColor[i] = vec4(0.0);
}
'''

PAR_EXEC = '''def onValueChange(par, prev):
	if par.name not in ('Height', 'Weight', 'Build'):
		parent().op('component').module.wear_changed(parent())
		return
	parent().op('component').module.shape_changed(parent())


def onPulse(par):
	parent().op('component').module.load(parent())
'''
MODEL_READY = '''# The downloaded files arrived: load them.
def onValueChange(par, prev):
	if par.eval():
		run("args[0].module.load(args[0].parent())", parent().op('component'), delayFrames=2)
'''
STARTUP = '''def onCreate():
	run("args[0].module.load(args[0].parent())", parent().op('component'), delayFrames=1)


def onStart():
	onCreate()
'''
POSITIONS = {
	'in_image': (0, 300), 'in_tracks': (0, 0), 'in_face': (0, -150), 'rest_pose': (0, 150), 'solver': (200, 0), 'rotations': (400, 0),
	'pose': (600, 0), 'out_rotations': (600, 150), 'bind': (400, -200), 'skin_index': (400, -350), 'skin_weight': (400, -500),
	'shapes': (400, -650), 'neighbors': (400, -800), 'surface': (400, -950), 'deform': (800, -200), 'normals': (1000, -200),
	'out_positions': (1000, -400), 'out_normals': (1200, -400), 'env': (800, 300), 'mat': (1200, -200), 'body': (1200, 0),
	'camera': (1200, 150), 'camera_image': (1200, 300), 'render': (1400, 0), 'dressed': (2400, 100), 'figure': (2600, 0), 'over': (2800, 0), 'stage': (3000, 0),
	'puppet': (2800, 150), 'over_image': (3200, 0), 'component': (0, -400), 'par_exec': (0, -550), 'startup': (0, -700), 'local': (0, -850),
}
_expr = puppet_builder._expr


def _pages(comp):
	page = comp.appendCustomPage('Body')
	wb._page_par(page, 'Str', 'Status', 'Status', '', 'Whether the model files were found.').readOnly = True
	menu = page.appendMenu('Placement', label='Placement')[0]
	menu.menuNames, menu.menuLabels = ['center', 'image'], ['Center', 'Over Image']
	menu.default = menu.val = 'image'
	menu.help = ('Center: the body stands on the floor at the origin, seen by a fixed camera. Over Image: it is drawn over the '
		'tracked person in the input image, by a camera matching Image FOV.')
	wb._page_par(page, 'Float', 'Fov', 'Image FOV', 50.0, 'Horizontal field of view assumed for the input camera (Over Image).', 20.0, 90.0)
	wb._page_par(page, 'Toggle', 'Mirror', 'Mirror', False, 'Center placement: swap left and right, for a mirrored (selfie) camera image.')
	wb._page_par(page, 'Float', 'Placesmoothing', 'Placement Smoothing', 0.6,
		"Smooths the body's position over the image (depth is the noisiest). 0 = raw.", 0.0, 0.99)
	wb._page_par(page, 'Float', 'Matchproportions', 'Match Proportions', 1.0,
		"Reshapes the body to the tracked person: their shoulder and hip widths and limb lengths (measured over a few "
		'seconds), so its joints land on theirs. 0 = the proportions of the shape below.', 0.0, 1.0)
	wb._page_par(page, 'Float', 'Height', 'Height (m)', 1.75, 'Standing height. Bone lengths change together, as they do in real people.', 1.4, 2.1)
	wb._page_par(page, 'Float', 'Weight', 'Weight', 0.0, "GNM's first body component.", -3.0, 3.0)
	wb._page_par(page, 'Float', 'Build', 'Build', 0.0, "GNM's second body component: straighter to curvier.", -3.0, 3.0)
	wb._page_par(page, 'Float', 'Expression', 'Expression', 1.0, 'How strongly the face follows. Needs Blendshapes on the '
		'MediaPipe Holistic (CPU) tox, or a MediaPipe Face tox in the third input.', 0.0, 1.5)
	wb._page_par(page, 'Float', 'Gaze', 'Gaze', 1.0, 'How far the eyes turn with the tracked gaze.', 0.0, 1.5)
	wb._page_par(page, 'Float', 'Facesmoothing', 'Face Smoothing (s)', 0.03, 'Time constant of the face shapes. 0 = raw.', 0.0, 0.3)
	for name, label, default, text, lo, hi in FIXES:
		wb._page_par(page, 'Float', name, label, default, text, lo, hi)
	size = page.appendWH('Resolution', label='Center Resolution')
	size[0].default = size[0].val = 1280
	size[1].default = size[1].val = 720
	page.appendPulse('Reload', label='Reload Model')
	look = comp.appendCustomPage('Look')
	menu = look.appendMenu('Look', label='Look')[0]
	menu.menuNames, menu.menuLabels = ['chrome', 'clay', 'skin'], ['Chrome', 'Clay', 'Skin']
	menu.default = menu.val = 'clay'
	menu.help = 'Clay and Skin: the head and hands, with a matte suit on the rest. Chrome: one solid metal statue, no suit.'
	for name, label, color in (('Suit', 'Suit', (0.05, 0.093, 0.153)), ('Skin', 'Skin', (0.67, 0.376, 0.274))):
		for p, v in zip(look.appendRGB(name, label=label), color):
			p.default = p.val = v
	wear_builder.pages(comp)
	smoothing = comp.appendCustomPage('Smoothing')
	for name, label, default, lo, hi, text in puppet_builder.SMOOTHING:
		wb._page_par(smoothing, 'Float', name, label, default, text, lo, hi)
	for name, label, text in puppet_builder.SMOOTHING_TOGGLES:
		wb._page_par(smoothing, 'Toggle', name, label, True, text)
	wb._page_par(comp.appendCustomPage('About'), 'Str', 'Version', 'Version', wb.version(),
		'The td-native-inference release this tox was built with.').readOnly = True


def _script(comp, kind, name, call):
	node = comp.create(kind, name)
	node.par.callbacks.eval().text = f"def onCook(scriptOp):\n\tparent().op('component').module.{call}(scriptOp, parent())\n"
	return node


def _glsl_top(comp, name, shader, size, fmt):
	node = comp.create('glslTOP', name)
	node.par.pixeldat.eval().text = shader
	node.par.outputresolution = 'custom'
	node.par.resolutionw, node.par.resolutionh = size
	node.par.format = fmt
	node.par.inputfiltertype = 'nearest'
	return node


def build(parent_comp):
	old = parent_comp.op(NAME)
	wires = [[c for c in connector.connections] for connector in old.inputConnectors] if old is not None else []
	position, _, outputs = wb._take_place(parent_comp, NAME)
	comp = parent_comp.create('baseCOMP', NAME)
	if position is not None:
		comp.nodeX, comp.nodeY = position
	modules = comp.create('baseCOMP', 'local').create('baseCOMP', 'modules')
	for i, m in enumerate(MODULES):
		wb._synced_dat(modules, m, f'python/{m}.py').nodeX = i * 150
	wb._synced_dat(comp, 'component', 'python/gnm_body_runtime.py')
	_pages(comp)

	image = comp.create('inTOP', 'in_image')
	image.par.connectorder = 1
	comp.create('inDAT', 'in_tracks').par.connectorder = 2
	comp.create('inDAT', 'in_face').par.connectorder = 3

	solver = puppet_builder._puppet_chop(comp, 'solver')
	comp.create('tableDAT', 'rest_pose').clear()
	solver.par.Restpose, solver.par.Tracks, solver.par.Image = 'rest_pose', 'in_tracks', 'in_image'
	for name in puppet_builder.SMOOTHING_PARS + ['Placement', 'Fov', 'Mirror', 'Placesmoothing', 'Matchproportions']:
		_expr(solver.par[name], f'parent().par.{name}')
	rotations = comp.create('nullCHOP', 'rotations')
	rotations.inputConnectors[0].connect(solver)
	comp.create('outCHOP', 'out_rotations').inputConnectors[0].connect(rotations)
	pose = _script(comp, 'scriptCHOP', 'pose', 'cook_pose')

	for name in ('bind', 'skin_index', 'skin_weight', 'shapes', 'neighbors', 'surface'):
		_script(comp, 'scriptTOP', name, 'cook_texture').par.format = 'rgba16float' if name == 'shapes' else 'rgba32float'
	deform = _glsl_top(comp, 'deform', DEFORM, (GRID, GRID), 'rgba32float')
	deform.par.tops = 'bind skin_index skin_weight shapes'
	deform.par.array0name, deform.par.array0type, deform.par.array0arraytype = 'uPose', 'float', 'texturebuffer'
	deform.par.array0chop = pose.name
	normals = _glsl_top(comp, 'normals', NORMALS, (GRID, GRID), 'rgba16float')
	normals.par.tops = 'deform neighbors'
	for order, (name, source) in enumerate((('out_positions', deform), ('out_normals', normals)), 3):
		out = comp.create('outTOP', name)
		out.par.connectorder = order
		out.inputConnectors[0].connect(source)

	env = comp.create('blurTOP', 'env')
	env.inputConnectors[0].connect(image)
	env.par.outputresolution = 'custom'
	env.par.resolutionw, env.par.resolutionh = 128, 72
	env.par.size = 12
	mat = comp.create('glslMAT', 'mat')
	for docked in list(mat.docked):
		docked.destroy()
	for name, text in (('mat_vertex', VERTEX), ('mat_pixel', PIXEL)):
		dat = comp.create('textDAT', name)
		dat.text = text
		dat.dock = mat
	mat.par.vdat, mat.par.pdat = 'mat_vertex', 'mat_pixel'
	mat.seq.sampler.numBlocks = 4
	for i, (name, top) in enumerate((('sPos', 'deform'), ('sNrm', 'normals'), ('sSurface', 'surface'), ('sEnv', 'env'))):
		mat.par[f'sampler{i}name'], mat.par[f'sampler{i}top'] = name, top
	mat.seq.vec.numBlocks = 3
	mat.par.vec0name, mat.par.vec1name, mat.par.vec2name = 'uLook', 'uSuit', 'uSkin'
	_expr(mat.par.vec0valuex, 'parent().par.Look.menuIndex')
	for i, name in ((1, 'Suit'), (2, 'Skin')):
		for axis, c in zip('xyz', 'rgb'):
			_expr(mat.par[f'vec{i}value{axis}'], f'parent().par.{name}{c}')

	body = comp.create('geometryCOMP', 'body')
	for child in list(body.children):
		child.destroy()
	mesh = body.create('fileinSOP', 'mesh')
	mesh.par.file = ''
	mesh.render = mesh.display = True
	body.par.material = mat.name

	camera = comp.create('cameraCOMP', 'camera')
	camera.par.tx, camera.par.ty, camera.par.tz = 0, 0.95, 4.2
	camera.par.viewanglemethod = 'vertfov'
	camera.par.fov, camera.par.near, camera.par.far = 30, 0.05, 50
	camera_image = comp.create('cameraCOMP', 'camera_image')
	camera_image.par.tx = camera_image.par.ty = camera_image.par.tz = 0
	_expr(camera_image.par.fov, 'parent().par.Fov')
	camera_image.par.near, camera_image.par.far = 0.05, 100
	render = comp.create('renderTOP', 'render')
	_expr(render.par.camera, "'camera_image' if parent().par.Placement == 'image' else 'camera'")
	render.par.geometry = body.name
	render.par.lights = ''
	render.par.outputresolution = 'custom'
	_expr(render.par.resolutionw, "op('in_image').width if parent().par.Placement == 'image' else parent().par.Resolutionw")
	_expr(render.par.resolutionh, "op('in_image').height if parent().par.Placement == 'image' else parent().par.Resolutionh")
	render.par.bgcolora = 0
	render.par.antialias = 'aa4'
	wearing = wear_builder.add(comp, _script)
	# Hidden from this render only: the add-ons' depth pass still needs the body.
	_expr(render.par.geometry, "'' if parent().par.Hidebody and parent().par.Placement == 'image' else 'body'")
	dressed = comp.create('overTOP', 'dressed')
	dressed.par.size = 'input2'
	dressed.inputConnectors[0].connect(wearing)
	dressed.inputConnectors[1].connect(render)
	worn_or_not = comp.create('switchTOP', 'figure')
	worn_or_not.inputConnectors[0].connect(render)
	worn_or_not.inputConnectors[1].connect(dressed)
	_expr(worn_or_not.par.index, "op('wear')['active']")
	figure = worn_or_not
	over = comp.create('overTOP', 'over')
	over.par.size = 'input2'
	over.inputConnectors[0].connect(figure)
	over.inputConnectors[1].connect(image)
	stage = comp.create('switchTOP', 'stage')
	stage.inputConnectors[0].connect(figure)
	stage.inputConnectors[1].connect(over)
	_expr(stage.par.index, 'parent().par.Placement.menuIndex')
	for order, (name, source) in enumerate((('puppet', figure), ('over_image', stage)), 1):
		out = comp.create('outTOP', name)
		out.par.connectorder = order
		out.inputConnectors[0].connect(source)

	par_exec = comp.create('parameterexecuteDAT', 'par_exec')
	par_exec.text = PAR_EXEC
	par_exec.par.op = '..'
	par_exec.par.pars = 'Height Weight Build Reload ' + ' '.join(WEAR_PARS)
	par_exec.par.valuechange = par_exec.par.onpulse = True
	startup = comp.create('executeDAT', 'startup')
	startup.text = STARTUP
	startup.par.start = startup.par.create = True
	for name, (x, y) in POSITIONS.items():
		comp.op(name).nodeX, comp.op(name).nodeY = x, y
	for node in comp.findChildren():
		node.viewer = False
	for node in comp.findChildren(depth=1):
		if node.docked:
			node.showDocked = False
	spec = {'name': NAME, 'preset': {f: f'{gnm_body.FOLDER}/{f}' for f in gnm_body.FILES}}
	assert wb._build_download(comp, spec, None), 'models/manifest.json has no gnm-body entry'
	watch = comp.create('parameterexecuteDAT', 'model_ready')
	watch.text = MODEL_READY
	watch.par.op, watch.par.pars = '..', 'Modelready'
	watch.par.valuechange, watch.par.onpulse = True, False
	for i, name in enumerate(('model_manifest', 'model_download', 'download_exec', 'model_start', 'model_ready')):
		comp.op(name).nodeX, comp.op(name).nodeY, comp.op(name).viewer = 200 + i * 200, -1150, False
	wb._build_status_card(comp)
	wb._wire_download_viewer(comp, wb._add_icon(comp, NAME, './puppet'))
	for index, connections in enumerate(wires):
		for connection in connections:
			comp.inputConnectors[index].connect(connection)
	wb._restore_wires(comp, [], outputs)
	comp.op('component').module.load(comp)
	return comp


def export(comp, destination):
	"""Save a copy without what the model file gives: the rest pose and the path to the mesh."""
	holder = comp.parent().create('baseCOMP', '_gnm_body_export')
	copy = holder.copyOPs([comp])[0]
	try:
		copy.allowCooking = False
		assert copy.op('solver').OPType != 'cplusplusCHOP', '[GNMBody] restart TouchDesigner so it registers the Puppet CHOP, then rebuild'
		copy.op('rest_pose').clear()
		for mesh in ('body/mesh', 'band_geo/mesh', 'growth_geo/mesh'):
			copy.op(mesh).par.file = ''
		copy.par.Status = copy.par.Modelstatus = ''
		copy.par.Downloadprogress = copy.par.Downloadview = 0
		copy.allowCooking = True
		return wb.export(copy, destination)
	finally:
		holder.destroy()
