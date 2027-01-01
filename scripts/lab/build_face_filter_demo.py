# Builds /project1/Demos/FaceFilterDemo (POST to the bridge's /run) and exports tox/demos/FaceFilterDemo.tox: the
# face filter as one tox to drop into any project. The network is the GNM lab's, built by the same two scripts
# (build_gnm.py, build_face_elements.py), so improve it there and run this again; a change made by hand in the
# demo is lost. What the demo adds:
#   an input: the camera wired in, or with nothing wired a webcam of its own (Camera page)
#   its own copy of the python in local/modules (synced to python/ here, plain text in the exported tox)
#   Active / Active On Start, and the models downloading themselves (python/model_download.py)
# STEP picks one: 'quiesce' (an older demo is there), 'build', 'export', some frames apart.
import importlib
import os
import sys

_py = os.path.join(project.folder, 'python')
if _py not in sys.path:
	sys.path.insert(0, _py)
import gnm_layout
import wrapper_builder
importlib.reload(wrapper_builder)
importlib.reload(gnm_layout)

STEP = globals().get('STEP') or 'build'
NAME = 'FaceFilterDemo'
HOME = op('/project1/Demos')
MODULES = ['gnm_runtime', 'gnm_elements', 'gnm_head', 'gnm_mask', 'gnm_props', 'gnm_tongue_fit', 'gnm_glr_fit', 'model_download']
ELEMENTS_ON = ['Makeup', 'LivingMask', 'Horns', 'LaserEyes', 'RopeTongue']
MODELS = ['gmr_head_cam_v4_0.onnx', 'glr_head_small_v4_0.onnx', 'glr_head_small_v4_0.metadata.json', 'gnm_head.npz',
	'gnm_head_template.obj', 'gnm_face_uv.obj', 'gnm_openxr_expressions.npz', 'gnm_openxr_tongue.npz']

DEMO_BOXES = [[
	('Start, camera and model download', '', [
		['start_state', 'camera_start', 'camera_again', 'model_start', 'model_download', 'model_manifest'],
		['download_exec', 'model_ready', 'inference_stats', 'component', 'local']]),
	('The node\'s card', '', [
		['icon', 'card_state', 'dl_panel', 'dl_accent', 'dl_title', 'dl_detail'],
		['dl_bar_back', 'dl_bar', 'dl_card', 'viewer_switch']])]]

CAMERA = '''# The demo's own webcam, used while nothing is wired into the demo. The first time it runs: the first camera, at the
# largest format up to 1080p that runs at about 30 fps. A camera or format chosen by hand is left alone.
import re

def onStart():
	pick()

def onCreate():
	run('args[0].module.pick()', me, delayFrames=5)

def pick(tries=60):
	cam = parent().op('cam_in')
	if cam.par.device.eval() and parent().par.Cameraformat.eval() and not parent().fetch('camera_picking', False):
		return
	parent().store('camera_picking', True)
	if not cam.par.device.eval() and cam.par.device.menuNames:
		cam.par.device = cam.par.device.menuNames[0]
	names = cam.par.signalformat.menuNames if cam.par.active.eval() else []  # a camera lists them once it's open
	if names:
		cam.par.signalformat = best(names) or cam.par.signalformat.eval()
		parent().unstore('camera_picking')
	elif tries > 0:
		run('args[0].module.pick(args[1])', me, tries - 1, delayFrames=30)
	else:
		parent().unstore('camera_picking')

def best(names):
	found = []
	for name in names:
		m = re.match(r'f(\\d+)x(\\d+)p-([\\d.]+)hz', name)
		if m and int(m[2]) <= 1080 and 24 <= float(m[3]) <= 61:
			found.append((int(m[1]) * int(m[2]), -float(m[3]), name))
	return max(found)[2] if found else None
'''

READY = '''# The model files arrived: load what was waiting for them.
def onValueChange(par, prev):
	if par.eval():
		run('args[0].module.load()', me, delayFrames=2)

def load():
	demo = parent()
	for n in ('gmr', 'glr'):
		demo.op(n).par.Reload.pulse()
	for f in demo.findChildren(type=fileinSOP):
		f.par.refreshpulse.pulse()
	for n in ('bind', 'basis', 'skin', 'nbrs', 'region', 'glr_edges'):
		demo.op(n).cook(force=True)
'''


def run_script(name, target):
	path = os.path.join(project.folder, 'scripts', 'lab', name)
	with open(path, encoding='utf-8') as f:
		exec(compile(f.read(), path, 'exec'), dict(globals(), TARGET=target))


def build():
	old = HOME.op(NAME)
	at = (old.nodeX, old.nodeY) if old is not None else (900, -400)
	if old is not None:  # never delete a running OnnxTOP (docs/learnings/td-crashes.md)
		assert not old.par.Active.eval() and not old.allowCooking, f'switch {NAME} off first (STEP = quiesce)'
		old.destroy()
	demo = HOME.create(baseCOMP, NAME)
	demo.nodeX, demo.nodeY = at
	demo.par.parentshortcut = 'Face'
	page = demo.appendCustomPage('Demo')
	active = page.appendToggle('Active', label='Active')[0]
	active.val = active.default = False
	active.help = 'Runs the face tracking. Off: the camera passes through, and the models leave GPU memory after 30 s.'
	wrapper_builder._add_start_state(demo, page)
	for name, label, target in (('Camera', 'Camera (Nothing Wired In)', 'device'), ('Cameraformat', 'Camera Format', 'signalformat')):
		p = page.appendMenu(name, label=label)[0]
		p.menuSource = f"op('./cam_in').par.{target}"
		p.bindExpr = f"op('./cam_in').par.{target}"

	# modules the scripts import: found here before the project's python path
	modules = demo.create(baseCOMP, 'local').create(baseCOMP, 'modules')
	for i, m in enumerate(MODULES):
		wrapper_builder._synced_dat(modules, m, f'python/{m}.py').nodeX = i * 150

	source = demo.create(inTOP, 'still')  # the lab's test image has this place
	source.par.label = 'camera'
	demo.create(infoCHOP, 'still_info').par.op.expr = 'mod.gnm_runtime.feeding(parent())'
	cam = demo.create(videodeviceinTOP, 'cam_in')
	cam.par.device = cam.par.signalformat = ''
	run_script('build_gnm.py', demo.path)
	run_script('build_face_elements.py', demo.path)

	src = demo.op('src')
	src.par.index.expr = '(absTime.frame, 0 if parent().inputConnectors[0].connections else 1)[1]'  # wiring alone doesn't cook it
	cam.par.active.expr = "parent().par.Active and op('src').par.index > 0.5"
	demo.op('face').par.Active.expr = 'parent().par.Active'
	picker = demo.create(executeDAT, 'camera_start')
	picker.par.start = picker.par.create = True
	picker.text = CAMERA
	again = demo.create(parameterexecuteDAT, 'camera_again')  # Active turned on later
	again.par.op = '..'
	again.par.pars = 'Active'
	again.par.valuechange, again.par.onpulse = True, False
	again.text = "def onValueChange(par, prev):\n\tif par.eval():\n\t\tparent().op('camera_start').module.pick()\n"

	wrapper_builder._synced_dat(demo, 'component', 'python/wrapper_runtime.py')
	demo.create(infoCHOP, 'inference_stats').par.op = demo.op('gmr')
	spec = {'name': NAME, 'preset': {m: f'models/onnx/gnm/{m}' for m in MODELS}}
	assert wrapper_builder._build_download(demo, spec, demo.op('gmr')), 'models/manifest.json has no gnm entry'
	glr = demo.op('glr')
	glr.par.Active.expr = f'({glr.par.Active.expr}) and parent().par.Active and parent().par.Modelready'
	watch = demo.create(parameterexecuteDAT, 'model_ready')
	watch.par.op = '..'
	watch.par.pars = 'Modelready'
	watch.par.valuechange, watch.par.onpulse = True, False
	watch.text = READY

	demo.par.Mode.default = demo.par.Mode.val = 'overlay'
	demo.par.Personfile.val = demo.par.Personfile.default = ''
	for e in demo.op('elements').children:
		e.par.On = e.name in ELEMENTS_ON
	about = demo.appendCustomPage('About')
	version = about.appendStr('Version', label='Version')[0]
	version.val = version.default = wrapper_builder.version()
	version.readOnly = True
	demo.sortCustomPages('Demo', 'Elements', *[p.name for p in demo.customPages if p.name not in ('Demo', 'Elements')])
	wrapper_builder._build_status_card(demo)
	for node in demo.findChildren(depth=1):
		node.viewer = False
	wrapper_builder._wire_download_viewer(demo, wrapper_builder._add_icon(demo, NAME, './out'))
	gnm_layout.later(demo, DEMO_BOXES)  # after build_gnm.py's own
	return demo.path


def quiesce():
	demo = HOME.op(NAME)
	if demo is None:
		return 'nothing there'
	demo.par.Active = False
	for n in ('gmr', 'glr'):
		demo.op(n).par.Unload.pulse()
	run('args[0].allowCooking = False', demo, delayFrames=30)
	return 'build again in 60 frames'


def export():
	demo = HOME.op(NAME)
	assert demo.op('beta').numRows == 0, 'a captured identity is in the demo: Reset Identity first'
	stuck = [f'{o.path}.{p.name}' for o in [demo, *demo.findChildren()] for p in o.pars()
		if any(t in str(x) for x in (p.val, p.expr, p.bindExpr) for t in (demo.path, '/project1/'))]
	assert not stuck, f'absolute paths, they break anywhere else: {stuck[:8]}'
	path = os.path.join(project.folder, 'tox', 'demos', f'{NAME}.tox')
	wrapper_builder.export(demo, path)
	return os.path.getsize(path), wrapper_builder.check_export(path)


try:
	print(STEP, {'build': build, 'quiesce': quiesce, 'export': export}[STEP]())
except Exception:
	import traceback
	print('ERR', traceback.format_exc()[-1200:])
