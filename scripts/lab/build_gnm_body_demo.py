"""Build /project1/Demos/GNMBodyDemo (run inside TD through the bridge's /run): augmented reality on a real person. A camera or a
clip goes in; a ribbon or plants wrap around whoever is in it, pass behind them and come out in front. Google's GNM Body
follows the person unseen, only to decide what hides what.

	MediaPipe Holistic (pose, hands, face) + MediaPipe Segment (the outline) -> GNMBodyPuppet (Hide Body on)

Export: scripts/export_hand_built.py, NAMES = ['GNMBodyDemo']. GNMBodyPuppet downloads its own files.
"""
import importlib
import json
import sys
from pathlib import Path

HOME = globals().get('HOME') or '/project1/Demos'
NAME = 'GNMBodyDemo'
CLIP = 'media/dancer.mp4'

python_dir = (Path(project.folder) / 'python').as_posix()
if python_dir not in sys.path:
	sys.path.insert(0, python_dir)
import gnm_body_wear
import gnm_body_wear_builder
import wrapper_builder
for module in (gnm_body_wear, wrapper_builder, gnm_body_wear_builder):
	importlib.reload(module)

MODEL_SWITCH = '''# Nothing loads when a project opens: the models follow the demo's Active.
def onValueChange(par, prev):
	apply()

def apply():
	for name in ('MediaPipeHolistic', 'MediaPipeSegment'):
		parent().op(name).par.Active = parent().par.Active.eval()
'''


def build(home):
	old = home.op(NAME)
	position = (old.nodeX, old.nodeY) if old else (525, 500)
	if old:
		old.destroy()
	comp = home.create(baseCOMP, NAME)
	comp.nodeX, comp.nodeY = position
	page = comp.appendCustomPage('Demo')
	wrapper_builder._page_par(page, 'Toggle', 'Active', 'Active', False, 'Loads and runs the tracking models.')
	wrapper_builder._page_par(page, 'File', 'Clip', 'Test Clip', CLIP, 'Played while nothing is wired into the input.')
	wrapper_builder._page_par(page, 'Float', 'Fov', 'Camera FOV', 50.0, "The camera's horizontal field of view.", 20.0, 90.0)
	wrapper_builder._page_par(page, 'Float', 'Uprightfix', 'Upright Fix (deg)', 10.0, 'Takes forward lean off the torso.', -10.0, 35.0)
	status = page.appendStr('Modelstatus', label='Model Status')[0]
	status.expr = "op('./GNMBodyPuppet').par.Modelstatus"
	status.readOnly = True
	status.help = 'GNM Body downloads its model files (48 MB) the first time.'
	gnm_body_wear_builder.pages(comp)
	comp.par.Hidebody.default = comp.par.Hidebody.val = True
	comp.par.Band = True

	def make(kind, name, x, y):
		node = comp.create(kind, name)
		node.nodeX, node.nodeY = x, y
		return node

	clip = make(moviefileinTOP, 'clip', 0, -150)
	clip.par.file.expr = 'parent().par.Clip'
	camera = make(inTOP, 'in_camera', 0, 0)
	source = make(switchTOP, 'source', 200, 0)
	source.inputConnectors[0].connect(clip)
	source.inputConnectors[1].connect(camera)
	source.par.index.expr = 'len(parent().inputConnectors[0].connections) > 0'

	def tox(path, x, y):
		node = comp.loadTox(f'{project.folder}/{path}')
		node.nodeX, node.nodeY = x, y
		return node
	out = lambda node, name: next(c for c in node.outputConnectors if c.outOP.name == name)
	body = tox('tox/MediaPipeHolistic.tox', 400, 0)
	body.par.Outputworld = True	# the solver reads the landmarks in metres
	body.inputConnectors[0].connect(source)
	outline = tox('tox/MediaPipeSegment.tox', 650, 200)
	outline.inputConnectors[0].connect(out(body, 'passthrough'))
	puppet = tox('tox/components/GNMBodyPuppet.tox', 900, 0)
	puppet.inputConnectors[0].connect(out(body, 'passthrough'))
	puppet.inputConnectors[1].connect(out(body, 'out_tracks'))
	puppet.inputConnectors[3].connect(out(outline, 'debug'))
	for par in puppet.customPars:
		if par.page.name == 'Wear' or par.name in ('Fov', 'Uprightfix'):
			par.bindExpr = f'parent().par.{par.name}'
			par.mode = ParMode.BIND
	make(outTOP, 'out1', 1150, 0).inputConnectors[0].connect(out(puppet, 'over_image'))
	switch = make(parameterexecuteDAT, 'models', 400, -250)
	switch.text = MODEL_SWITCH
	switch.par.op, switch.par.pars, switch.par.valuechange = '..', 'Active', True
	switch.module.apply()
	# The body's download card while its files are missing.
	comp.par.opviewer.expr = "'./GNMBodyPuppet/viewer_switch' if op('./GNMBodyPuppet').par.Downloadview else './icon' if op('./icon') else './out1'"
	comp.viewer = True
	return comp


result = build(op(HOME))
print(json.dumps({'built': result.path, 'puppet': result.op('GNMBodyPuppet').par.Status.eval(), 'errors': result.errors(recurse=True)[-300:]}))
