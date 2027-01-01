"""Build /project1/VideoSource: the one camera and clip player of the dev project. Its output is wired into VisionDemo and
the labs; the demos and components read it through Select TOPs (label_demos.py). None holds a camera or clip of its own. POST to the bridge's /run.

Source picks the camera, any clip in media/ (drop a file there and it is listed), or Other File. Only the picked one runs.
Rotate and Mirror turn the camera upright here, so every model, matte and calibration downstream sees the same image."""
import td

HOME, NAME, AT = '/project1', 'VideoSource', (350, -375)
DEVICE = globals().get('DEVICE', '')
old = td.op(f'{HOME}/{NAME}')
wires, kept = [], {}
if old is not None:
	wires = [(c.owner, c.index) for c in old.outputConnectors[0].connections]
	kept = {p.name: p.eval() for p in old.customPars}
	DEVICE = DEVICE or old.op('camera').par.device.eval()
	kept['format'] = old.op('camera').par.signalformat.eval()
	old.destroy()
comp = td.op(HOME).create(baseCOMP, NAME)
comp.nodeX, comp.nodeY = AT


def make(kind, name, x, y, *inputs):
	node = comp.create(kind, name)
	node.nodeX, node.nodeY = x, y
	for i, other in enumerate(inputs):
		node.inputConnectors[i].connect(other)
	return node


first = make(tableDAT, 'first', 0, -450)
first.clear()
first.appendRow(['name', 'label'])
first.appendRow(['camera', 'Camera'])
first.appendRow(['file', 'Other File'])
folder = make(folderDAT, 'media', 0, -600)
folder.par.rootfolder = 'media'
folder.par.subfolders = False
names = make(selectDAT, 'clip_names', 150, -600, folder)
names.par.extractcols = 'bynames'
names.par.colnames = 'name'
names.par.extractrows = 'bynames'	# clips only: the folder also holds subfolders
names.par.rownames = 'name *.mp4 *.mov *.avi *.mkv *.webm'
sources = make(mergeDAT, 'sources', 450, -450, first, names)
sources.par.byname = True

page = comp.appendCustomPage('Source')
active = page.appendToggle('Active', label='Active')[0]
active.default = active.val = True
active.help = 'Off: the camera closes and the clip stops.'
source = page.appendMenu('Source', label='Source')[0]
source.menuSource = "tdu.TableMenu(op('./sources'), nameCol='name', labelCol='name')"
source.help = 'The camera, a clip from media/, or Other File.'
other = page.appendFile('File', label='Other File')[0]
other.help = 'Played when Source is file.'
play = page.appendToggle('Play', label='Play')[0]
play.default = play.val = True
page.appendPulse('Restart', label='Restart Clip')
page = comp.appendCustomPage('Camera')
for name, label, target in (('Camera', 'Camera', 'device'), ('Cameraformat', 'Camera Format', 'signalformat')):
	p = page.appendMenu(name, label=label)[0]
	p.menuSource = f"op('./camera').par.{target}"
rotate = page.appendMenu('Rotate', label='Rotate')[0]
rotate.menuNames, rotate.menuLabels = ['0', '90', '180', '270'], ['None', '90 Clockwise', '180', '90 Counterclockwise']
rotate.help = 'For a camera mounted on its side or upside down.'
mirror = page.appendToggle('Mirror', label='Mirror')[0]
mirror.help = 'Flips the camera left to right, after Rotate.'

on_camera = "parent().par.Source == 'camera'"
camera = make(videodeviceinTOP, 'camera', 0, 0)
camera.par.active = False
if DEVICE:
	camera.par.device = DEVICE
camera.par.active.expr = f'parent().par.Active and {on_camera}'
if kept.get('format'):
	camera.par.signalformat = kept['format']
for name, target in (('Camera', 'device'), ('Cameraformat', 'signalformat')):
	comp.par[name].bindExpr = f"op('./camera').par.{target}"
turn = make(flipTOP, 'turn', 150, 0, camera)	# a quarter turn is a diagonal flop and a flip
turn.par.flop.expr = "'bottomleft' if parent().par.Rotate.menuIndex % 2 else 'off'"
turn.par.flipx.expr = 'parent().par.Rotate.menuIndex in (1, 2)'
turn.par.flipy.expr = 'parent().par.Rotate.menuIndex in (2, 3)'
flipped = make(flipTOP, 'mirror', 300, 0, turn)
flipped.par.flipx.expr = 'parent().par.Mirror'
clip = make(moviefileinTOP, 'clip', 0, -150)
clip.par.file.expr = "parent().par.File.eval() if parent().par.Source == 'file' else '' if " + on_camera + " else f'media/{parent().par.Source}'"
clip.par.play.expr = f'parent().par.Active and parent().par.Play and not {on_camera}'
pick = make(switchTOP, 'pick', 450, 0, flipped, clip)
pick.par.index.expr = f'0 if {on_camera} else 1'
out = make(outTOP, 'out1', 600, 0, pick)
restart = make(parameterexecuteDAT, 'restart', 0, -300)
restart.par.op, restart.par.pars = '..', 'Restart'
restart.par.valuechange, restart.par.onpulse = False, True
restart.text = "def onPulse(par):\n\tparent().op('clip').par.cuepulse.pulse()\n"
comp.par.opviewer = './out1'
comp.viewer = True
for name, value in kept.items():
	if name in ('Active', 'Source', 'File', 'Play', 'Rotate', 'Mirror'):
		comp.par[name] = value
for owner, index in wires:
	owner.inputConnectors[index].connect(comp.outputConnectors[0])
print(comp.path, source.menuNames)
