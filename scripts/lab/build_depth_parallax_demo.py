"""Build /project1/Demos/DepthParallaxDemo (run inside TD through the bridge's /run): photos with their baked depth maps
beside them as TOPs, switched into one DepthParallax, and an X/Y position that moves it.

To add a photo inside the demo: copy a photoN / depthN pair, wire them into image_switch and depth_switch
(same order in both), set the new photo's File, select it and press Bake Depth. Baking saves a 3840 x 2160 copy of the
photo (<photo>_4k.jpg, cropped to fill) with its depth map beside it, and points the photo TOP at the copy.

	curl -X POST --data-binary @scripts/lab/build_depth_parallax_demo.py http://127.0.0.1:3031/run
"""

NAME = 'DepthParallaxDemo'
PHOTOS = [	# CC0, commons.wikimedia.org/wiki/File:Red_taxi_hong_kong_street_(Unsplash).jpg
	'media/parallax/hong_kong_taxi_4k.jpg',
	'media/parallax/crowd_4k.jpg',
]

BAKE = '''# Bakes the photo's depth map with scripts/bake_depth.py, in its own process so TouchDesigner never waits.
import os
import shutil
import subprocess
import time

SIZE = (3840, 2160)
job = {}


def absolute(path):
	return path if os.path.isabs(path) else os.path.join(project.folder, path)


def photo_top(comp):
	"""The selected photo's Movie File In TOP: whatever is wired into image_switch at that index."""
	wires = comp.op('image_switch').inputs
	return wires[min(int(comp.par.Photo) - 1, len(wires) - 1)] if wires else None


def depth_path(photo):
	"""<photo>_depth.png next to the photo; the depth TOPs' File expression."""
	return os.path.splitext(photo)[0] + '_depth.png' if photo else ''


def refresh(comp):
	top = photo_top(comp)
	comp.par.Ready = top is not None and os.path.exists(absolute(depth_path(top.par.file.eval())))
	if not job:
		comp.par.Status = 'Ready' if comp.par.Ready else 'No depth map yet: press Bake Depth'


def start(comp):
	if job:
		return
	top = photo_top(comp)
	photo = absolute(top.par.file.eval()) if top is not None else ''
	script = os.path.join(project.folder, 'scripts', 'bake_depth.py')
	python = shutil.which('python')
	if not os.path.isfile(photo) or not os.path.isfile(script) or not python:
		comp.par.Status = 'Not found: ' + ('the photo' if not os.path.isfile(photo) else 'scripts/bake_depth.py' if python else 'python on the PATH')
		return
	command = [python, '-u', script, photo]
	show = None
	if (top.width, top.height) != SIZE:	# bake a 4K copy, and show that from then on
		command += ['--fit', '%dx%d' % SIZE]
		show = (top, os.path.splitext(top.par.file.eval())[0] + '_4k.jpg')
		photo = absolute(show[1])
	target = depth_path(photo)
	# TouchDesigner's own Python settings would break another Python
	env = {k: v for k, v in os.environ.items() if k.upper() not in ('PYTHONHOME', 'PYTHONPATH')}
	log = open(os.path.join(project.folder, 'build', 'bake_depth.log'), 'w')
	temporary = target[:-4] + '.baking.png'	# the old map stays in use until the new one is whole
	process = subprocess.Popen(command + ['-o', temporary, '--size', str(int(comp.par.Bakesize))],
		stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=subprocess.CREATE_NO_WINDOW)
	job.update(process=process, log=log, began=time.time(), target=target, temporary=temporary, show=show)
	poll(comp)


def poll(comp):
	if not job:
		return
	code = job['process'].poll()
	if code is None:
		comp.par.Status = f"Baking... {time.time() - job['began']:.0f} s"
		run('args[0].module.poll(args[1])', me, comp, delayFrames=30)
		return
	job['log'].close()
	seconds, target, temporary, show = time.time() - job['began'], job['target'], job['temporary'], job['show']
	job.clear()
	if code or not os.path.exists(temporary):
		comp.par.Status = 'Bake failed: see build/bake_depth.log'
		return
	os.replace(temporary, target)
	if show:
		show[0].par.file = show[1]
	for top in comp.findChildren(type=moviefileinTOP, depth=1):	# show the new map
		if absolute(top.par.file.eval()).replace('\\\\', '/').lower() == target.replace('\\\\', '/').lower():
			top.par.reloadpulse.pulse()
	refresh(comp)
	if comp.par.Ready:
		comp.par.Status = f'Ready (baked in {seconds:.0f} s)'
'''


def build():
	home = op('/project1/Demos')
	old = home.op(NAME)
	if old:
		old.destroy()
	comp = home.create('baseCOMP', NAME)
	comp.nodeX, comp.nodeY = 525, 200

	page = comp.appendCustomPage('Demo')

	def par(kind, name, label, default=None, lo=None, hi=None, help=''):
		group = getattr(page, 'append' + kind)(name, label=label)
		for i, p in enumerate(group):
			if default is not None:
				p.default = p.val = default[i] if isinstance(default, tuple) else default
			if lo is not None:
				p.normMin, p.normMax = lo, hi
			p.help = help
		return group[0]

	par('Int', 'Photo', 'Photo', 1, 1, len(PHOTOS), 'Which photo and depth pair goes into the parallax. The files are set on the photo TOPs inside.')
	par('Pulse', 'Bake', 'Bake Depth', help='Makes a 3840 x 2160 copy of the selected photo (<photo>_4k.jpg, unless it\'s that size already) and its depth map (<photo>_4k_depth.png) with scripts/bake_depth.py. Needed once per photo.')
	par('Int', 'Bakesize', 'Bake Size', 2016, 1008, 3024, 'Long side the depth model runs at. Larger follows outlines more closely and takes longer.')
	par('Str', 'Status', 'Status', '').readOnly = True
	par('Toggle', 'Ready', 'Depth Map Ready', False).readOnly = True
	control = par('Menu', 'Control', 'X/Y From', help='CHOP Input: channels u and v (0 to 1) wired into the demo; without them it uses Position.')
	control.menuNames, control.menuLabels = ['chop', 'mouse', 'position'], ['CHOP Input (u, v)', 'Mouse', 'Position Below']
	control.default = control.val = 'chop'
	control.startSection = True
	par('UV', 'Position', 'Position', (0.5, 0.5), 0.0, 1.0, 'X/Y, 0 to 1. 0.5, 0.5 is the photo unchanged.')
	par('XY', 'Amount', 'Amount', (0.5, 0.25), -1.0, 1.0, 'How far the picture moves at the edges. Negative reverses it.')
	par('Float', 'Height', 'Depth Strength', 0.1, 0.0, 0.5, 'How deep the scene is. Higher moves more, but shows more of the filled-in background beside people and objects.')
	par('Float', 'Steady', 'Steady Depth', 0.4, 0.0, 1.0, 'The depth that stays in place (0 = far, 1 = near).')
	par('Toggle', 'Hideborders', 'Hide Borders', True, help='Zooms in just enough that the largest move never shows past the photo\'s edges.')

	def make(kind, name, x, y, **pars):
		node = comp.create(kind, name)
		for key, value in pars.items():
			if isinstance(value, str) and value.startswith('='):
				getattr(node.par, key).expr = value[1:]
			else:
				setattr(node.par, key, value)
		node.nodeX, node.nodeY = x, y
		return node

	# Each photo and its depth map, side by side
	make('textDAT', 'bake', 0, -700).text = BAKE
	switches = {}
	for name, y in (('image_switch', 0), ('depth_switch', -150)):
		switches[name] = make('switchTOP', name, 450, y, index='=parent().par.Photo - 1')
	for i, file in enumerate(PHOTOS, 1):
		photo = make('moviefileinTOP', f'photo{i}', 0, 300 - 150 * i, file=file)
		depth = make('moviefileinTOP', f'depth{i}', 200, 300 - 150 * i,
			file="=op('bake').module.depth_path(op(f'photo{me.digits}').par.file.eval())")
		switches['image_switch'].inputConnectors[i - 1].connect(photo)
		switches['depth_switch'].inputConnectors[i - 1].connect(depth)

	make('inCHOP', 'in_xy', 200, -350)
	make('mouseinCHOP', 'mouse', 200, -470)
	pick = ("=(op('mouse')['{1}'] + 1) / 2 if parent().par.Control == 'mouse' else "
		"op('in_xy')['{0}'] if parent().par.Control == 'chop' and op('in_xy').chan('{0}') is not None else parent().par.Position{0}")
	xy = make('constantCHOP', 'xy', 450, -350, const0name='u', const0value=pick.format('u', 'tx'),
		const1name='v', const1value=pick.format('v', 'ty'))

	parallax = comp.loadTox('tox/components/DepthParallax.tox')
	parallax.nodeX, parallax.nodeY = 800, -60
	parallax.inputConnectors[0].connect(switches['image_switch'])
	parallax.inputConnectors[1].connect(switches['depth_switch'])
	parallax.inputConnectors[2].connect(xy)
	parallax.par.Motion = 'none'
	parallax.par.Smooth = 0	# baked depth doesn't flicker, and a switch should be instant
	parallax.par.Height.expr = "parent().par.Height if parent().par.Ready else 0"	# flat until there's a map
	# The largest shift at an edge, both sides, as a share of the picture
	parallax.par.Zoom.expr = ("1 / (1 - min(0.5, 2.1 * me.par.Height * max(parent().par.Steady, 1 - parent().par.Steady) * "
		"max(abs(parent().par.Amountx) * op('image_switch').height / op('image_switch').width, abs(parent().par.Amounty)))) "
		"if parent().par.Hideborders else 1")
	parallax.par.Steady.expr = 'parent().par.Steady'
	parallax.par.Positionamountx.expr = 'parent().par.Amountx'
	parallax.par.Positionamounty.expr = 'parent().par.Amounty'
	parallax.par.Edgewidth = 0.004	# a baked map's outlines are much sharper than a live one's
	parallax.par.Quality = 256

	make('outTOP', 'out1', 1050, -60).inputConnectors[0].connect(parallax.outputConnectors[0])
	watch = make('parameterexecuteDAT', 'watch', 200, -700, op='.. photo*', pars='Photo Bake file', valuechange=True, onpulse=True, custom=True, builtin=True)
	watch.text = ("def onValueChange(par, prev):\n\tif par.name in ('Photo', 'file'):\n\t\top('bake').module.refresh(parent())\n\treturn\n\n"
		"def onPulse(par):\n\top('bake').module.start(parent())\n\treturn\n")
	comp.par.opviewer = 'out1'
	comp.viewer = True
	comp.op('bake').module.refresh(comp)

	# Sample input beside the demo: a point wandering like a person in a camera's view. Replace it with a tracker's u, v.
	for name in ('sample_xy_out', 'sample_xy'):
		if home.op(name):
			home.op(name).destroy()
	noise = home.create('noiseCHOP', 'sample_xy')
	noise.par.channelname = 'u v'
	noise.par.timeslice = True
	noise.par.period = 5	# seconds: smaller = faster
	noise.par.amp = 0.45
	noise.par.offset = 0.5
	noise.nodeX, noise.nodeY = 125, 200
	limit = home.create('limitCHOP', 'sample_xy_out')
	limit.par.type, limit.par.min, limit.par.max = 'clamp', 0, 1
	limit.inputConnectors[0].connect(noise)
	limit.nodeX, limit.nodeY = 325, 200
	limit.viewer = True
	comp.inputConnectors[0].connect(limit)
	return comp


import traceback
try:
	comp = build()
	print('built', comp.path, comp.par.Status.eval(), comp.errors(recurse=True)[:400], [(c.name, round(c.eval(), 2)) for c in comp.op('mouse').chans()])
except Exception:
	print(traceback.format_exc()[-600:])
