# Boot code for building the public td-native-inference.toe from scratch (scripts/lab/build_public_toe.ps1).
# It runs inside a throwaway TouchDesigner, in the Execute DAT `boot` of the PublicBuild COMP:
#   TDNI_PUBLIC_PHASE=save : TD opened build/PublicBuild.tox; save it as <repo>/build_public.toe and quit (TD loads the
#                            repo's plugins/ only next to a .toe it starts on, and the demos hold custom OPs).
#   TDNI_PUBLIC_PHASE=build: TD opened build_public.toe; build the public network in /project1, remove this COMP, save
#                            <repo>/td-native-inference.toe and quit.
# Result (or the error) in build/public_toe.json.
import json
import os
import traceback

REPO = (os.environ.get('TDNI_REPO') or '').replace('\\', '/')
PHASE = os.environ.get('TDNI_PUBLIC_PHASE', '')
LOG = REPO + '/build/public_toe.json'
BRIDGE = REPO + '/../td-http-api/build/TdHttpApi-v0.5.0.tox'

# The public network: name, tox (linked, relative to the project), position.
DEMOS = (
	('VisionDemo', 'tox/demos/VisionDemo.tox', 0, 0),
	('AudioDemo', 'tox/demos/AudioDemo.tox', 300, 0),
	('PersonSplitDemo', 'tox/demos/PersonSplitDemo.tox', 600, 0),
)
NOTE_TITLE = 'td-native-inference'
NOTE_BODY = (
	'Native ML operators for TouchDesigner. Nothing runs until you turn a model on.\n\n'
	'VisionDemo: one camera in, a toggle per vision model (Models page). AudioDemo: microphone in, sound '
	'classification, speech to text and text to speech. PersonSplitDemo: an example built from a model and a component.\n\n'
	'Models that are not in the release download themselves the first time you turn them on; the node shows progress.\n'
	'Every model is also a standalone tox in tox/; components in tox/components/. README.md and docs/MANUAL.md explain it all.')


def _log(data):
	with open(LOG, 'w') as f:
		f.write(json.dumps(data, indent=1))


def onStart():
	if not REPO or parent().fetch('started', False):
		return
	parent().store('started', True)
	run('op(args[0]).module.step(args[0])', me.path, delayFrames=30, delayRef=op('/'))


def onCreate():
	onStart()


def step(boot_path):
	boot = op(boot_path)
	host = boot.parent()
	info = {'phase': PHASE, 'host': host.path, 'project1': [c.name for c in op('/project1').children] if op('/project1') else None}
	try:
		if PHASE == 'save':
			host.unstore('started')
			_log(info)
			project.save(REPO + '/build_public.toe')
			project.quit(force=True)
			return
		if PHASE == 'build':
			build(host, info)
	except Exception:
		info['error'] = traceback.format_exc()
		_log(info)
		project.quit(force=True)


def build(host, info):
	# Opening a .tox puts it at the root, with no /project1: make the usual one.
	root = op('/project1') or op('/').create(containerCOMP, 'project1')
	info['root'] = [c.path for c in op('/').children]
	for child in list(root.children):
		if child != host:
			child.destroy()
	for name, relative, x, y in DEMOS:
		comp = root.loadTox(REPO + '/' + relative)
		comp.name = name
		comp.nodeX, comp.nodeY = x, y
		# Linked, not copied: the .toe keeps the path, so it always shows the toxes in the repo.
		comp.par.externaltox = relative
		comp.par.enableexternaltox = True
		comp.par.savebackup = False
	bridge = root.loadTox(BRIDGE)
	bridge.name = 'TdHttpApi'
	bridge.par.externaltox = ''
	bridge.par.enableexternaltox = False
	bridge.par.savebackup = True
	bridge.nodeX, bridge.nodeY = 900, 0
	note = root.create(annotateCOMP, 'start_here')
	note.name = 'start_here'	# create() names an Annotate COMP annotate1 whatever it is given
	note.par.Titletext = NOTE_TITLE
	note.par.Bodytext = NOTE_BODY
	note.nodeX, note.nodeY = -40, 260
	note.nodeWidth, note.nodeHeight = 1000, 240
	info['built'] = [c.name for c in root.children if c != host]
	info['models_active'] = [o.path for o in root.findChildren(maxDepth=6)
		if o.OPType in ('OnnxTOP', 'MediapipeTOP', 'MediapipeaudioCHOP') and _active(o)]
	run('op(args[0]).destroy(); project.save(args[1]); args[2](args[3]); project.quit(force=True)',
		host.path, REPO + '/td-native-inference.toe', _log, info, delayFrames=30, delayRef=op('/'))


def _active(node):
	try:
		return bool(node.par.Active.eval())
	except Exception:
		return False
