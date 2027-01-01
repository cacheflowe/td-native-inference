"""Lay out /project1/Demos and /project1/Components and label everything in them: a demo with what it does, its models
and its input; a component with what it does, what it takes from which models, and what it is built with. Run inside TD:

	curl -X POST --data-binary @scripts/lab/label_demos.py http://127.0.0.1:3031/run

The model names are read from what is inside each demo (the wrappers' specs, models/manifest.json), so run it again after
a demo's models change. What it does and its input are written here: add a new demo to GROUPS. Labels are annotations
named label_*; the save and export scripts skip them. A new component goes in COMPONENTS. To do only one of the two, put
`WHERE = ('Components',)` above this script's text in the POST.
"""
from collections import Counter
import json
from pathlib import Path

GROUPS = {	# title: {demo: (what it does, input)}; a demo's own source nodes sit in its box
	'Body': {
		'BodyProjectionDemo': ('Projection mapping onto a moving person.', 'Camera (plus a projector)'),
		'PersonSplitDemo': ('Each person cut out on their own layer.', 'Video clip'),
		'GNMBodyDemo': ('A text band and plants wrapped around a person.', 'Camera'),
	},
	'Face': {
		'FaceFilterDemo': ('AR masks and effects on a tracked face.', 'Camera'),
	},
	'Depth and image': {
		'RelightDemo': ('Relights a person; hands move the lights.', 'Camera'),
		'DepthCleanDemo': ('Fills holes and noise in a depth camera.', 'RealSense color + depth'),
		'DepthParallaxDemo': ('Photos that shift with the viewer.', 'Photos with depth baked ahead'),
		'FlowFlowed': ('Motion that spreads like a fluid. Flow Source can use the Optical Flow TOP instead of the model. In progress, not exported.', 'Camera'),
	},
}
SOURCES = {	# nodes beside a demo, moved into its box: name -> (column, row)
	'DepthCleanDemo': {'realsense_rgb': (0, 0), 'realsense_depth': (1, 1), 'rs_options': (3, 0), 'rs_options_chop': (3, 1)},
	'DepthParallaxDemo': {'sample_xy': (0, 0), 'sample_xy_out': (1, 0), 'null4': (3, 0)},
	'FlowFlowed': {'null2': (1, 0), 'displace2': (3, 0)},
}
# The shared video (/project1/VideoSource) reaches each of these through its own Select TOP in its box, not a wire across the
# network. The Select stays beside the demo, never inside: its path would break the exported tox.
# name -> (input to feed, other nodes beside it that take the same video: {node: input})
VIDEO = '/project1/VideoSource/out1'
VIDEO_INPUTS = {
	'BodyProjectionDemo': (0, {'comp1': 0}), 'PersonSplitDemo': (0, {}), 'GNMBodyDemo': (0, {}), 'FaceFilterDemo': (0, {}),
	'RelightDemo': (0, {}), 'DepthCleanDemo': (0, {}), 'FlowFlowed': (0, {'null2': 0}),
	'ProjectorMap': (0, {}), 'LatencyLoop': (0, {}),
}
COMPONENTS = {	# grouped by what they need from the library; none holds a model. title: {component: (what it does, takes)}
	'Pose joints': {
		'CapsuleMatte': ('Draws a body-shaped matte from a pose.', 'Joints from MediaPipe Holistic GPU or MediaPipe Pose'),
		'LeadCheck': ('Compares predicted joints with where they ended up.', 'Joints from any tracker, such as MediaPipe Pose or Hands'),
	},
	'Person segmentation': {
		'PersonSplit': ('Gives each tracked person their own cutout, matte and channels.', 'YOLO26 Segmentation: matte, image, tracks'),
	},
	'Depth and normals': {
		'Relight': ('Lights a person with two lights that can follow the hands.', 'DAViD: image, normals, matte, depth. Optional: MediaPipe Hands tracks'),
		'DepthParallax': ('Moves a virtual camera over a flat picture.', 'An image and its depth: Depth Anything V2 or 3, or a depth camera'),
	},
	'Projector': {
		'ProjectorMap': ('Calibrates camera to projector and warps content to fit.', 'Camera, a person matte (RVM, MODNet, DAViD Matte or MediaPipe Segment). Optional: content'),
		'LatencyLoop': ('Measures the delay from camera to projector.', 'Camera and content. No model'),
	},
}
COMPONENT_SOURCES = {'DepthParallax': {'dp_clip': (0, 0), 'dp_image': (1, 0), 'null1': (3, 0)}}
BUILT_WITH = {'glslTOP': 'GLSL TOP', 'scriptCHOP': 'Script CHOP', 'renderselectTOP': 'Render Select', 'feedbackTOP': 'Feedback TOP',
	'analyzeTOP': 'Analyze TOP', 'toptoCHOP': 'TOP to CHOP', 'executeDAT': 'Execute DAT', 'OnnxTOP': 'ONNX TOP', 'MediapipeTOP': 'MediaPipe TOP',
	'TrackerDAT': 'Tracker DAT', 'PuppetCHOP': 'Puppet CHOP', 'opticalflowTOP': 'Optical Flow TOP', 'renderTOP': 'Render TOP'}
EXTRA_MODELS = {'GNMBodyPuppet': 'GNM Body'}	# components that bring their own model files
BOX_W, BOX_H, GAP = 760, 400, 40
COLORS = {'Body': (0.30, 0.42, 0.55), 'Face': (0.52, 0.36, 0.48), 'Depth and image': (0.34, 0.48, 0.38),
	'Pose joints': (0.30, 0.42, 0.55), 'Person segmentation': (0.52, 0.36, 0.48), 'Depth and normals': (0.34, 0.48, 0.38), 'Projector': (0.50, 0.43, 0.28)}


def models(demo):
	"""Display names of the models a demo runs, in order of appearance."""
	found = []
	manifest = json.loads((Path(project.folder) / 'models' / 'manifest.json').read_text(encoding='utf-8'))['models']
	names = {'models/' + f['path']: entry['name'] for entry in manifest for f in entry['files']}

	def walk(comp):
		for child in sorted(comp.children, key=lambda c: c.name.lower()):
			if child.isCOMP:
				spec = child.fetch('wrapper_spec', None, search=False)
				if child.name in EXTRA_MODELS:
					found.append(EXTRA_MODELS[child.name])
				elif spec:
					found.append(spec['label'])
				else:
					walk(child)
			elif child.OPType in ('OnnxTOP', 'MediapipeTOP', 'MediapipeaudioCHOP') and hasattr(child.par, 'Model'):
				path = child.par.Model.eval()
				found.append(names.get(path, Path(path).name).split(' (')[0])
	walk(demo)
	return list(dict.fromkeys(found))


def box(home, name, title, body, x, y, w, h, color, size):
	note = home.op(name) or home.create(annotateCOMP, name)
	note.name = name	# create() ignores the name for annotations
	note.nodeX, note.nodeY, note.nodeWidth, note.nodeHeight = x, y, w, h
	note.par.Mode = 'annotate'
	note.par.Titletext, note.par.Bodytext = title, body
	note.par.Titleheight, note.par.Bodyfontsize = size
	note.par.Backcolorr, note.par.Backcolorg, note.par.Backcolorb = color
	return note


def built_with(comp):
	"""The operators that do the work in a component, with counts."""
	counts = Counter(o.OPType for o in comp.findChildren())
	return [f'{title} x{counts[kind]}' if counts[kind] > 1 else title for kind, title in BUILT_WITH.items() if counts[kind]]


def video(home, name, x, y):
	"""The demo's own Select of the shared video, wired in unless something else already feeds that input."""
	if name not in VIDEO_INPUTS or not op(VIDEO):
		return
	index, others = VIDEO_INPUTS[name]
	select = home.op(f'video_{name}') or home.create(selectTOP, f'video_{name}')
	select.par.top, select.nodeX, select.nodeY = VIDEO, x, y
	for node, slot in [(home.op(name), index)] + [(home.op(n), i) for n, i in others.items() if home.op(n)]:
		wired = node.inputConnectors[slot].connections
		if not wired or wired[0].owner == home.op('camera'):
			node.inputConnectors[slot].connect(select)


def label(home, groups, sources, components=False):
	report, used, column = {}, set(), 0
	for group, demos in groups.items():
		demos = {name: text for name, text in demos.items() if home.op(name)}
		x = column * (BOX_W + GAP * 3)
		height = len(demos) * (BOX_H + GAP) + GAP
		key = 'label_group_' + group.split()[0].lower()
		box(home, key, group, '', x - GAP, -height, BOX_W + GAP * 2, height + 60, tuple(c * 0.6 for c in COLORS[group]), (50, 10))
		used.add(key)
		for row, (name, (does, source)) in enumerate(demos.items()):
			demo, top = home.op(name), -GAP - row * (BOX_H + GAP)
			if components:
				report[name] = built_with(demo)
				body = f'{does}\nTakes: {source}\nBuilt with: {", ".join(report[name])}'
			else:
				report[name] = models(demo)
				body = f'{does}\nModels: {", ".join(report[name]) or "none running live"}\nInput: {source}'
			box(home, f'label_{name}', name, body, x, top - BOX_H, BOX_W, BOX_H, COLORS[group], (36, 16))
			used.add(f'label_{name}')
			demo.nodeX, demo.nodeY = x + 370, top - BOX_H + 120
			video(home, name, x + (30 if name == 'FlowFlowed' else 200), top - BOX_H + 140)
			for node, (c, r) in sources.get(name, {}).items():
				if home.op(node):
					home.op(node).nodeX, home.op(node).nodeY = x + 30 + c * 170 + (40 if c > 2 else 0), top - BOX_H + 140 - r * 120
		column += 1
	for old in home.findChildren(type=annotateCOMP, depth=1):
		if old.name.startswith('label_') and old.name not in used:
			old.destroy()
	known = {name for demos in groups.values() for name in demos}
	report['unlabelled'] = [c.name for c in home.findChildren(type=COMP, depth=1) if c.OPType != 'annotateCOMP' and c.name not in known]
	return report


WHERE = globals().get('WHERE') or ('Demos', 'Components')
if 'Demos' in WHERE:
	print(json.dumps(label(op('/project1/Demos'), GROUPS, SOURCES)))
if 'Components' in WHERE:
	print(json.dumps(label(op('/project1/Components'), COMPONENTS, COMPONENT_SOURCES, components=True)))
