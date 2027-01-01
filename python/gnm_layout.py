# The GNM Head network's layout: labelled boxes in the order data flows. Most links in it are references (a Script
# TOP reading a CHOP, a Render TOP naming its geometry), which /tidy can't see, so the builders call apply() instead.
# A node missing from SECTIONS lands in "Other". Shader and callback DATs are collapsed into the node that uses them
# (the arrow under the node opens them).
import td

GAP, BOX_GAP, PAD, TITLE = 24, 70, 30, 60

# (box title, note, rows of nodes); one inner list of boxes per band, top to bottom
SECTIONS = [
	[('1  Camera', 'video holds the last frames and shows the one the head was solved for; video_full is it at output size', [
		['still', 'src'],
		['cam_in', 'video', 'video_full'],
		['still_info', 'soft', 'env'],
		['cam_info', 'view_size']]),
	('2  Tracking', 'MediaPipe finds the face, roi crops it, GMR (head) and GLR (729 landmarks) run in the background', [
		['face', 'face_tracks', 'roi'],
		['gmr', 'gmr_info', 'gmr_stats'],
		['glr', 'glr_info', 'glr_stats']]),
	('3  Solve', 'coeffs: the pose and expression per frame; triggers: smile, brows, tongue ... for the elements', [
		['coeffs', 'coef_seq'],
		['triggers', 'beta'],
		['gnm_pars']]),
	('4  Head mesh', 'One texel per vertex: the head model as textures, deformed on the GPU', [
		['bind', 'basis', 'skin'],
		['snap', 'deform', 'normals'],
		['region', 'nbrs']])],
	[('5  Scene', 'The head and every AR element inside elements', [
		['head', 'elements'],
		['mat', 'cam_overlay', 'cam']]),
	('6  Face filter (Mode = Overlay)', 'Drawn at Output Resolution over the camera', [
		['render_overlay', 'overlay', 'mirror', 'full'],
		['camera_image']])],
	[('7  Debug and portrait views (Modes = Picture in Picture, Split)', "The trackers' points over the camera, next to the head on its own", [
		['glr_pts', 'glr_draw', 'cam_glr', 'cam_debug', 'pip_cam', 'pip'],
		['glr_edges', 'debug_face', 'cam_both', None, 'split_cam', 'split_l', 'split'],
		['debug_image', 'cam_mp', None, None, 'split_bg', 'render']]),
	('8  Output', '', [
		['out', 'out1']])],
]


def clean_docked(host):
	"""Drop the DATs TouchDesigner makes with every GLSL op that this one doesn't use, and fold the rest away."""
	if host.OPType in ('glslTOP', 'glslMAT'):
		used = {p.eval() for p in host.pars() if p.style == 'DAT'}
		for d in list(host.docked):
			if d not in used:
				d.destroy()
	for i, d in enumerate(host.docked):
		d.nodeX, d.nodeY = host.nodeX + i * 150, host.nodeY - 110
	if host.docked:
		host.showDocked = False


def box(comp, name, title, note, rows, x, top):
	"""Place rows of nodes under a titled box whose upper left is (x, top); returns its (width, height)."""
	rows = [[comp.op(n) if isinstance(n, str) else n for n in row] for row in rows]
	rows = [r for r in rows if any(r)]
	step = max(n.nodeWidth for r in rows for n in r if n) + GAP
	y = top - TITLE - PAD
	for row in rows:
		h = max(n.nodeHeight for n in row if n)
		for i, n in enumerate(row):
			if n:
				n.nodeX, n.nodeY = x + PAD + i * step, y - h + (h - n.nodeHeight) // 2
				clean_docked(n)
		y -= h + GAP
	w, h = max(len(r) for r in rows) * step - GAP + 2 * PAD, top - y - GAP + PAD
	a = comp.create(td.annotateCOMP)
	a.name = name  # create() ignores a name for these
	a.par.Titletext, a.par.Bodytext = title, note
	a.nodeWidth, a.nodeHeight = w, h
	a.nodeX, a.nodeY = x, top - h
	return w, h


def later(comp, extra=()):
	"""apply(), once the script that built the network is done: the bridge moves new nodes that overlap when /run ends."""
	td.run('args[0](args[1], args[2])', apply, comp, extra, delayFrames=3)


def apply(comp, extra=()):
	"""extra: more bands of sections, e.g. what a demo adds."""
	for a in comp.findChildren(type=td.annotateCOMP, depth=1, includeUtility=True):
		if a.name.startswith('box_'):
			a.destroy()
	bands = SECTIONS + [list(b) for b in extra]
	named = {n for band in bands for _, _, rows in band for row in rows for n in row if n}
	rest = sorted((n for n in comp.children if n.name not in named and not n.dock and n.OPType != 'annotateCOMP'), key=lambda n: n.name)
	if rest:
		bands = bands + [[('Other', '', [rest[i:i + 8] for i in range(0, len(rest), 8)])]]
	y, k = 0, 0
	for band in bands:
		x, tall = 0, 0
		for title, note, rows in band:
			if not any(n and comp.op(n if isinstance(n, str) else n.name) for r in rows for n in r):
				continue
			w, h = box(comp, f'box_{k}', title, note, rows, x, y)
			x, tall, k = x + w + BOX_GAP, max(tall, h), k + 1
		y -= tall + BOX_GAP
	return [n.name for n in rest]
