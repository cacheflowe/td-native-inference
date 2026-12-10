"""Runtime support embedded in MixamoPuppet (its `component` DAT): importing the character FBX,
binding its bones to the solver's channels, and the render's geometry. Building and exporting
live in puppet_builder.py.

The tox ships without a character (Mixamo's license allows use, not redistribution): Load
Character imports the FBX File par's file inside `fbx`, captures the rest pose from the bones'
constant values, then binds every bone's rotation (and the COMP's translate) to `rotations`.
"""

import os

import td	# imported modules don't get TD's globals (project, run)

MAX_RETRIES = 10


def _status(comp, text):
	comp.par.Status = text


def _bones(fbx):
	return [c for c in fbx.findChildren(type=td.nullCOMP) if c.OPType == 'nullCOMP']


def load_character(comp, attempt=0):
	"""(Re)import the FBX File and bind it. Safe to call any time; with no file it just clears."""
	fbx, render = comp.op('fbx'), comp.op('render')
	path = comp.par.Fbxfile.eval()
	if not path:
		fbx.par.file = ''
		render.par.geometry = ''
		_status(comp, 'Set FBX File to a Mixamo character')
		return
	full = path if os.path.isabs(path) else os.path.join(td.project.folder, path)
	if not os.path.exists(full):
		render.par.geometry = ''
		_status(comp, f'FBX not found: {path}')
		return
	if attempt == 0:
		_status(comp, 'Importing...')
		fbx.par.file = path
		fbx.par.imp.pulse()
	if not _bones(fbx):
		if attempt >= MAX_RETRIES:
			_status(comp, 'The FBX has no skeleton')
			return
		td.run("args[0].module.load_character(parent(), args[1])", comp.op('component'), attempt + 1, delayFrames=3)
		return
	bind(comp)


def _expr(par, text):
	par.expr = text
	par.mode = type(par.mode).EXPRESSION


REST_COLUMNS = ['name', 'parent', 'tx', 'ty', 'tz', 'rx', 'ry', 'rz', 's']


def _parent_bone(fbx, bone):
	"""A bone's parent: its wired input COMP, else the bone COMP holding it (a Blender Armature)."""
	holder = bone.parent()
	if bone.inputCOMPs:
		return bone.inputCOMPs[0]
	return holder if holder != fbx and holder.OPType == 'nullCOMP' else None


def _rest_world(fbx, bones):
	"""{bone: world matrix in the FBX COMP's space} at rest: bound rotations (and Match Proportions'
	scales, pre-transforms and translations) are switched to their constant values while reading, then
	restored."""
	saved = []
	for comp in fbx.findChildren():
		if comp.isCOMP and hasattr(comp.par, 'rx'):
			for axis in ('rx', 'ry', 'rz') + sum(RESHAPE.values(), ()):
				par = comp.par[axis]
				if par is None:
					continue
				if par.mode != type(par.mode).CONSTANT:
					saved.append((par, par.mode))
					par.mode = type(par.mode).CONSTANT
	try:
		inverse = fbx.worldTransform
		inverse.invert()
		return {b: inverse * b.worldTransform for b in bones}
	finally:
		for par, mode in saved:
			par.mode = mode


def flatten_armature(fbx, hips_suffix='Hips'):
	"""A Blender export puts the skeleton under its armature (a null rotated -90 on X for Z-up, sometimes scaled).
	The solver needs the Hips as the rig's root, with its rotation in the FBX COMP's space: fold the armature's
	transform into the Hips' constants and set the armature to identity. Every bone keeps its rest world transform,
	so the skinned mesh doesn't move. Returns the armature's name, or '' when there was nothing to fold."""
	hips = next((b for b in _bones(fbx) if b.name.endswith(hips_suffix)), None)
	parent = _parent_bone(fbx, hips) if hips is not None else None
	if parent is None:
		return ''
	world = _rest_world(fbx, [hips])[hips]
	ancestors = []
	node = parent
	while node is not None:
		ancestors.append(node)
		node = _parent_bone(fbx, node)
	for node in ancestors:
		for axis, value in (('tx', 0), ('ty', 0), ('tz', 0), ('rx', 0), ('ry', 0), ('rz', 0), ('sx', 1), ('sy', 1), ('sz', 1),
				('scale', 1)):
			par = node.par[axis]
			par.mode = type(par.mode).CONSTANT
			par.val = value
	s, r, t = world.decompose()
	for axis, value in zip(('tx', 'ty', 'tz', 'rx', 'ry', 'rz', 'sx', 'sy', 'sz'), (*t, *r, *s)):
		hips.par[axis].val = value	# constants: a bound rotation keeps its expression
	hips.par.scale.val = 1
	return ' > '.join(n.name for n in ancestors)


def _is_mixamo(bones):
	return any(b.name.endswith('Hips') and 'mixamorig' in b.name for b in bones)


def skeleton(fbx):
	"""The rest skeleton as bone_map.auto_map takes it."""
	bones = _bones(fbx)
	world = _rest_world(fbx, bones)
	out = []
	for b in bones:
		parent = _parent_bone(fbx, b)
		t = world[b].decompose()[2]
		out.append({'name': b.name, 'parent': parent.name if parent else '', 'pos': [t[0], t[1], t[2]]})
	return out


def read_map(table):
	"""{bone: Mixamo name} from a bone_map table (bone, mixamo); blank Mixamo cells are skipped."""
	if table is None or table.numRows < 2:
		return {}
	return {table[r, 0].val: table[r, 1].val for r in range(1, table.numRows) if table[r, 1].val}


def write_map(table, mapping):
	table.clear()
	table.appendRow(['bone', 'mixamo'])
	for bone, name in sorted(mapping.items(), key=lambda kv: kv[1]):
		table.appendRow([bone, name])


def _bone_map_lib(fbx):
	"""The tox embeds bone_map.py as a DAT next to the FBX COMP; the dev project imports it."""
	dat = fbx.parent().op('bone_map')
	if dat is not None and dat.OPType == 'textDAT':
		return dat.module
	import bone_map
	return bone_map


def mapping_for(fbx, table, remap=False):
	"""The bone map to use: none for a Mixamo rig; the table's if it fits this FBX (hand edits
	survive); else bone_map.auto_map's, written to the table. Returns (mapping, note)."""
	bones = _bones(fbx)
	if _is_mixamo(bones):
		if table is not None:
			table.clear()
		return {}, 'Mixamo rig'
	names = {b.name for b in bones}
	mapping = {} if remap else read_map(table)
	if mapping and all(b in names for b in mapping):
		return mapping, f'{len(mapping)} bones mapped (bone_map)'
	mapping, notes = _bone_map_lib(fbx).auto_map(skeleton(fbx))
	if table is not None:
		write_map(table, mapping)
	return mapping, '; '.join([f'{len(mapping)} bones auto-mapped'] + notes)


def rest_rows(fbx, mapping=None):
	"""The rig's rest pose from the bones' constant values (.val: binding them to the solver leaves
	those), as the Puppet CHOP's Rest Pose table; s is the bone's uniform scale. With a bone map,
	mapped bones get their Mixamo names. A bone whose parent isn't a bone (an IK control, a group)
	and the mapped Hips (the solver's root) become roots: their values are their rest transform in
	the FBX COMP's space, which matches what TD draws while those parents only translate."""
	mapping = mapping or {}
	bones = _bones(fbx) if fbx else []
	names = {b.name for b in bones}
	bake = []
	for b in bones:
		parent = _parent_bone(fbx, b)
		if parent is not None and (parent.name not in names or mapping.get(b.name, b.name).endswith('Hips')):
			bake.append(b)
	world = _rest_world(fbx, bake) if bake else {}
	rows = [REST_COLUMNS]
	for bone in bones:
		parent = _parent_bone(fbx, bone)
		if bone in world:
			s, r, t = world[bone].decompose()
			values, parent = (t[0], t[1], t[2], r[0], r[1], r[2], s[0]), None
		else:
			p = bone.par
			values = (p.tx.val, p.ty.val, p.tz.val, p.rx.val, p.ry.val, p.rz.val, p.sx.val * p.scale.val)
		name = mapping.get(bone.name, bone.name)
		parent_name = mapping.get(parent.name, parent.name) if parent else ''
		rows.append([name, parent_name] + [repr(float(v)) for v in values])
	return rows


def fill_rest(table, fbx, mapping=None):
	table.clear()
	for row in rest_rows(fbx, mapping):
		table.appendRow(row)


def _rel(network, target):
	"""target's path as op() resolves it from a parameter of a node inside `network`."""
	a, b = network.path.strip('/').split('/'), target.path.strip('/').split('/')
	n = 0
	while n < min(len(a), len(b) - 1) and a[n] == b[n]:
		n += 1
	return '../' * (len(a) - n) + '/'.join(b[n:])


# Match Proportions' channels per bone (cpp/Puppet ReshapePlan): a stretched bone's scale, its
# children's pre-transform undoing it, a translated joint's translation.
RESHAPE = {'sx': ('sx', 'sy', 'sz'), 'ptx': ('ptx', 'pty', 'ptz', 'psx', 'psy', 'psz'), 'tx': ('tx', 'ty', 'tz')}


def bind_bones(fbx, rotations, mapping=None):
	"""Every bone's rotation to its channel in `rotations` (by its Mixamo name when mapped), Match
	Proportions' scales, pre-transforms and translations where the solver outputs them, the FBX COMP's
	translate to root_tx/ty/tz. Expressions are relative, so the tox can move."""
	mapping = mapping or {}
	# The import exports the FBX's own animation onto some bones, which would override the binding.
	for chop in fbx.findChildren(type=td.CHOP):
		chop.export = False
	bones = _bones(fbx)
	channels = {c.name for c in rotations.chans()}
	for bone in bones:
		path = _rel(bone.parent(), rotations)
		name = mapping.get(bone.name, bone.name)
		axes = ['rx', 'ry', 'rz']
		for first, group in RESHAPE.items():
			if f'{name}_{first}' in channels:
				axes += group
			else:	# a binding left from an earlier reshape: back to the constant (rest) value
				for axis in group:
					par = bone.par[axis]
					if par.mode == type(par.mode).EXPRESSION and rotations.name in par.expr:
						par.mode = type(par.mode).CONSTANT
		if f'{name}_ptx' in channels:
			bone.par.pxform = True
		for axis in axes:
			_expr(bone.par[axis], f"op('{path}')['{name}_{axis}']")
	for axis in ('tx', 'ty', 'tz'):
		_expr(fbx.par[axis], f"op('{_rel(fbx.parent(), rotations)}')['root_{axis}']")
	fbx.par.sx.mode = type(fbx.par.sx.mode).CONSTANT
	fbx.par.sx = 1
	return bones


def meshes(fbx):
	"""The skinned meshes to render: geometry COMPs holding a deform, at any depth (rigs nest them
	under groups); else the FBX COMP's own geometry children."""
	skinned = [g for g in fbx.findChildren(type=td.geometryCOMP)
		if any('deform' in c.OPType.lower() for c in g.children)]
	return skinned or [c for c in fbx.children if c.OPType == 'geometryCOMP']


def capture_rest(comp, remap=False):
	"""Re-read the character's rest pose (and its bone map) into `rest_pose`, the Puppet CHOP's rig."""
	fbx = comp.op('fbx')
	folded = flatten_armature(fbx) if _is_mixamo(_bones(fbx)) else ''
	mapping, note = mapping_for(fbx, comp.op('mapping'), remap)
	if folded:
		note += f' (armature {folded} folded into the Hips)'
	fill_rest(comp.op('rest_pose'), fbx, mapping)
	return mapping, note


def bind(comp, remap=False):
	fbx, solver, render = comp.op('fbx'), comp.op('solver'), comp.op('render')
	mapping, note = capture_rest(comp, remap)	# from the bones' constant values: before they're bound
	solver.cook(force=True)
	if not solver.numChans:
		_status(comp, f'No body found in that FBX ({note})')
		return
	bones = bind_bones(fbx, comp.op('rotations'), mapping)
	render.par.geometry = ' '.join([fbx.path] + [m.path for m in meshes(fbx)])
	_status(comp, f'{len(bones)} bones bound; {note}')
