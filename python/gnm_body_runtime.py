"""Runtime of GNMBodyPuppet (its `component` DAT): the body's shape, the numbers its deformer needs for each pose,
and the textures cooked once. The model itself is gnm_body.py; the solver is the Puppet CHOP. Building and exporting
live in gnm_body_builder.py.

Nothing goes into the COMP's storage: a saved tox would carry the model's arrays.
"""
import math
import os

import numpy as np

import gnm_body
import gnm_body_wear_runtime as worn
import gnm_head

FIXES = ('Uprightfix', 'Clavicle', 'Headpitch')
SHAPE_PARS = ('Height', 'Weight', 'Build')
_state = {}  # COMP id -> what it holds


class State:
	def __init__(self, folder):
		self.body = gnm_body.GNMBody(folder)
		self.weights = np.zeros(gnm_body.SHAPES)
		self.gaze = np.zeros((2, 2))
		self.time = None
		self.columns = {}
		self.names = ()
		self.posed = None  # the last pose's matrices
		self.shape(None)

	def shape(self, beta):
		vertices, joints = self.body.bake(self.body.identity() if beta is None else beta)
		self.vertices = vertices
		self.body.set_joints(joints)


def folder():
	return os.path.dirname(gnm_head.find(f'{gnm_body.FOLDER}/{gnm_body.FILES[0]}'))


def missing():
	return [f for f in gnm_body.FILES if not os.path.exists(os.path.join(folder(), f))]


def state(comp):
	s = _state.get(comp.id)
	if s is None and not missing():
		s = _state[comp.id] = State(folder())
		set_shape(comp, s)
	return s


def mesh_file():
	"""The drawn mesh, written next to the model the first time (or into the project's folder, if that's read-only)."""
	if missing():
		return ''
	name = f'gnm_body_mesh_{gnm_body.GRID}.obj'
	near = os.path.join(folder(), name)
	if not os.path.exists(near):
		part = f'{near}.{os.getpid()}'
		gnm_body.GNMBody(folder()).write_obj(part)
		os.replace(part, near)
	return near.replace('\\', '/')


# ---------------------------------------------------------------- the status card (wrapper_builder._build_status_card)

def card_state(comp):
	return int(comp.par.Downloadview.eval())


def card_text(comp):
	return comp.par.Modelstatus.eval()


# ---------------------------------------------------------------- the shape

def set_shape(comp, s):
	p = comp.par
	s.shape(s.body.identity(height=p.Height.eval(), weight=p.Weight.eval(), build=p.Build.eval()))
	table = comp.op('rest_pose')
	table.clear()
	for row in s.body.rest_rows():
		table.appendRow(row)


def load(comp):
	"""On creation, project open and Reload."""
	_state.pop(comp.id, None)
	worn.forget(comp)
	gone = missing()
	if gone:
		comp.par.Status = f'Model files missing in {gnm_body.FOLDER}: {", ".join(gone)}'
		return
	solver = comp.op('solver')
	for name in FIXES:  # set here, not when built: a Puppet CHOP older than these parameters still works
		p = getattr(solver.par, name, None)
		if p is not None and not p.expr:
			p.expr = f'parent().par.{name}'
	state(comp)
	comp.op('body/mesh').par.file = mesh_file()
	worn.changed(comp, os.path.dirname(mesh_file()))
	refresh(comp)
	comp.par.Status = 'Ready'


def refresh(comp):
	# `pose` too: cooked without a model it read nothing, so nothing would ever cook it again.
	for name in ('bind', 'skin_index', 'skin_weight', 'shapes', 'neighbors', 'surface', 'pose'):
		comp.op(name).cook(force=True)


def shape_changed(comp):
	s = _state.get(comp.id)
	if s is not None:
		set_shape(comp, s)
		comp.op('bind').cook(force=True)
		worn.forget(comp, all=False)
		worn.changed(comp, os.path.dirname(mesh_file()))


def wear_changed(comp):
	if state(comp) is not None:
		worn.changed(comp, os.path.dirname(mesh_file()))


def cook_wear_texture(scriptOp, comp):
	s = state(comp)
	if s is not None:
		worn.cook_texture(scriptOp, comp, s)


def cook_wear(scriptOp, comp):
	s = _state.get(comp.id)
	comp.op('pose').numSamples  # the pose comes first
	worn.cook(scriptOp, comp, s, comp.op('in_tracks').numRows > 1)


# ---------------------------------------------------------------- textures (once, and `bind` per shape)

def cook_texture(scriptOp, comp):
	s = state(comp)
	if s is None:
		return
	b, name = s.body, scriptOp.name
	if name == 'bind':
		data = b.to_grid(s.vertices)
	elif name == 'skin_index':
		data = b.to_grid(b.skin_index)
	elif name == 'skin_weight':
		data = b.to_grid(b.skin_weight)
	elif name == 'shapes':
		data = b.shape_atlas()
	elif name == 'neighbors':
		data = b.neighbor_atlas()
	else:  # what each vertex is made of: bare skin or suit, and its material
		data = b.to_grid(np.stack([b.bare_mask(), b.part_index()], 1))
	scriptOp.copyNumpyArray(data)


# ---------------------------------------------------------------- the pose (every solve)

def scores(s, *tables):
	"""MediaPipe's blendshape scores from the first tracks table that has them, first person."""
	for t in tables:
		if t is None or t.numRows < 2:
			continue
		at = s.columns.get(t.name)
		# a Holistic table has 2,500 columns: look the names up once
		if at is None or at[0] != t.numCols or (at[1] and t[0, at[1]['jawOpen']] != 'jawOpen'):
			head = {c.val: i for i, c in enumerate(t.row(0))}
			at = s.columns[t.name] = (t.numCols, {n: head[n] for n in gnm_body.ARKIT if n in head} if 'jawOpen' in head else {})
		if at[1]:
			return {n: float(t[1, i].val or 0) for n, i in at[1].items()}
	return {}


def cook_pose(scriptOp, comp):
	"""One channel: 88 bones x 12 (row-major 3x4), then the 68 face shape weights."""
	scriptOp.clear()
	out = np.zeros(gnm_body.BONES * 12 + gnm_body.SHAPES, np.float32)
	s = state(comp)
	if s is not None:
		p = comp.par
		rotations = comp.op('rotations')
		center = p.Placement.eval() == 'center'
		found = scores(s, comp.op('in_face'), comp.op('in_tracks'))
		weights, gaze = gnm_body.face_weights(found, s.body.shape_names, center and p.Mirror.eval(), p.Expression.eval())
		now = comp.time.seconds
		step = 1.0 if s.time is None or not 0 <= now - s.time < 0.5 else 1 - math.exp(-(now - s.time) / max(1e-4, p.Facesmoothing.eval()))
		s.time = now
		s.weights += (weights - s.weights) * step
		s.gaze += (np.array(gaze) * p.Gaze.eval() - s.gaze) * step
		n = rotations.numChans
		if n != len(s.names) or (n and rotations[n - 1].name != s.names[-1]):
			s.names = tuple(c.name for c in rotations.chans())
		m = s.body.matrices(s.names, rotations.numpyArray()[:, 0] if n else [], s.gaze)
		if center:  # nothing places it: stand it on the floor
			m[:, 1, 3] -= s.body.sole_height(m)
		s.posed = m
		out[:gnm_body.BONES * 12] = m.reshape(-1)
		out[gnm_body.BONES * 12:] = s.weights
	scriptOp.numSamples = len(out)
	scriptOp.appendChan('pose')
	scriptOp['pose'].copyNumpyArray(out)
