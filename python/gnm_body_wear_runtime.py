"""The add-ons' numbers for each frame (GNMBodyPuppet's `wear` CHOP) and their textures, cooked once per body shape.
The geometry is gnm_body_wear.py, the network gnm_body_wear_builder.py. gnm_body_runtime.py hands its cooks over."""
import math
import os

import numpy as np

import gnm_body_wear as wear

PALETTES = {
	'blossom': ((1.0, 0.31, 0.53), (1.0, 0.82, 0.25), (0.24, 0.54, 0.28)),
	'ice': ((0.56, 0.91, 1.0), (0.66, 0.55, 1.0), (0.36, 0.56, 0.84)),
	'acid': ((0.85, 1.0, 0.18), (1.0, 0.24, 0.94), (0.12, 0.68, 0.42)),
	'chrome': ((0.91, 0.92, 0.93), (1.0, 1.0, 1.0), (0.55, 0.56, 0.6)),
}
OWN = {'flowers': 'blossom', 'crystals': 'ice', 'tendrils': 'chrome'}
PER_AREA = {'flowers': 0.24, 'crystals': 0.45, 'tendrils': 0.22}  # share of PLANTS at density 1
SIZE = {'flowers': 0.055, 'crystals': 0.11, 'tendrils': 0.19}  # m
WATCH = ('spine_3', 'left_hand', 'right_hand', 'head')
BAND_PARS = ('Route', 'Turns', 'Bandwidth', 'Bandgap')
_state = {}


class Worn:
	def __init__(self):
		self.time = None
		self.shown = self.grown = self.scroll = self.speed = self.still = 0.0
		self.at = None
		self.wind = np.zeros(3)
		self.spots = self.normals = self.band_key = self.band = None


def _get(comp):
	return _state.setdefault(comp.id, Worn())


def forget(comp, all=True):
	"""The body changed shape (or the model was reloaded)."""
	if all:
		_state.pop(comp.id, None)
	elif comp.id in _state:
		_get(comp).normals = _get(comp).band_key = None


def mesh(folder, name):
	"""A mesh file next to the model, written the first time."""
	path = os.path.join(folder, f'gnm_body_wear_{name}.obj')
	if not os.path.exists(path):
		part = f'{path}.{os.getpid()}'
		with open(part, 'w') as f:
			f.write(wear.band_obj() if name == 'band' else wear.plant_obj(name))
		os.replace(part, path)
	return path.replace('\\', '/')


def meshes(comp, folder):
	comp.op('band_geo/mesh').par.file = mesh(folder, 'band')
	comp.op('growth_geo/mesh').par.file = mesh(folder, comp.par.Kind.eval())


def changed(comp, folder):
	"""A parameter that picks a mesh or a texture changed."""
	meshes(comp, folder)
	for name in ('band_rest', 'plant_where', 'plant_how'):
		comp.op(name).cook(force=True)
	fit_text(comp)


def fit_text(comp):
	"""The text's texture is as wide as its words."""
	text = comp.op('band_text')
	text.par.resolutionw = int(min(8192, max(64, text.evalTextSize(text.par.text.eval())[0])))


def cook_texture(scriptOp, comp, s):
	w, p = _get(comp), comp.par
	if scriptOp.name == 'band_rest':
		if not p.Band.eval():
			return
		if w.normals is None:
			w.normals = wear.normals(s.vertices, s.body.triangles)
		key = tuple(p[n].eval() for n in BAND_PARS)
		if key != w.band_key:
			w.band = wear.band_texture(wear.band_path(s.body, s.vertices, s.body.rest, *key, skin_normals=w.normals))
			w.band_key = key
		scriptOp.copyNumpyArray(w.band)
		return
	if not p.Growth.eval():
		return
	if w.spots is None:
		w.spots = wear.plant_spots(s.body)
	where, how = wear.plant_textures(s.body, w.spots, s.vertices, s.body.rest, p.Origin.eval())
	scriptOp.copyNumpyArray(where if scriptOp.name == 'plant_where' else how)


def cook(scriptOp, comp, s, present):
	"""Channels for the add-ons' shaders. s: the body's state (its last pose), present: someone is tracked."""
	w, p = _get(comp), comp.par
	now = scriptOp.inputs[0]['time'].eval() if scriptOp.inputs else 0.0
	dt = 0.0 if w.time is None or not now else min(0.1, max(0.0, now - w.time))
	w.time = now

	moved = np.zeros(3)
	if s is not None and s.posed is not None:  # how fast the body moves, and the wind that makes
		names = s.body.manifest['rig']['names']
		at = np.array([s.posed[names.index(n)] @ (*s.body.rest[s.body.at[n]], 1.0) for n in WATCH])
		if w.at is not None and dt > 0:
			step = at - w.at
			if np.abs(step).max() < 0.5:
				w.speed += (np.linalg.norm(step, axis=1).max() / dt - w.speed) * (1 - math.exp(-dt * 4))
				moved = -step[0] / dt
		w.at = at
	moved *= min(1.0, 2.0 / max(1e-6, float(np.linalg.norm(moved))))
	w.wind += (moved - w.wind) * (1 - math.exp(-dt * 5))
	w.still = w.still + dt if w.speed < 0.25 else 0.0 if w.speed > 0.6 else w.still

	band, growth = p.Band.eval() and present, p.Growth.eval() and present
	w.shown = min(1.0, w.shown + dt / 1.6) if band else max(0.0, w.shown - dt / 0.5)
	waits = p.When.eval() == 'still'
	goal = p.Coverage.eval() if growth else 0.0
	if growth and (not waits or w.still > 0.4) and w.grown < goal:
		w.grown = min(goal, w.grown + dt / max(0.1, p.Seconds.eval()))
	elif w.grown > goal or not growth:
		w.grown = max(goal, w.grown - dt / 1.2)
	elif waits and w.speed > 0.6:
		w.grown = max(0.0, w.grown - dt / 2.0)

	kind = p.Kind.eval()
	text = comp.op('band_text')
	w.scroll = (w.scroll + p.Bandscroll.eval() * dt / max(0.01, p.Bandwidth.eval()) * text.height / max(1, text.width)) % 1.0
	loose = p.Bandfloat.eval()
	palette = p.Palette.eval()
	palette = OWN[kind] if palette == 'own' else palette
	ends = 0.0 if w.band is None else w.shown * w.shown * (3 - 2 * w.shown) * 1.001
	out = {'time': now % 3600, 'active': float(w.shown > 0 or w.grown > 0), 'shown': ends, 'scroll': w.scroll,
		'chase': 1 - math.exp(-dt * 12 / loose ** 1.5) if loose > 0 and dt > 0 else 1.0, 'grown': w.grown,
		'plants': round(wear.PLANTS * PER_AREA[kind] * p.Density.eval()), 'size': p.Growthsize.eval() * SIZE[kind],
		'solid': float(kind == 'crystals'), 'metal': float(palette == 'chrome'), 'speed': w.speed}
	out.update(zip(('windx', 'windy', 'windz'), w.wind * 0.12))
	for i, color in enumerate(PALETTES[palette]):
		out.update(zip((f'c{i}r', f'c{i}g', f'c{i}b'), color))
	scriptOp.clear()
	scriptOp.numSamples = 1
	for name, value in out.items():
		scriptOp.appendChan(name)[0] = float(value)
