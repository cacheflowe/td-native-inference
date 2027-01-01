# GNM Head (Google's Generative Neural Model, v4 head variant) for TouchDesigner: loads the model
# arrays from gnm_head.npz once and lays them out as textures for the GPU deformer
# (tox/components/GNMHead glsl). Nothing here runs per frame.
#
# Vertex v lives at texel (v % GRID, v // GRID) of a GRID x GRID texture. Expression basis k is tile
# (k % TILES_X, k // TILES_X) of the basis atlas, each tile GRID x GRID, xyz in rgb (16-bit float:
# deltas are under 12 mm, fp16 keeps ~10 um there).
#
# The model (gnm/shape/gnm_xnp.py, world-aligned rotations, no deformation rig, v4 pose correctives
# are all zero):
#   bind = T + I.beta + E.expression          joints = J + Q.beta
#   world: W0 = [R0 | J0 + translation], Wj = W_parent(j) . [Rj | Jj - J_parent(j)]
#   posed = sum_j w_j (Rw_j bind + tw_j - Rw_j J_j)
# Units are meters, Y up, the face looks down +Z; joints neck, head, left_eye, right_eye (parents
# -1, 0, 1, 1). Identity: don't clamp beta (see gnm_runtime person files). The 383 expression
# coefficients are GMR's output directly; gnm_expression_mapper_v4 maps them to 68 OpenXR
# blendshapes for other rigs (its 8 eyes_look_* outputs are always 0: gaze comes from the eye joints).
import numpy as np

GRID = 134                     # 134^2 = 17956 >= 17821 vertices
TILES_X = 16384 // GRID        # 122 tiles across a 16K texture
NEIGHBOR_TILES = 8             # 16 incident triangles x 2 other corners / 4 channels
NUM_EXPRESSION = 383
NUM_IDENTITY = 253


_FOUND = {}


def _plugin_folders():
	import glob
	import os
	import td
	try:  # the demo's downloader knows the Documents folder (it can be redirected)
		import model_download
		docs = str(model_download._documents())
	except Exception:
		docs = os.path.expanduser('~/Documents')
	base = os.path.join(docs, 'Derivative', 'Plugins')
	return [os.path.join(td.project.folder, 'Plugins'), base] + sorted(glob.glob(os.path.join(base, '*', '')))


def find(path):
	"""A `models/...` file where the plugins look for theirs: the project's folder, then next to an installed
	plugin. Missing: the path in the project's folder."""
	import os
	try:
		import td
	except ImportError:  # the tests run outside TouchDesigner, from the repo
		return path
	if os.path.isabs(path):
		return path
	near = os.path.join(td.project.folder, path).replace('\\', '/')
	if os.path.exists(near):
		return near
	hit = _FOUND.get(path)
	if hit is None or not os.path.exists(hit):
		hit = next((h for h in (os.path.join(d, path).replace('\\', '/') for d in _plugin_folders()) if os.path.exists(h)), None)
		if hit is None:
			return near
		_FOUND[path] = hit
	return hit


def log(msg):
	print(f'[GNMHead] {msg}')


class GNMHead:
	def __init__(self, path):
		d = np.load(find(path))
		self.T = d['template_vertex_positions'].astype(np.float32)
		self.J = d['template_joint_positions'].astype(np.float32)
		self.I = d['vertex_identity_basis'].astype(np.float32)
		self.Q = d['joint_identity_basis'].astype(np.float32)
		self.E = d['expression_basis'].astype(np.float32)
		self.W = d['skinning_weights'].astype(np.float32)
		self.parents = [int(p) for p in d['joint_parent_indices']]
		self.tris = d['triangles'].astype(np.int64)
		self.tri_uvs = d['triangle_uvs'].astype(np.float32)
		self.joint_names = [str(n) for n in d['joint_names']]
		self.expression_names = [str(n) for n in d['expression_names']]
		self.identity_names = [str(n) for n in d['identity_names']]
		self.V = self.T.shape[0]
		self.groups = dict(zip((str(n) for n in d['vertex_group_names']), d['vertex_groups']))  # name -> (V,) weight
		pc = d['pose_correctives_regressor']
		if np.abs(pc).max() > 0:
			log('warning: this model has pose correctives; the deformer ignores them')

	# ---- per-vertex grid helpers

	def to_grid(self, a, channels=4, dtype=np.float32):
		"""(V, c) -> (GRID, GRID, channels); row 0 holds vertices 0..GRID-1. TD's numpy rows start at
		the bottom, so texel (x, y) in GLSL is vertex y * GRID + x."""
		out = np.zeros((GRID * GRID, channels), dtype)
		out[:self.V, :a.shape[1]] = a
		return out.reshape(GRID, GRID, channels)

	# ---- identity (once per capture / slider change)

	def bake(self, beta=None):
		"""Bind-pose vertices and joints for identity beta (zeros = the template)."""
		if beta is None or not np.any(beta):
			return self.T.copy(), self.J.copy()
		beta = np.asarray(beta, np.float32)
		vb = self.T + np.tensordot(beta, self.I, axes=1)
		jb = self.J + np.tensordot(beta, self.Q, axes=1)
		return vb, jb

	# ---- textures (once at load)

	def basis_atlas(self):
		"""(rows * GRID, TILES_X * GRID, 4) float16 atlas of the expression basis."""
		rows = -(-NUM_EXPRESSION // TILES_X)
		atlas = np.zeros((rows * GRID, TILES_X * GRID, 4), np.float16)
		for k in range(NUM_EXPRESSION):
			tx, ty = k % TILES_X, k // TILES_X
			atlas[ty * GRID:(ty + 1) * GRID, tx * GRID:(tx + 1) * GRID] = self.to_grid(self.E[k], 4, np.float16)
		return atlas

	def skin_texture(self):
		return self.to_grid(self.W.T, 4)

	def neighbor_atlas(self):
		"""For the normals pass: per vertex, the other two corners of each incident triangle (in
		winding order), as float indices, -1 = unused. NEIGHBOR_TILES tiles side by side, 2 triangles
		per texel."""
		slots = np.full((self.V, NEIGHBOR_TILES * 4), -1.0, np.float32)
		count = np.zeros(self.V, np.int64)
		for a, b, c in self.tris:
			for v, p, q in ((a, b, c), (b, c, a), (c, a, b)):
				n = count[v]
				if n < NEIGHBOR_TILES * 2:
					slots[v, 2 * n:2 * n + 2] = (p, q)
				count[v] += 1
		if count.max() > NEIGHBOR_TILES * 2:
			log(f'warning: valence {count.max()} > {NEIGHBOR_TILES * 2}; extra triangles skipped')
		tiles = [self.to_grid(slots[:, 4 * t:4 * t + 4], 4) for t in range(NEIGHBOR_TILES)]
		tiles = [np.where(np.arange(GRID * GRID).reshape(GRID, GRID, 1) < self.V, t, -1.0) for t in tiles]
		return np.concatenate(tiles, axis=1)

	# ---- reference forward (tests)

	def forward(self, beta, expression, rotmats, translation):
		"""GNM's own posing (checked against gnm.shape.gnm_numpy to 1.2e-7 m). With GMR's rotmats and
		translation the result is in OpenCV camera space (y down, z forward: GMR's neck rotation
		carries that flip); TD's GL frame is diag(1, -1, -1) of it. The deform GLSL applies the flip."""
		vb, jb = self.bake(beta)
		bind = vb + np.tensordot(np.asarray(expression, np.float32), self.E, axes=1)
		R = np.asarray(rotmats, np.float32).reshape(4, 3, 3)
		world = []
		for j, p in enumerate(self.parents):
			local = np.eye(4, dtype=np.float32)
			local[:3, :3] = R[j]
			local[:3, 3] = jb[j] + translation if p < 0 else jb[j] - jb[p]
			world.append(local if p < 0 else world[p] @ local)
		out = np.zeros_like(bind)
		for j, M in enumerate(world):
			out += self.W[j][:, None] * (bind @ M[:3, :3].T + M[:3, 3] - M[:3, :3] @ jb[j])
		return out

	def write_obj(self, path):
		"""The static render mesh: template positions, and uv = this vertex's texel center in the
		GRID x GRID textures (the GLSL MAT fetches its deformed position with it). The real UVs are in
		triangle_uvs, per corner; they'd go to a second uv set later."""
		with open(path, 'w') as f:
			f.write('# GNM Head v4 template; vt = deformer texel per vertex\n')
			for p in self.T:
				f.write(f'v {p[0]:.7f} {p[1]:.7f} {p[2]:.7f}\n')
			for v in range(self.V):
				f.write(f'vt {(v % GRID + 0.5) / GRID:.7f} {(v // GRID + 0.5) / GRID:.7f}\n')
			for a, b, c in self.tris + 1:
				f.write(f'f {a}/{a} {b}/{b} {c}/{c}\n')

	def write_uv_obj(self, path):
		"""The skin alone, for layers drawn on the face: P.xy = the painted UVs, so vertices on a UV seam are
		split, and uv = the vertex's texel in the GRID x GRID textures, which is where it gets its position."""
		m = (self.groups['skin'][self.tris] > 0.5).all(1)
		tris, uvs = self.tris[m], self.tri_uvs[m]
		key = np.concatenate([tris.reshape(-1, 1), np.round(uvs.reshape(-1, 2) * 65536)], 1).astype(np.int64)
		u, inv = np.unique(key, axis=0, return_inverse=True)
		with open(path, 'w') as f:
			f.write('# GNM Head v4 skin; v = painted UV, vt = deformer texel per vertex\n')
			for v, a, b in u:
				f.write(f'v {a / 65536:.6f} {b / 65536:.6f} 0\n')
			for v, a, b in u:
				f.write(f'vt {(v % GRID + 0.5) / GRID:.7f} {(v // GRID + 0.5) / GRID:.7f}\n')
			for a, b, c in inv.reshape(-1, 3) + 1:
				f.write(f'f {a}/{a} {b}/{b} {c}/{c}\n')
