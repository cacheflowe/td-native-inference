# Converts Google's GNM v4 prediction models (TFLite) to ONNX for OnnxTOP / TensorRT and the browser
# puppet (r3f-examples), and copies the GNM Head model data next to them: GMR, the head tracker
# (~1.9 GB, two signatures), and GLR-Small, the 729-point landmark model (33 MB). Run outside
# TouchDesigner (GMR's conversion peaks around 15 GB of RAM), in a Python 3.12 venv:
#
#   uv venv --python 3.12 build/gnm/.venv
#   uv pip install --python build/gnm/.venv tensorflow tf2onnx==1.17.0 onnx onnxruntime opencv-python google-gnm
#   build/gnm/.venv/Scripts/python scripts/gnm/convert_models.py [plain|cam|glr ...]
#
# Writes to models/onnx/gnm/:
#   gmr_head_v4_0.onnx          signature `inference`: color_image only
#   gmr_head_cam_v4_0.onnx      signature `inference_with_camera_to_image`: + camera_to_image
#   gmr_head_v4_0.metadata.json the model's metadata (ROI framing, output keys)
#   glr_head_small_v4_0.onnx    GLR-Small landmarks (+ .metadata.json: landmark_indices, connectivity)
#   gnm_head.npz                the GNM Head v4 model arrays (python/gnm_head.py reads it)
#
# ---- The model (from the TFLite file and gnm/prediction in github.com/google/GNM)
# GMR = "GNM Mesh Regressor", a ViT-Large (24 blocks, 1024 wide, 18x18 patches of 14 px + 2 tokens),
# ~1.87 GB fp32. Shipped only as TFLite (Hugging Face google/gmr-v4, Kaggle google/gmr-v4); no JAX /
# SavedModel / ONNX. Ops: plain FC / BATCH_MATMUL / SOFTMAX / GELU / MEAN / RSQRT, no custom ops.
#   input  color_image      [1, 252, 252, 3] uint8 RGB, NHWC (OnnxTOP: Input Normalize = byte)
#   input  camera_to_image  [1, 3, 3] float32, the cam signature only (see below)
#   output expression       [1, 383]   GNM expression coefficients (100 left eye, 100 right eye,
#                                      150 lower face, 32 tongue, 1 pupil)
#   output rotmats          [1, 4, 3, 3] joint rotation matrices, row-major: neck, head, left eye,
#                                      right eye. World-aligned (GNM's rotation_frame), and the neck
#                                      is in OpenCV CAMERA space (x right, y down, z forward): at
#                                      rest facing the camera it is ~diag(1, -1, -1). The deformer
#                                      maps to TD's GL frame with F = diag(1, -1, -1).
#   output translation      [1, 3]     root (neck) translation in that camera space, meters
#   output identity         [1, 253]   per-frame identity guess (170 head, 80 teeth, 3 eyeballs)
# OnnxTOP's Landmark Crops mode writes the outputs to the Info DAT in ONNX output order, which is
# expression, rotmats, translation, identity (675 values; python/gnm_runtime.py SLICES).
#
# ROI (metadata roi_info, GMRModel.roi_from_box -> ROI.from_box, FIT_ASPECT_RATIO): take the face
# box, square it to its longer side in pixels around its center, expand by 0.2 (x1.2), pad outside
# the image by replicating edge pixels (padding_mode replicate). The box is meant to be a tight
# face-landmark box (GNM's own detector runs its 1.6 GB landmark model; we use MediaPipe Face).
#
# Camera: `inference` assumes a fixed crop camera. `inference_with_camera_to_image` takes the
# intrinsics in crop pixels: K_crop = source_to_roi @ K, with GNM's default K for a W x H image of
# focal = hypot(W, H) / (2 tan(30 deg)) (60 deg diagonal FOV), principal point (W/2, H/2)
# (camera.PinholeIntrinsics.from_image_sizes / .crop). It changes every output, identity by up to
# ~6 and expression by ~0.6, not just translation: perspective is how the network separates face
# shape from distance. Translation then lands in the real camera's space (what an overlay needs).
#
# GLR-Small (model card gnm/prediction/models/cards/glr_head_v4_0.md): input image [1, 448, 448, 3]
# uint8 RGB; outputs landmarks_pixel [1, 729, 2] (ROI pixels: 663 face + 66 tongue) and
# landmarks_variances [1, 729, 1] (px^2). metadata landmark_indices = the 729 GNM v4 vertex ids.
# ROI: expansion 0.2, CONSTANT (black) padding, unlike GMR's replicate. Tracking (Google's
# predictors/landmarks.py): the next ROI is the box of the previous frame's confident landmarks
# (roi_from_points, weights = 1 / variance); occluded points (tongue, under the jaw) come back with
# high variance. Same GELU / LayerNorm fixes as GMR; names kept as Google's.
#
# ---- Conversion fixes
# tf2onnx 1.17 needs these, applied here to the installed package (idempotent, pin 1.17.0):
#  1. Large-model TFLite files keep weights after the flatbuffer (Buffer.offset/size); tf2onnx read
#     them as empty buffers.
#  2. A FULLY_CONNECTED with keep_num_dims=0 on a rank-3 input lost its bias input (the heads'
#     final layer: expression / identity were off by up to 0.55, rotations still matched).
#  3. A RESHAPE whose shape comes from a tensor of unknown rank crashed.
#  4. Main-graph choice: tf2onnx always converts subgraph 0; env TF2ONNX_TFLITE_MAIN=<index> picks
#     another signature's subgraph (1 = inference_with_camera_to_image).
# TFL_GELU (approximate=True) is left untranslated by tf2onnx; it's rewritten to the tanh form, which
# TensorRT fuses.
# FP16: the graph's LayerNorms compute var = mean(x*x) - mean(x)^2 with |x| up to ~325, so x*x
# overflows half precision and TensorRT FP16 output was garbage (fp32 was fine). scale_layernorms
# feeds each LN x / 16 with eps / 256 (LN is scale invariant), so FP16 is safe.
#
# Debugging tip: tf2onnx names ONNX tensors after TFLite tensors, but a decomposed op's name lands
# on its first piece (RSQRT -> Sqrt, FC -> MatMul before the bias Add), so compare only one-to-one
# ops (ADD, MUL, SOFTMAX, ...) when bisecting against TFLite (experimental_preserve_all_tensors).
#
# Results (RTX 4090 Laptop, TD's ORT 1.23 + TensorRT): parity vs TFLite fp32 ~3e-5. TRT FP16 vs
# fp32 on face.jpg: rotations within 0.006 (~0.35 deg), translation 0.4 mm, expression rms 0.025
# (signal rms 0.85). Inference ~9 ms; engine ~940 MB, first build ~70-100 s (onnxtop_tool), cached in
# trt_cache/. CPU ORT: ~3.9 s.
import json, os, re, shutil, subprocess, sys, urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'build' / 'gnm'
OUT = ROOT / 'models' / 'onnx' / 'gnm'
GMR_URL = 'https://huggingface.co/google/gmr-v4/resolve/main/v4_0/tflite/gmr_head'
GLR_URL = 'https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_small'
# key: (download url, work folder, TFLite subgraph or None, signature, output file, metadata name, rename to GMR's names)
MODELS = {
	'plain': (GMR_URL, 'gmr', 0, 'inference', 'gmr_head_v4_0.onnx', 'gmr_head_v4_0.metadata.json', True),
	'cam': (GMR_URL, 'gmr', 1, 'inference_with_camera_to_image', 'gmr_head_cam_v4_0.onnx', 'gmr_head_v4_0.metadata.json', True),
	'glr': (GLR_URL, 'glr_small', None, 'serving_default', 'glr_head_small_v4_0.onnx', 'glr_head_small_v4_0.metadata.json', False),
}


def log(msg):
	print(f'[GNM] {msg}', flush=True)


def download(url, folder):
	dst = WORK / folder
	dst.mkdir(parents=True, exist_ok=True)
	for name in ('metadata.json', 'model.tflite'):
		f = dst / name
		if not f.exists():
			log(f'downloading {folder}/{name}')
			urllib.request.urlretrieve(f'{url}/{name}', f)
	return dst / 'model.tflite', dst / 'metadata.json'


def patch_tf2onnx():
	import tf2onnx
	pkg = Path(tf2onnx.__file__).parent
	patches = [
		(pkg / 'tflite_utils.py',
			"""        if not buf.DataIsNone() and tensor.Buffer() > 0:
            # For const values we use TF to decode the binary data from the buffer
            t = tensor_pb2.TensorProto()
            t.tensor_content = buf.DataAsNumpy().tobytes()""",
			"""        _off = buf.Offset() if hasattr(buf, 'Offset') else 0
        if tensor.Buffer() > 0 and (not buf.DataIsNone() or _off > 1):
            # For const values we use TF to decode the binary data from the buffer
            t = tensor_pb2.TensorProto()
            if _off > 1:  # large-model layout: data after the flatbuffer, by absolute offset
                t.tensor_content = bytes(model._tab.Bytes[_off:_off + buf.Size()])
            else:
                t.tensor_content = buf.DataAsNumpy().tobytes()"""),
		(pkg / 'tflite_handlers' / 'tfl_math.py',
			'            ctx.replace_inputs(node, [reshape_node.output[0], node.input[1]])',
			'            ctx.replace_inputs(node, [reshape_node.output[0]] + node.input[1:])  # keep the bias'),
		(pkg / 'tflite_handlers' / 'tfl_tensor.py',
			'        if len(node.input) == 1 or ctx.get_rank(node.input[1]) != 1:',
			'        if len(node.input) == 1 or ctx.get_rank(node.input[1]) not in (1, None) or (ctx.get_rank(node.input[1]) is None and node.get_attr_value("new_shape") is not None):'),
		(pkg / 'tflite_utils.py',
			'''    ordered = utils.topological_sort(dependencies)

    return [idx_to_graph[i] for i in ordered]''',
			'''    ordered = utils.topological_sort(dependencies)
    import os
    if os.environ.get('TF2ONNX_TFLITE_MAIN'):  # pick another signature's subgraph as the main graph
        return [idx_to_graph[int(os.environ['TF2ONNX_TFLITE_MAIN'])]]

    return [idx_to_graph[i] for i in ordered]'''),
	]
	for path, old, new in patches:
		s = path.read_text()
		if new in s:
			continue
		if old not in s:
			sys.exit(f'[GNM] tf2onnx patch target not found in {path} (pin tf2onnx==1.17.0)')
		path.write_text(s.replace(old, new))
		log(f'patched {path.name}')


def fix_graph(src, dst, rename=True):
	import onnx
	from onnx import helper, numpy_helper
	m = onnx.load(str(src))
	g = m.graph
	def const(name, v):
		g.initializer.append(numpy_helper.from_array(np.array(v, np.float32), name))
		return name
	half, one = const('gelu_half', 0.5), const('gelu_one', 1.0)
	k0, k1, rs2 = const('gelu_k0', np.sqrt(2 / np.pi)), const('gelu_k1', 0.044715), const('gelu_rsqrt2', 1 / np.sqrt(2))
	nodes, n = [], 0
	for nd in g.node:
		if nd.op_type != 'TFL_GELU':
			nodes.append(nd)
			continue
		approx = bool({a.name: helper.get_attribute_value(a) for a in nd.attribute}.get('approximate', 0))
		x, y, p = nd.input[0], nd.output[0], f'gelu{n}_'
		n += 1
		if approx:
			nodes += [helper.make_node('Mul', [x, x], [p + 'x2']), helper.make_node('Mul', [p + 'x2', x], [p + 'x3']),
				helper.make_node('Mul', [p + 'x3', k1], [p + 'a']), helper.make_node('Add', [x, p + 'a'], [p + 'b']),
				helper.make_node('Mul', [p + 'b', k0], [p + 'c']), helper.make_node('Tanh', [p + 'c'], [p + 'e'])]
		else:
			nodes += [helper.make_node('Mul', [x, rs2], [p + 'c']), helper.make_node('Erf', [p + 'c'], [p + 'e'])]
		nodes += [helper.make_node('Add', [p + 'e', one], [p + 'f']), helper.make_node('Mul', [x, p + 'f'], [p + 'g']),
			helper.make_node('Mul', [p + 'g', half], [y])]
	del g.node[:]
	g.node.extend(nodes)
	# GMR's readable names: color_image (+ camera_to_image) in; expression, identity, rotmats, translation out
	ren = {} if not rename else {i.name: ('color_image' if i.name.split(':')[0].endswith('color_image') else 'camera_to_image') for i in g.input}
	for o in (g.output if rename else []):
		d = [x.dim_value for x in o.type.tensor_type.shape.dim]
		ren[o.name] = 'rotmats' if len(d) == 4 else {383: 'expression', 253: 'identity', 3: 'translation'}[d[-1]]
	for nd in g.node:
		nd.input[:] = [ren.get(i, i) for i in nd.input]
		nd.output[:] = [ren.get(o, o) for o in nd.output]
	for v in list(g.input) + list(g.output):
		v.name = ren.get(v.name, v.name)
	used = {i for nd in g.node for i in nd.input}
	keep = [i for i in g.initializer if i.name in used]
	del g.initializer[:]
	g.initializer.extend(keep)
	if os.environ.get('GNM_NO_LN_SCALE') != '1':
		scale_layernorms(g)
	onnx.save(m, str(dst))
	log(f'GELU nodes rewritten: {n}; outputs {[o.name for o in g.output]}')


def scale_layernorms(g, scale=16.0):
	"""FP16-safe LayerNorms. The graph computes var = mean(x*x) - mean(x)^2 with |x| up to ~325, so
	x*x overflows half precision (65504) in TensorRT FP16 and every output was garbage. LN is
	invariant to scaling its input when eps scales by s^2: feed each LN x / 16, divide its eps by 256.
	Other consumers of x (the residual Add, GLR's Concat) keep the unscaled x; parity checks it."""
	import collections
	from onnx import helper, numpy_helper
	inits = {i.name: i for i in g.initializer}
	cons = collections.defaultdict(list)
	for nd in g.node:
		for i in nd.input:
			cons[i].append(nd)
	g.initializer.append(numpy_helper.from_array(np.array(1 / scale, np.float32), 'ln_inv_scale'))
	insert, count = {}, 0
	for sq in [nd for nd in g.node if nd.op_type == 'Mul' and nd.input[0] == nd.input[1]]:
		means = [c for c in cons[sq.output[0]] if c.op_type in ('GlobalAveragePool', 'ReduceMean')]
		if not means:
			continue
		x, xs = sq.input[0], f'{sq.input[0]}__ln_scaled{count}'
		# Only the norm's own uses of x: the square, the mean, x - mean, and x * rsqrt (RMS-style). Anything
		# else (the residual Add, a Concat in GLR) must keep the unscaled x.
		targets = [c for c in cons[x] if c.op_type in ('Mul', 'Sub', 'GlobalAveragePool', 'ReduceMean')]
		for c in targets:
			c.input[:] = [xs if i == x else i for i in c.input]
		insert[id(targets[0])] = helper.make_node('Mul', [x, 'ln_inv_scale'], [xs], name=f'ln_scale{count}')
		t, eps_add = means[0].output[0], None  # mean(x*x) -> [Squeeze] -> Sub -> Relu -> Add(eps)
		for _ in range(6):
			if not cons[t]:
				break
			nd = cons[t][0]
			if nd.op_type == 'Add' and any(i in inits for i in nd.input):
				eps_add = nd
				break
			t = nd.output[0]
		if eps_add is None:
			sys.exit(f'[GNM] LayerNorm {count}: eps not found')
		ei = [i for i in eps_add.input if i in inits][0]
		eps = numpy_helper.to_array(inits[ei]).astype(np.float32)
		g.initializer.append(numpy_helper.from_array(eps / scale ** 2, f'ln_eps{count}'))
		eps_add.input[:] = [f'ln_eps{count}' if i == ei else i for i in eps_add.input]
		count += 1
	nodes = []
	for nd in g.node:
		if id(nd) in insert:
			nodes.append(insert[id(nd)])
		nodes.append(nd)
	del g.node[:]
	g.node.extend(nodes)
	log(f'LayerNorms scaled for FP16: {count}')


def parity(tflite, onnx_path, signature):
	import cv2, tensorflow as tf, onnxruntime as ort
	img = cv2.imread(str(ROOT / 'docs' / 'images' / 'sources' / 'face.jpg'))
	x, y, w, h = 280, 60, 244, 290  # face box in face.jpg
	cx, cy, s = x + w / 2, y + h / 2, max(w, h) * 1.2  # roi_from_box: square, expand 0.2
	n = 448 if signature == 'serving_default' else 252
	M = np.float32([[n / s, 0, n / 2 - cx * n / s], [0, n / s, n / 2 - cy * n / s]])
	border = cv2.BORDER_CONSTANT if n == 448 else cv2.BORDER_REPLICATE
	crop = cv2.warpAffine(img, M, (n, n), flags=cv2.INTER_LINEAR, borderMode=border)
	rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)[None]
	it = tf.lite.Interpreter(model_path=str(tflite),
		experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
	if signature == 'serving_default':  # GLR: Google's names on both sides
		ref = it.get_signature_runner(signature)(image=rgb)
		sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
		got = sess.run(None, {sess.get_inputs()[0].name: rgb})
		errs = {}
		for o, v in zip(sess.get_outputs(), got):
			k = 'landmarks_variances' if v.shape[-1] == 1 else 'landmarks_pixel'
			errs[k] = float(np.abs(v - ref[k]).max())
		log(f'parity ({signature}) max abs diff {errs} (inputs {[i.name for i in sess.get_inputs()]}, outputs {[o.name for o in sess.get_outputs()]})')
		if max(errs.values()) > 1e-2:
			sys.exit('[GNM] parity FAILED')
		return
	feed = {'color_image': rgb}
	if signature != 'inference':
		# GNM's default camera (60 deg diagonal FOV) for the 820 x 1024 photo, mapped into the crop
		W, H = 820, 1024
		f = np.hypot(W, H) / (2 * np.tan(np.deg2rad(30)))
		K = np.float32([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
		feed['camera_to_image'] = (np.vstack([M, [0, 0, 1]]).astype(np.float32) @ K)[None]
	ref = it.get_signature_runner(signature)(**feed)
	sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
	got = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feed)))
	keys = {'expression': 'expression.coefficients', 'identity': 'identity.coefficients',
		'rotmats': 'rotations.rotmats', 'translation': 'translation.camera'}
	errs = {k: float(np.abs(got[k] - ref[v]).max()) for k, v in keys.items()}
	log(f'parity ({signature}) max abs diff {errs}')
	if max(errs.values()) > 1e-3:
		sys.exit('[GNM] parity FAILED')


def copy_head_data():
	from gnm import gnm_specs
	from gnm.shape import gnm_data_loader, gnm_shape_specs
	gnm_data_loader.load_model_from_remote(gnm_specs.GNMMajorVersion.V4, gnm_shape_specs.GNMShapeVariant.HEAD)
	src = Path(gnm_data_loader.get_default_gnm_cache_dir()) / 'models' / 'v4_0' / 'gnm_head.npz'
	if not src.exists():
		src = Path.home() / '.cache' / 'gnm' / 'models' / 'v4_0' / 'gnm_head.npz'
	shutil.copy2(src, OUT / 'gnm_head.npz')
	log(f'copied {src.name}')
	# The GLR identity fit (python/gnm_glr_fit.py) solves per-frame expression with the OpenXR variant's 68
	# named shapes (same template and skinning as gnm_head; its identity basis differs and isn't used).
	# Only the 55 surface shapes are kept (tongue_* are inside the mouth, eyes_look_* move the eyeballs,
	# which aren't fitted points), as float16 offsets: ~6 MB instead of the variant's 100+ MB.
	gnm_data_loader.load_model_from_remote(gnm_specs.GNMMajorVersion.V4, gnm_shape_specs.GNMShapeVariant.OPENXR_HEAD)
	xr = np.load(src.parent / 'gnm_openxr_head.npz')
	names = [str(n) for n in xr['expression_names']]
	keep = [i for i, n in enumerate(names) if not n.startswith(('tongue_', 'eyes_look_'))]
	np.savez_compressed(OUT / 'gnm_openxr_expressions.npz', names=np.array([names[i] for i in keep]),
		basis=xr['expression_basis'][keep].astype(np.float16))
	log(f'wrote gnm_openxr_expressions.npz ({len(keep)} of {len(names)} OpenXR shapes)')
	# The tongue fit (python/gnm_tongue_fit.py) solves the 5 tongue_* shapes (plus jaw_drop as a nuisance) from
	# GLR's tongue points; on the tongue mesh the deformer uses these 6 shapes instead of GMR's expression.
	# Full mesh, float16, compressed: ~80 KB.
	tongue = ['tongue_out', 'tongue_left', 'tongue_right', 'tongue_up', 'tongue_down', 'jaw_drop']
	np.savez_compressed(OUT / 'gnm_openxr_tongue.npz', names=np.array(tongue),
		basis=xr['expression_basis'][[names.index(n) for n in tongue]].astype(np.float16))
	log('wrote gnm_openxr_tongue.npz')


def main():
	OUT.mkdir(parents=True, exist_ok=True)
	patch_tf2onnx()
	only = sys.argv[1:] or list(MODELS)
	for key in only:
		url, folder, index, signature, name, meta_name, rename = MODELS[key]
		tflite, meta = download(url, folder)
		shutil.copy2(meta, OUT / meta_name)
		raw, dst = WORK / f'raw_{key}.onnx', OUT / name
		log(f'converting {key}: {signature}')
		env = dict(os.environ)
		env.pop('TF2ONNX_TFLITE_MAIN', None)
		if index is not None:
			env['TF2ONNX_TFLITE_MAIN'] = str(index)
		r = subprocess.run([sys.executable, '-m', 'tf2onnx.convert', '--tflite', str(tflite), '--output', str(raw),
			'--opset', '17'], env=env, capture_output=True, text=True)
		if r.returncode:
			sys.exit(f'[GNM] tf2onnx failed:\n{r.stderr[-1500:]}')
		fix_graph(raw, dst, rename)
		raw.unlink()
		parity(tflite, dst, signature)
		log(f'wrote {dst}')
	copy_head_data()


if __name__ == '__main__':
	main()
