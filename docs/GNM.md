# GNM Head: a tracked, deformable 3D head (lab)

Google's [GNM](https://github.com/google/GNM) Head v4 is a parametric head model (17,821 vertices:
skin, eyeballs, teeth, tongue; 4 joints: neck, head, left eye, right eye) and two prediction models
that drive it from video. This lab runs them live in TouchDesigner: a webcam face becomes a 3D head
that follows the head pose and the expression (eyes, lips, jaw, tongue) and can take on the person's
head shape.

Status (Dec 21, 2026): **a lab in the dev project, not a released component.** It lives in
`/project1/GNM` (saved to `private/labs/` with the other labs). Open work and the test list are in
[TODO-GNM.md](TODO-GNM.md). Before it ships as a component, check the licenses of the GMR / GLR
weights (Hugging Face `google/gmr-v4` and the GLR model card), not only GNM's code (Apache-2.0).

## The pipeline

```
camera -> MediaPipeFace.tox (face box) -> roi (GNM's roi_from_box: square, x1.2)
  -> gmr (OnnxTOP, Landmark Crops, GMR camera signature, TensorRT FP16, ~7.6 ms)
       Info DAT: expression 383, rotmats 4x3x3, translation 3, identity 253
  -> coeffs (Script CHOP: parse, One Euro)  [+ tongue_* from GLR when Tongue (GLR) is on]
  -> deform (GLSL TOP: expression blend + 4-joint linear blend skinning, one texel per vertex)
  -> normals (GLSL TOP) -> head (Geometry COMP, GLSL MAT reads its vertex from the textures) -> render
glr (OnnxTOP, GLR-Small, 729 landmarks on the same ROI): debug mesh, tongue fit, optional identity fit
```

- **GMR** ("GNM Mesh Regressor") is a ViT-Large, ~1.9 GB, shipped by Google only as TFLite. We convert
  it to ONNX. Its `inference_with_camera_to_image` signature takes the crop's pinhole intrinsics. This
  changes every output, not only the translation: perspective is how the network tells face shape from
  distance. With it, the translation lands in the real camera's space, which the overlay mode needs.
- **GLR-Small** gives 729 landmarks (663 face + 66 tongue, interleaved) with per-point variances. It
  runs only when Debug View, Tongue (GLR) or a GLR identity source needs it.
- **The head model** (`gnm_head.npz`) is cooked once into static textures (bind pose, expression
  basis, skin weights, neighbours for normals). Per frame, Python parses one Info DAT row (675 numbers).
  Everything else runs on the GPU.

## Files

| What | Where |
|---|---|
| Model conversion: GMR plain + camera signature, GLR-Small; tf2onnx patches, GELU rewrite, FP16 LayerNorm fix | `scripts/gnm/convert_models.py` (its header documents the model I/O, ROI, camera, and every patch and why) |
| Models + head data (gitignored) | `models/onnx/gnm/`: `gmr_head_cam_v4_0.onnx` (used), `gmr_head_v4_0.onnx`, `glr_head_small_v4_0.onnx`, their `.metadata.json`, `gnm_head.npz`, `gnm_openxr_expressions.npz`, `gnm_openxr_tongue.npz`, `gnm_head_template.obj` |
| OnnxTOP `camera_to_image` input (**Camera FOV**, per-crop `K_crop = S K`) | `cpp/OnnxTOP/src/OnnxTOP.cpp` (`uploadCropCameras`), `OnnxEngine.cpp`; [cpp/OnnxTOP/README.md](../cpp/OnnxTOP/README.md), Landmark Crops |
| Head model: numpy forward pass, textures for the GPU deformer | `python/gnm_head.py` |
| Runtime: Info DAT to channels, One Euro, identity capture, person files, GLR points | `python/gnm_runtime.py` |
| GLR identity fit (numpy port of r3f-examples' `glrFit.js`, joint expression) | `python/gnm_glr_fit.py` |
| Tongue from GLR (port of `tongueFit.js`; replaces GMR's tongue, rigidly aligns GMR's head on GLR first) | `python/gnm_tongue_fit.py` |
| The lab network | `scripts/lab/build_gnm.py` |

The web sibling (the same GLR fit spec and the `*.gnm.json` person-file format) is r3f-examples'
`docs/gnm-face-puppet.md`.

## Setting it up

1. **Convert the models** outside TouchDesigner. GMR's conversion peaks around 15 GB of RAM.
   ```
   uv venv --python 3.12 build/gnm/.venv
   uv pip install --python build/gnm/.venv tensorflow tf2onnx==1.17.0 onnx onnxruntime opencv-python google-gnm
   build/gnm/.venv/Scripts/python scripts/gnm/convert_models.py cam glr
   ```
   It patches the installed tf2onnx 1.17.0. The patches are idempotent; keep the version pinned. Set
   `TF2ONNX_TFLITE_MAIN=1` for the camera signature (see the script's header).
2. **Build the lab:** POST `scripts/lab/build_gnm.py` to the bridge's `/run`, then
   `POST /tidy?parent=/project1/GNM`. The script is re-runnable. It creates the tracking chain only if it
   is missing (deleting a running OnnxTOP can crash TD) and rebuilds the rest. Don't restore saved node
   positions onto rebuilt nodes: docked DATs move with their host, so the offsets compound.
3. The first run builds GMR's TensorRT engine (minutes). The node shows the purple engine-build card.

## Parameters (the COMP's GNM page)

- **Mode:** PiP (the head, with the debug camera in a corner), Split (the debug camera beside the head),
  or Overlay (the head drawn on the face, from a camera at the origin with the same FOV). **Output
  Resolution** and **PiP Size** apply to all three.
- **Debug View:** GLR Mesh (729 points and Google's 637 contour edges, drawn per pixel in a GLSL TOP),
  GLR + MediaPipe, MediaPipe, or Off.
- **Tongue (GLR)** (on by default): the tongue mesh takes five OpenXR tongue shapes fitted to GLR's 66
  tongue points, plus GMR's jaw opening, instead of GMR's own tongue. These are the `coeffs` channels
  `tongue_*` and `tongue_jaw`.
- **Capture Identity** over **Capture Frames** (default 45), using **Identity Source**: GMR median
  (default), GMR + GLR Fit, or GLR Fit. **Reset Identity**. **Save / Load Person** reads and writes a
  `*.gnm.json` (the same format as the browser's).

## Findings that set the defaults

- **TensorRT FP16 needs the LayerNorm rescale.** `mean(x*x)` overflows fp16, and the output was garbage
  until the converter scaled the LayerNorms (`scale_layernorms`).
- **GMR's rotations are in OpenCV camera space** (x right, y down, z forward; the neck is ~diag(1, -1, -1)
  at rest). The deformer maps them to TD with F = diag(1, -1, -1).
- **Identity: plain GMR wins.** The GLR fit port reproduces the web numbers exactly on Google's 12 sample
  photos (4.24 mm vs the template's 4.74). Seeded from GMR, it scores worse than GMR alone in a
  leave-one-out test (2.13–3.26 vs 2.08 mm), so the default is GMR median. The web project reached the
  same conclusion. The joint fit also blocks TD for ~1.1 s at the end of a capture (15 frames × 284
  points).
- **GLR FP16 vs FP32:** positions differ by 0.34 ROI px mean (0.91 p95) and sigma by 0.3%.
- **The tongue:** GMR does stick the tongue out, but 10–16 px from where GLR sees it. Replaced by the
  GLR fit, it lands within 2–5 px, with `tongue_out` 0.75–1.0 on Google's tongue-out frames and 0 at
  rest. It costs ~2 ms a frame. Adding the GLR shapes on top of GMR's tongue didn't work (the fit stayed
  at 0), so the fit replaces it.
- **GMR's head placement drifts 25–38 px** when the face changes a lot (tongue out). Half of that is
  OnnxTOP padding a crop that leaves the image with repeated edge pixels, where GNM pads with black. The
  tongue fit realigns on GLR first.
- **Runtime state stays out of `comp.storage`.** It pickled the 60 MB head model into the `.toe`.
  `gnm_runtime` keeps it in a module-level dict.

## Tests

`build/gnm/` (gitignored) holds the scratch checks: `eval_glr_fit.py` (the identity fit against the
web session's data), and `test_tongue_fit.py` / `test_tongue_dumps.py` (clips and frames dumped from
TD). They depend on local data and aren't part of `tests/`.
