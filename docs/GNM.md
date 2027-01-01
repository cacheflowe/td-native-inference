# GNM Head: a tracked, deformable 3D head (lab)

Google's [GNM](https://github.com/google/GNM) Head v4 is a parametric head model (17,821 vertices:
skin, eyeballs, teeth, tongue; 4 joints: neck, head, left eye, right eye) and two prediction models
that drive it from video. This lab runs them live in TouchDesigner: a webcam face becomes a 3D head
that follows the head pose and the expression (eyes, lips, jaw, tongue) and can take on the person's
head shape.

Status (Dec 21, 2026): **a lab in the dev project, not a released component.** It lives in
`/project1/GNM` (saved to `private/labs/` with the other labs). Open work and the test list are in
[TODO-GNM.md](TODO-GNM.md). The GMR, GLR and GNM v4 weights are all Apache-2.0
(Hugging Face model cards, checked Dec 22, 2026). The face filter's next steps: [PLAN-face-filter.md](PLAN-face-filter.md).

## The pipeline

```
camera -> MediaPipeFace.tox (face box) -> roi (GNM's roi_from_box: square, x1.2)
  -> gmr (OnnxTOP, Landmark Crops, GMR camera signature, TensorRT FP16, ~7.6 ms)
       Info DAT: expression 383, rotmats 4x3x3, translation 3, identity 253
  -> coeffs (Script CHOP: tongue and alignment from GLR, One Euro, snap) -> coef_seq (428 values)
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
  basis, skin weights, neighbours for normals). Python solves the pose corrections per tracker result
  (about 4 ms in Overlay, `m_ms`); deforming and drawing run on the GPU.

## Resolution

Everything in Overlay is drawn at **Output Resolution** (1920 x 1080), whatever the camera's size. `video_full`
upscales the camera frame once (Catmull-Rom); the overlay, the elements' materials and the debug views all read
that. **Output Fit** says what happens when the shapes differ: Fit shows the whole camera with bars, Fill crops it.
The models still get the camera's own pixels, so a larger camera format sharpens the picture and the tracking.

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
| Mask: GLR face box, alignment, snap to face, smoothing, closed-lips gate, measurement | `python/gnm_mask.py` |
| AR elements: triggers, levels, anchors, tubes / the shapes and rope physics under them | `python/gnm_elements.py` / `python/gnm_props.py` |
| The elements' COMPs and shaders | `scripts/lab/build_face_elements.py` |
| The lab network | `scripts/lab/build_gnm.py` |
| The public demo tox (the same network, self-contained) | `scripts/lab/build_face_filter_demo.py` -> `tox/demos/FaceFilterDemo.tox` |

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

## The face filter (Mode = Overlay, the Face Filter page)

**Look = Face Filter** draws the head as the video itself, so the real face shows and hides what's behind it.
The [elements](#the-elements) draw on top. Clay and Chrome draw the head over the face instead.

- **Holding the mask on the face** (`gnm_mask.py`, ported from r3f-examples on Dec 21, 2026):
  1. GLR's own points frame the next crop for both models. MediaPipe only finds the face.
  2. GMR's head moves rigidly onto GLR's anchor points.
  3. One Euro smoothing, with speeds in image px: **Smoothing Min Cutoff** when still, **Speed-up** in motion.
  4. **Snap to Face** spreads what's still off at each GLR point over the mesh (up to 6 mm).
- **Measurements** are channels on `coeffs`: `m_align` (median px between the drawn head and GLR), `m_p90`,
  `m_lips`, `m_eyes`, `m_gmr_align` (GMR alone), `m_jitter` / `m_jitter_glr`, `m_lip_gap` (mm),
  `m_brow_l` / `m_brow_r` (to set Brow Trigger), `m_ms`.

On Google's tongue clip (576 x 720, the face fills the frame, template head), median px:

| | all points | lips | eyes |
|---|---|---|---|
| Snap to Face off (GMR as is) | 40.8 | 39.9 | 41.9 |
| On | 0.6 | 0.9 | 0.4 |

These are measured against GLR's own points, so GLR's error isn't in them. The p90 stays around 9 px, probably neck
points, which aren't snapped, and points past the 6 mm limit.

**Frames.** GMR and GLR run in the background (OnnxTOP, Wait for Result off), so results come a frame or two late
and not together. The `roi` DAT names each camera frame, the models hand the name back, `gnm_runtime.new_result`
pairs the two results of one frame, and the `video` Cache TOP shows exactly that frame. The mask can't slide
against the video, whatever the delay. It needs the OnnxTOP of Dec 22, 2026; with an older one it falls back to waiting.

## The elements

`/project1/GNM/elements` is a small library: each AR element is a COMP, and the head draws every Geometry COMP named
`geo*` in there. Drop one in to add it, delete it to remove it. The **Elements** page has a switch per element.
Build with `scripts/lab/build_face_elements.py` (after `build_gnm.py`); it keeps changed parameters and saves each to
`tox/components/face_elements/` (public). Per-frame code: `python/gnm_elements.py`, whose header says what an element can read.

| Element | What | Trigger |
|---|---|---|
| LivingMask | Liquid metal that spreads over the skin and keeps its pores and creases. Presets: gold, rose gold, silver, hammered bronze, obsidian | smile |
| Makeup | Lipstick with gloss, blush, eyeshadow, glitter, and **Paint**: any TOP laid out on the UVs | always |
| Horns | Push out of the head; shape, color, horn or metal | brows |
| Halo | A glowing ring that lights the head (off by default) | brows |
| LaserEyes | A beam per eye along the gaze, each fired by its own brow; lights the skin around the eyes | brows |
| RopeTongue | The tongue unrolls and swings | tongue out |
| Attachment | Any model (or a gem) at one of 12 anchors, riding the skin or the skull. Copy it for more (off by default) | always |

- **Triggers:** every element has a Trigger page: which one, its threshold, how fast it comes and goes. The
  `triggers` CHOP has smile, brows, frown, mouth_open, pucker, cheek_puff, nose_wrinkle, wink, eyes_closed and
  tongue_out, 0..1. They come from fitting GMR's expression with the 55 OpenXR shapes, read against a slowly learned
  resting face. When the face leaves, elements fade in a third of a second and start clean for the next one.
- **One light for all:** the shaders share `STUDIO`, soft boxes plus the blurred camera image, so metal, horn and stone
  look like they're in the same room. LivingMask also takes its shading from the light on the real face.
- **Painting:** the skin mesh (`gnm_face_uv.obj`, written by the build) has GNM's painted UVs. r3f-examples'
  `public/models/gnm/makeup/uv_layout.png` is the guide to paint on.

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
- **Snap's confidence uses GLR's sigma in crop pixels.** The browser uses image pixels, where a face that
  fills the frame counts as unsure and gets a third of its correction (5 px left instead of 0.6).
- **Smoothing speed is measured in image px.** Per channel in meters and radians, head motion barely raised
  the cutoff, so the mask trailed by the full 1.5 Hz lag.
- **Frame rate** (Dec 22, 2026, 576 x 720 clip at 30 fps, the dev project's other labs paused and its network panes on
  an empty COMP): 55 fps with the elements off, 48 with five on, 30 results a second. It was 8 before, same test.
  What it took: both models off the main thread (16 ms); each camera frame tracked once; numpy on one thread
  (its 14 made a 0.3 ms product stall for up to 13); the solve from 12 to 4 ms; MediaPipe asleep while GLR tracks.
  Open network panes and the other labs cost about as much again: judge it in a window with those off.
- **Runtime state stays out of `comp.storage`.** It pickled the 60 MB head model into the `.toe`.
  `gnm_runtime` keeps it in a module-level dict.

## Tests

`build/gnm/` (gitignored) holds the scratch checks: `eval_glr_fit.py` (the identity fit against the
web session's data), and `test_tongue_fit.py` / `test_tongue_dumps.py` (clips and frames dumped from
TD). They depend on local data and aren't part of `tests/`.
