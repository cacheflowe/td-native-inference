# GNM Head: open work (Dec 21, 2026)

What the lab is, how it's built, its files and the findings behind its defaults: [GNM.md](GNM.md).
This file holds what's left to test and to do. The original brief is at the bottom; the original asset-prep
brief is [TODO-GNM-asset-prep.md](TODO-GNM-asset-prep.md).

## To test at the desk

1. Open the dev project, turn **`cam_in` Active on** (it was off: every test today ran on one frozen
   frame) and set `src` to 1.
2. Watch the frame rate: the dev project ran at 20 fps (cook rate 60) and nothing in `/project1/GNM`
   explains it (top cook ~1.5 ms). Check with the other labs / demos off.
3. **Overlay:** the head should sit on the face and follow turns and distance. Check scale at near / far.
4. **Capture** with Identity Source = GMR while turning the head slowly; the textport logs
   `identity locked: GMR median of 45 frames (spread …)`. A spread of 0.000 means a frozen input.
   Compare likeness in PiP, then try GMR + GLR Fit and GLR Fit on the same session.
5. **Debug View:** GLR Mesh should hug the face (mint points, orange contours); Both adds MediaPipe.
   **Tongue:** stick it out, left, right; the `coeffs` CHOP's `tongue_out` should rise to ~1. Toggle
   Tongue (GLR) off to compare with GMR's own tongue.
6. **Portrait (PiP / Split):** the head shows your pose relative to the webcam, so a laptop camera
   below eye level makes it tilt back. Decide whether you want a neutral-pose calibration.
7. Save Person, Reset Identity, Load Person: the face should come back.
8. Quit TD: if it hangs on exit again, tell me before ending the task (I want a memory dump).

## Next

- Live comparison of the identity sources (step 4) and per-stage latency logging.
- Expression output: GMR's 383 → `gnm_expression_mapper_v4` → 68 OpenXR channels (the web side's
  names), for other rigs.
- GMR as a service for the browser (the web doc's recommended route to likeness): TD posts 253 numbers
  / a person file over a small bridge.
- GLR face box tracking (next ROI from the previous landmarks) and GLR's constant padding.
- Package as a public component: model-download entries in `models/manifest.json` /
  `release-manifest.json`, `tox/components/`, icon card, `docs/MODELS.md` section.
- Optional: GMR-expression-centred PCA basis for the GLR fit (the web session's suggestion).
- Overlay: apply the tongue fit's rigid alignment (GMR's head onto GLR's anchor points) to the overlay pose
  too; on tongue-out frames GMR's head floats 25–38 px above the face.
- ROI from GLR's own points while tracking (GNM's `roi_from_points`, weights 1/variance), MediaPipe only to
  (re)acquire: MediaPipe drops the face on tongue-out; for now `roi` holds the last box 0.5 s and the tongue holds.
  The browser already does this: r3f-examples `src/face/glr/glrRoi.js` (crop, tested by `glrRoi.test.mjs`) and
  `useGlrTracker.js` (the loop).
- OnnxTOP Landmark Crops: a constant (black) padding option, as GNM's own cropping does (GMR drifts less).

---

# Task: Integrate GNM Live Face Tracking & Rigged Mesh into TouchDesigner (Windows C++)

## Context
We have an existing C++ ONNX Runtime inference tool and skeleton/blendshape puppet
solvers feeding TouchDesigner. One-time identity fitting is already done offline in
Python 3.12; do NOT port the JAX optimizer, Mitsuba, Dr.Jit, or ffmpeg.

## Inputs Provided
1. `gmr_head_v4_0.onnx` (or `.tflite` fallback) + `metadata.json`:
   single-face feed-forward tracker expecting a `252x252` cropped RGB `uint8` ROI.
2. `gnm_expression_mapper_v4.onnx` + `metadata.json`:
   `2.58 MiB` fp32 MLP mapping 383 PCA expression coefficients -> 68 bounded
   OpenXR facial/tongue blendshapes (note: the 8 `eyes_look_*` channels are masked
   to `0.0` in this mapper).
3. Character bundle baked from frozen identity vector `beta`:
   - `VB` (`17,821 x 3` float32) bind-pose vertices (skin, eyeballs, teeth, tongue)
   - Fixed triangle index buffer (and UVs if present)
   - `JB` (`4 x 3` float32) joint centers for `neck`, `head`, `left_eye`, `right_eye`
   - Parent hierarchy `p` and per-vertex skinning weights `W`
   - Expression delta buffers (383 PCA or 68 OpenXR targets)

## Runtime Pipeline to Implement
1. **Face ROI crop:** Use our existing face bounding-box detector on incoming webcam
   frames and match GNM's `roi_from_box` crop geometry/padding from `metadata.json` to
   produce a `252x252` RGB `uint8` tensor.
2. **Inference:** Run `gmr_head_v4_0` with FP16 enabled (TensorRT EP with engine cache
   on NVIDIA GPUs, DirectML EP fallback otherwise). Discard the predicted identity
   output so head identity stays locked to `VB`/`JB`.
3. **Expression mapping:** Pass the 383 expression outputs through
   `gnm_expression_mapper_v4.onnx` (or output the 383 PCA weights directly if binding
   PCA deltas). Drive `left_eye` and `right_eye` gaze from GMR's eyeball joint
   rotations rather than the masked `eyes_look_*` mapper channels.
4. **Smoothing & output:** Apply per-channel temporal smoothing (One-Euro or EMA) to
   expression weights, 4 axis-angle joint rotations (`4x3`), and root translation
   (`3`), and expose them as CHOP channels to our puppet solver.
5. **Solver evaluation order:** Add weighted expression deltas to `VB` first, then
   apply 4-joint Linear Blend Skinning using `JB`, `p`, and `W`, and recompute vertex
   normals on the GPU (POPs or GLSL MAT). Keep topology uploaded once at startup.

## Verification Checks
- Confirm neutral pose (`expression = 0`, `rotations = 0`) reproduces `VB` exactly.
- Verify `left_eye` and `right_eye` rotations pivot around `JB[left_eye]` and
  `JB[right_eye]` without clipping eyelids.
- Log per-stage latency (ROI crop, GMR inference, mapper, smoothing) and confirm
  TouchDesigner stays decoupled from GMR inference time.
