---
name: td-native-inference
description: Use the td-native-inference model toxes in a TouchDesigner project - hand, body, face and object tracking, segmentation and mattes, depth, normals, optical flow, speech to text, text to speech and sound classification. Covers picking a model, loading and wiring a tox from Python, reading its tracks / joints / channels outputs, coordinates, latency and performance, and safely swapping or removing models. Use when a project contains MediaPipe*, Yolo26*, MoveNet, YuNet, DepthAnything*, DepthART, MODNet, RVM, DAViD*, NeuFlowV2, HSEmotion toxes or OnnxTOP / MediapipeTOP nodes, or when the user wants ML tracking or segmentation in TD.
---

# Using td-native-inference in a TouchDesigner project

Each model is a self-contained `.tox` (a COMP) around a native plugin node. Video goes in, out come a
debug or result image, a `tracks` table with stable ids, and CHOP channels. Every video model has the
same outputs, so models can be swapped without rewiring. Setup and errors: the
`td-native-inference-setup` skill. Per-model columns and parameters: `docs/MODELS.md` in the release.

## Picking a model

| Need | Tox | Notes |
|---|---|---|
| Fingers, gestures | `MediaPipeHands` | CPU. 21 joints + z, 7 gestures with one-frame onsets |
| Body, few people, 3D in metres | `MediaPipePose` | CPU. 33 points, world landmarks |
| Body + hands + face of one person | `MediaPipeHolistic` | CPU, a frame or more behind |
| Same, several people, cheap | `MediaPipeHolisticGPU` | GPU in the background. Needs YOLO26 (AGPL) |
| Crowds, 2D skeletons | `Yolo26Pose` (AGPL) / `MoveNet` (Apache, up to 6) | GPU, ~2 ms |
| Face boxes + head yaw/pitch/roll | `YuNet` | GPU, many faces |
| Face mesh, blendshapes | `MediaPipeFace` | CPU, 478 points |
| Emotion per face | `HSEmotion` | Uses YuNet inside |
| Objects, 80 COCO classes | `Yolo26Detect`, `Yolo26Seg` (masks, per-instance) | AGPL |
| Person matte | `MODNet` (fast), `RVM` (steady under motion, GPL), `DAViDMatte` (cleanest), `MediaPipeSegment` (CPU) | |
| Scene depth | `DepthAnything` (V2), `DepthAnything3` (best, slow first build), `DepthART` (light, non-commercial) | Relative, near = bright |
| Person depth / normals | `DAViDHuman` (all three), `DAViDNormals` | For relighting |
| Depth camera cleanup | `DepthClean` | Two inputs: RGB, then aligned depth |
| Optical flow | `NeuFlowV2` | Optical Flow TOP's format |
| Speech to text / text to speech / sound events | `MediaPipeSpeechToText` / `MediaPipeTextToSpeech` / `MediaPipeSoundClassifier` | CPU, audio CHOP in |

**Licenses matter for the user's project.** YOLO26 (and so Holistic GPU) is AGPL-3.0, RVM GPL-3.0,
DepthART non-commercial. Mention it when you choose one of them for a commercial or distributed show.

Components in `tox/components/` build on model outputs (no model inside): `HandsGeometry` (3D hands
from a joints DAT), `MixamoPuppet` (rig a Mixamo character from Holistic/Pose tracks), `Relight`,
`CapsuleMatte`, `ProjectorMap`, `LatencyLoop`, `LeadCheck`, `DepthParallax` (2.5D parallax from an image
and any depth model or a baked depth file). See `docs/MODELS.md` (Components).

## Load and wire from Python

```python
src = op('/project1/videodevin1')
w = op('/project1').loadTox(r'C:/path/to/tox/MediaPipeHands.tox')
w.nodeX, w.nodeY = src.nodeX + 200, src.nodeY
w.inputConnectors[0].connect(src)
```

It runs as soon as it cooks (**Active** is on). Something downstream must pull it (a viewer, an out,
an export), as with any TD node. ONNX models build a TensorRT engine on their first run: minutes of
lower frame rate, `trt_building` = 1; after that they load in seconds. Don't treat that as a hang.

## Outputs: address them by name

Output connector **indices vary by model** (on MediaPipeHands index 0 is the CHOP). Reference the out
nodes inside the COMP, or look the order up:

```python
[(c.index, c.outOP.name, c.outOP.family) for c in w.outputConnectors]
```

| Inside the tox | What |
|---|---|
| `debug` (TOP) | Debug overlay, transparent, sized like the input. On image models (matte, depth, normals, flow) the result image |
| `passthrough` (TOP) | The input, unchanged |
| `out_tracks` (DAT) | One row per tracked hand / person / face / object |
| `out_joints`, `out_bones` (DAT) | Keypoints and skeleton lines (landmark models); the format the components read |
| `out_channels` (CHOP) | `t<id>_<column>` per track plus status: `loaded`, `loading`, `infer_ms`, `num_detections`, `result_delay`; ONNX adds `tensorrt`, `trt_building` |

Downstream, point a Select DAT / Select CHOP / Select TOP at them (`par.dat = w.op('out_tracks')`),
or wire the connector.

Audio toxes: Speech to Text gives `debug` (caption strip), `out_transcript`, `out_latest` (newest
sentence + current guess) and channels `speaking`, `new_segment`; Sound Classifier gives
`out_scores` (one channel per class), onset channels and `out_top`; Text to Speech gives `out_audio`
and `out_lines`, and takes text from its **Text** parameter or a DAT input.

## The tracks table

Always starts with `track_id, label, score, cx, cy, w, h, x_left, x_right, y_top, y_bottom, vx, vy,
lost_frames, total_frames`, then model columns (`gesture`, `gesture_onset`, `class_name`, `yaw`,
`emotion_label`, ...) and a `<joint>_x, <joint>_y, <joint>_conf` triple per keypoint (`<joint>_z`
with **Outputz**, `<joint>_wx/_wy/_wz` in metres with **Outputworld** on Pose/Holistic). Joint names
per model are in `out_joints`.

- **Coordinates are 0-1 with the origin at the bottom left** (TD UV space), not pixels, not top-left.
  Multiply by the canvas size; flip y only if feeding a top-left system.
- **Track ids keep counting up** as things appear (`t161_cx`). Don't hard-code `t1_`: select channels
  by pattern (`t*_cx`), or take the first row of `out_tracks`, or sort by `score` / `cx`.
- A lost track stays for **Tracktracklossframes** with `lost_frames` > 0; filter on it to ignore
  ghosts.
- Unseen joints (off-image or low confidence) have `conf` 0 and are left out of `out_joints`; check
  `conf` before using a joint.
- MediaPipe handedness is reported as for a mirrored (selfie) image: unmirrored camera input reports
  the opposite hand.
- MediaPipe `z` is relative (0 at wrist / hips), not distance from the camera.
- Triggers: `t<id>_gesture_onset` and similar `_onset` channels are 1 for exactly one frame.

## Parameters

Read the real names from the COMP instead of guessing:
`{p.name: [x.name for x in p.pars] for p in w.customPages}`. Common ones:

- Model page: `Active`, `Waitforresult`, `Maxwait` (MediaPipe), `Maxinstances`, `Reload` (pulse),
  and on ONNX models `Unloadafter` (seconds, default 30) and `Unload` (pulse). Depth / matte models:
  `Dynamicsize1` / `Dynamicsize2` (the model's input size), `Rawnormalize`, `Rawsmoothing`; RVM
  also `Resetstate` (pulse after a cut) and `Scalarinput` (0.25 for HD, 0.5 for SD).
- If `out_channels` is empty and the inner `inference` node's `totalCooks` is 0, nothing downstream
  is pulling the tox; view it or wire it to something that cooks.
- Tracking page: `Trackconfthreshold`, `Tracktracklossframes`, `Trackrelmatchdist` (lower if
  neighbours swap ids, higher if fast motion creates new ids), `Trackoutputsmoothing` (steadier vs lag).
- Debug page: `Debugoverlay` (turn off in a show if only tables / channels are used; saves the drawing
  cost), `Debuglayers`.
- About page: `Version`, which must match the installed plugins.

## Latency and cost

- **Wait for Result** on: the result belongs to this frame (`result_delay` 0), the cook pays the
  inference time. Off: TD keeps its frame rate, the result is from an older frame. Defaults: on for
  ONNX (GPU, a few ms), off for MediaPipe (CPU).
- To line up a delayed result with its image: Cache TOP on the input, Output Index `-result_delay`.
- Image models (depth, mattes) never wait and are always the current frame.
- **Active** off stops a model and clears its outputs; ONNX models free GPU memory after `Unloadafter`.
  Turn off models that aren't needed rather than leaving them cooking.
- Cheaper: lower `Dynamicsize` on depth / matte models (each size builds its own TensorRT engine once), set `Maxinstances` to what's expected,
  `Debugoverlay` off. The Performance page shows per-stage milliseconds while it is on screen.

## Recipes

- **See the overlay in place:** Over TOP with `debug` in input 0, `passthrough` (or the source) in input 1.
- **Cut out a person:** `MODNet` `debug` is the matte; use it as a Matte TOP's matte or multiply with the input. On RVM pulse **Reset State** after a cut.
- **Drive a graphic from a hand:** Select CHOP `t*_cx t*_cy` from `out_channels`, Math CHOP to canvas units, then a Transform. Fingertips are `index_finger_tip_x/_y` etc. in `out_tracks`.
- **3D hands:** `out_joints` of MediaPipeHands into `components/HandsGeometry.tox`.
- **Captions:** Audio Device In into `MediaPipeSpeechToText`; Over its `debug` on the video; `new_segment` fires per finished sentence.

## Don't

- **Don't delete a running ONNX tox that feeds a live network** (it can crash TD). Cut its outputs,
  `Active` off, pulse `Unload`, set `allowCooking = False`, delete a few frames later, or leave it off.
  To swap models, wire the new one first, then retire the old one this way.
- Don't edit inside a model tox (`inference`, `tracker`, debug components): change its custom
  parameters. Rebuilt toxes replace the insides.
- Don't run per-frame Python over `out_tracks` when a Select CHOP of `out_channels` does the job; the
  tracker is already C++.
- Don't assume a model file exists: YOLO26, RVM, DAViD, DepthART, Depth Anything 3 and the TTS voice
  are downloaded by their tox on first run. A "Model not found" error means use the tox's Download page (setup skill).
