# Changelog

## Unreleased

- **Fixed: TouchDesigner could vanish when a model unloaded.** A model that had been running on CUDA (RVM, or any
  model while its TensorRT engine builds) could abort the process when it was unloaded, reloaded or swapped. The
  longer it had run, the more likely.
- **Depth Parallax** (`components/DepthParallax.tox`): a virtual camera over a flat image or video and its depth, in
  real time: slide, dolly, zoom, built-in motion or an XY viewer position, with depth of field, and the background mirrored in
  behind outlines. Depth is live from any depth model, or a file baked ahead with the new `scripts/bake_depth.py`.
- **FaceFilterDemo** (`demos/FaceFilterDemo.tox`): a 3D head held on the face in the camera, with a library of
  AR elements on it (gold Living Mask, makeup, horns, halo, laser eyes, rope tongue, attachments), each set off by
  an expression and each a tox of its own in `components/face_elements/`. 1080p out from any camera.
- **GNM Body Puppet** (`components/GNMBodyPuppet.tox`): Google's GNM Body as a puppet, on the same solver as Mixamo Puppet
  and with no character to find: body, fingers and face (expressions and gaze from MediaPipe's blendshapes), height,
  weight and build as sliders, its posed vertices as textures. Not in a release yet: its model files aren't hosted.
- **GNM Body add-ons** (GNM Body Puppet's Wear page, `demos/GNMBodyDemo.tox`): a text band or growth (flowers, crystals,
  tendrils) worn by the real person in the camera, passing behind and in front of them.
- **Puppet CHOP: Upright Fix, Clavicle and Head Pitch**, against MediaPipe's forward lean. Off by default.
- **More demos are public:** RelightDemo, DepthParallaxDemo and BodyProjectionDemo.
- **Mixamo Puppet: characters exported from Blender move.** Blender puts the skeleton under its
  armature node, so the Hips weren't the rig's root and the Puppet CHOP drove no bones (the puppet
  stood still while the solver cooked). Load Character now folds the armature's transform into the
  Hips, and the status says so.

## v0.7.0 (2026-12-01)

- **Models download themselves, and the zip is a third of the size.** Every model over about 20 MB
  now comes down when its tox first runs instead of shipping in the zip (about 140 MB instead of 467
  MB): YOLO26, Robust Video Matting, DepthART, Depth Anything V2 and 3, Depth Clean, DAViD, MODNet,
  HSEmotion, NeuFlow v2, Speech to Text (Moonshine; Whisper only if you choose it) and the Kokoro
  voice, into the installed `models\` folder. The node shows a blue **DOWNLOADING MODEL** card with a
  progress bar, or an orange **MODEL NEEDED** card when it waits for you, and the model starts when
  the file is there. Permissive models start on their own; YOLO26, RVM and DepthART wait for **Accept
  License** (AGPL / GPL / non-commercial) on the tox's new **Download** page. The work is done by
  `modelfetch.exe` (new, next to the DLLs) in its own process, so TouchDesigner never waits:
  resumable, SHA-256 checked, pinned to the revisions in `models/manifest.json`. Holistic GPU shows
  its person detector's YOLO26 download on its own node. `fetch_models.cmd` downloads everything
  ahead of time for an offline machine, from the same manifest. See `docs/MODEL-DOWNLOADS.md`.
- **Toxes start on when you drop them in, and nothing loads when a project opens.** A tox dragged
  (or pasted) into a network switches itself on; one whose model is still downloading turns on when
  the download finishes. When a project opens, each model starts as its new **Active On Start** says
  (default off; VisionDemo and AudioDemo: **Models On Start**), and saving a project writes Active
  that way, so opening a project no longer fills the GPU with every model in it. OnnxTOP and
  MediaPipeTOP never start loading a model while Active is off.
- **You can see TensorRT engine builds.** The first run of an ONNX model runs on CUDA while its
  TensorRT engine builds in the background (minutes; 20+ for Depth Anything 3): the node now shows a
  purple **BUILDING TENSORRT ENGINE** card with the time so far, and the Model page's new
  **Acceleration** says what the model runs on (`TensorRT` once fully accelerated). OnnxTOP has a new
  `trt_build_s` info channel (seconds since the build started).
- **PaddleOCR Text Reader** (`PaddleOCR.tox`): finds and reads text in live video (PP-OCRv5 mobile,
  English; other languages by swapping the recognizer and dictionary). About 5 ms per frame with
  TensorRT. Each line is a track with its text, confidence and the four corners of a rotated box;
  the debug overlay draws the boxes along the text's angle with the text beside them. OnnxTOP has a
  new OCR mode for it. Apache-2.0, in the zip. Also a layer in VisionDemo.
- **Mixamo Puppet:** **Foot Lock** pins a planted foot to the floor (no skating) with **Leg IK**
  solving the knees, a One Euro filter on the bone rotations (**Rotation Cutoff**, **Speed
  Coefficient**) that smooths without lagging fast moves, **Depth Cutoff Scale** for the z jitter, and
  **Lead (ms)**, which extrapolates the pose to hide some of the camera's latency. **Match
  Proportions** reshapes the character to the tracked person's widths and limb lengths, and
  **Auto-Map Bones** maps a non-Mixamo rig onto Mixamo's by its rest positions.
- **DebugBB** draws rotated boxes when a tracks table carries corner columns.
- **Person Split** (`components/PersonSplit.tox`) and **PersonSplitDemo** (`demos/PersonSplitDemo.tox`):
  per-person outputs from YOLO26 Segmentation's Instances matte. A cutout and a matte per person
  (2D texture arrays, cropped on each box or full frame), one picked person, a Kinect-style body
  index and a slots CHOP for instancing. The demo shows a line-up of instanced cutouts and a
  spotlight. The Tracker DAT's Segment mode gained a `slot` column (1..N, stable while a track lives).
- **Models unload when they aren't in use.** OnnxTOP frees a model's GPU memory once **Active** has
  been off for **Unload After** seconds (default 30, 0 = never); turning Active on loads it again
  (about 17 s for DAViD's large model, from the cached TensorRT engine). **Unload** (a pulse) does it
  now. The wrappers (and a nested person detector) and VisionDemo's model toggles trigger it too,
  since a model that doesn't cook has no timer of its own. Both parameters are on every ONNX
  wrapper's Model page.
- **Depth Clean** (`DepthClean.tox`): fills the holes, IR shadows and noise in a depth camera's own
  depth map using its RGB. Two inputs (RGB, then depth aligned to the color; any camera, any depth
  units, 0 = no reading); TOP 1 is the cleaned depth at the RGB's resolution in the depth's units.
  Any2Full ViT-S (Apache-2.0, 136 MB, downloads itself), about 8 ms with TensorRT. The wrapper builder
  gained a `depth_input` spec key: a second input and a stacking network that feeds one image to
  the OnnxTOP, and a `depth_smooth` key: Temporal Smoothing and Motion Threshold (a per-pixel,
  motion-aware feedback blend) that cut the depth's frame-to-frame jitter by about two thirds.
- **Depth Anything 3** (`DepthAnything3.tox`): relative depth (near = bright) from the newer Depth
  Anything (Base, Apache-2.0): crisper edges and more believable structure than V2. 413 MB, so it
  downloads itself; its first TensorRT engine build takes 20 minutes or more. Also a layer in
  VisionDemo.
- **DepthART Fast Depth** (`DepthART.tox`): relative depth (near = bright) from a much lighter
  network than Depth Anything V2 (MobileNetV4, fixed 448 x 448, letterboxed). A little less accurate,
  and weaker on flat walls. The weights are non-commercial (trained on Depth Anything V2-Large's
  output), so they aren't in the zip: the tox downloads them (24 MB) once you tick Accept License.
  Also a layer in VisionDemo.
- **OnnxTOP:** an image input declared as `[batch, 1, 3, H, W]` (a single view; Depth Anything 3's
  `pixel_values`) now loads like a `[1, 3, H, W]` one, and Raw mode has an **Invert** toggle
  (Raw page) that flips the normalized output, for models that predict distance (far = large).
- **Eye gaze** on MediaPipe Face and Holistic: `gaze_x` / `gaze_y` columns in the tracks (Eye Gaze,
  on by default), from the irises against the eye corners. They give where the eyes look within the
  head, in half eye-widths (+x image right, +y up), and work without Blendshapes.
- **`fetch_models.ps1`** reads `models/manifest.json` (`-DryRun` lists what's missing) and also
  fetches NeuFlow v2 for a source checkout.

## v0.6.0 (2026-11-14)

- **NeuFlow v2 Optical Flow** (`NeuFlowV2.tox`): how every pixel moved since the previous frame, 5
  ms on the GPU. TOP 1 is the flow in the Optical Flow TOP's format (R right, G up, in screen widths
  per second; Gain X / Y), TOP 3 the same scaled for viewing (signed, Color Full Speed reads as 1).
  OnnxTOP runs models with two image inputs as a frame pair: the previous distinct frame and this
  one (a repeated frame keeps the pair; Info CHOP `pair_interval` is the time between them; **Reset
  State** starts over). A scene change (or a video looping) above **Cut Threshold** restarts the
  pair instead of flashing huge motion; **Flow Smoothing** steadies the output, and **Noise Floor** /
  **Floor Ease** zero the model's baseline noise on still areas, fading the flow back in above it.
  In VisionDemo, NeuFlow's layer shows TOP 3 or TOP 1, and the demo composites in 32-bit float
  (8-bit clamped the flow's negative values).
- **VisionDemo:** models with several outputs get a **Show** menu; DAViD Depth + Normals + Matte shows
  its depth, normals or matte, and its depth is also TOP 3 of the demo.
- **Relight** component (`components/Relight.tox`): relights a person with two colored point lights
  (PBR: GGX highlights, Fresnel, roughness, distance falloff) from DAViD Depth + Normals + Matte's
  outputs. With MediaPipe Hands' tracks wired in, each light follows a hand (the palm or the index
  fingertip) and eases back to its own position when there's none. **Light Type** Spot aims each
  light along its index finger; **Shading** Simple drops the highlights and Fresnel.
- **Three kinds of tox, three folders:** models stay in `tox/`; components (built on models'
  outputs, no model inside) move to `tox/components/` (MixamoPuppet, HandsGeometry, Relight);
  demos to `tox/demos/` (VisionDemo, AudioDemo). Update paths to the moved toxes.

## v0.5.0 (2026-11-13)

- **Puppet CHOP** (`PuppetCHOP.dll`, a fifth plugin to allow): Mixamo Puppet's solver in C++, with
  the same rotations and placement as the Python solver. 2.2 to 0.34 ms per frame for a body (Y Bot
  from Holistic GPU). The tox no longer embeds the Python solver; the character's rest pose is
  captured into a table when it loads.
- **Mixamo Puppet: smoothing and knee limits** (Smoothing page):
  - a One Euro filter on the tracked landmarks (hand points relative to their wrist);
  - separate smoothing of the forearms', hands' and fingers' roll, held while a hand is seen
    edge-on or not at all;
  - knees that bend only like knees.

  On a dance clip from Holistic GPU, frame-to-frame jumps of more than 30° drop from 21% to 0.4%
  of frames on the forearms and from 20% to 6% on the hands.
- **Unseen joints** (Tracking page of the body toxes): joints outside the picture are output as
  unseen (`conf` 0, not drawn), for people framed from the chest up. Models still report those
  legs: MediaPipe places them below the image, YOLO26 and MoveNet squash them onto its edge.
  Settings:
  - **Joint Confidence Threshold** (per-model default);
  - **Hide Off-Image Joints**;
  - on the legs, a joint whose parent is unseen is unseen too; on the arms, a hand in view keeps
    its elbow.

  Mixamo Puppet's **Relax Unseen Limbs** then keeps the torso turning and lets the arms hang and
  the legs stand.
- **Fix: YOLO26 Pose joint confidence.** It was always about 0.0016 (the export divides it by the
  input size); it's now 0-1.
- [docs/PUPPETS.md](docs/PUPPETS.md): how the puppet solver drives a rigged character.
- **Removed the Python tracker and puppet solver** (no tox has used them since v0.4.0 / the Puppet
  CHOP). The wrapper builder builds the Tracking pages from `python/tracking_pars.py`; the tests
  check the C++ tracker and solver against their own recorded output.

## v0.4.0 (2026-11-12)

- **Tracker DAT** (`TrackerDAT.dll`): tracking in C++, in every tox. It writes exactly the tables the
  Python tracker wrote (and the HSEmotion scores, RTMW3D conversion and channels around it), several
  times faster. Per frame, all three tables: Holistic GPU 4.3 to 1.4 ms (2.7 to 0.4 without the face
  mesh), YOLO26 Detect 3.7 to 0.3, YOLO26 Segmentation 5.2 to 0.4, YuNet 1.5 to 0.2; the channels
  output for Holistic 6-11 to 0.3 ms. The toxes no longer embed the Python tracker (Holistic GPU 145
  to 52 KB, the Vision Demo 1.6 MB to 0.6 MB). **Upgrading:** replace the whole plugin folder;
  TouchDesigner asks once to allow the new `TrackerDAT.dll`.
- **Performance** page on every video tox: inference, the plugin's cook (model launch and decode
  for ONNX models), the Info DAT, the tracker, the nested detector, the debug overlay and the
  tox's main-thread total, live, in milliseconds. Computed only while shown. The plugins add
  `decode_ms` (OnnxTOP) and running averages (`infer_ms_avg`, `execute_ms_avg`, ...) to their Info
  CHOPs.
- MediaPipe Holistic GPU: **Output Smoothing** now defaults to 0.4 (was 0). Unlike CPU Holistic it
  has no landmark filter of its own, so it was noticeably jittery; 0.4 is about as steady as CPU
  Holistic for two thirds of a frame of lag.
- MediaPipe Holistic: **Face Mesh** on the Tracking page. Off, the tables carry the body and hands
  only (75 joints instead of 553), which makes tracking and every table smaller. The Mixamo Puppet
  doesn't use the face. On Holistic GPU the Model page's **Face Mesh** does both: it skips the face
  model and leaves the face out of the tables.
- YOLO26 Detect / Segmentation: detections with equal scores now go through NMS in detection
  order. Before, the order depended on numpy's sort internals, so which of two overlapping
  equal-score boxes survived (and which new track got the lower id) could vary.

## v0.3.0 (2026-11-12)

New models:
- **MediaPipe Holistic GPU** (`MediaPipeHolisticGPU.tox`): Holistic's own models converted to ONNX and
  run on the GPU, with Holistic's cropping logic in the plugin. Body, hands and face for several
  people at once, in the same table, so it drops in for the CPU wrapper (Mixamo Puppet included).
  Runs in the background by default: about 1.5 ms of TouchDesigner's main thread, results one frame
  late (5.7 ms with Wait for Result on, exact frame). Agrees with CPU Holistic to a few pixels. Finds
  people with a nested YOLO26 detector (AGPL-3.0, `fetch_models.cmd`) that only runs while someone is
  missing.
- **DAViD** (Microsoft, MIT): `DAViDNormals.tox` (a person's surface normals as a normal map, for
  relighting), `DAViDMatte.tox` (a soft matte with hair detail), about 10 ms each, and
  `DAViDHuman.tox` (depth, normals and matte from one model in one pass, about 21 ms). 2.3 GB, so
  `fetch_models.cmd` downloads them (it asks first).
- **MODNet** (`MODNet.tox`): portrait matting, about 2 ms.
- **Robust Video Matting** (`RVM.tox`): a matte that stays steady under fast motion (it carries the
  previous frames). GPL-3.0, so `fetch_models.cmd` downloads it (it asks first).

New toxes:
- **Mixamo Puppet** (`MixamoPuppet.tox`): poses a Mixamo character from Holistic or Pose tracking,
  over the video or on its own. You supply the character (FBX).
- **Hands Geometry** (`HandsGeometry.tox`): tracked hands as 3D spheres and cylinders, with a render
  rig. Needs TouchDesigner 2025 or later.

Plugins:
- OnnxTOP Output Modes **MediaPipe Holistic**, **Pose Crops** (keypoint models on person boxes) and
  **Landmark Crops** (any model on rotated crops, raw outputs to the Info DAT).
- OnnxTOP Raw: **All Outputs** writes a multi-output model's other outputs to extra color buffers
  (Render Select TOP), so one inference serves several images.
- OnnxTOP: **Letterbox Padding** can repeat the image's edge pixels instead of gray bars.
- OnnxTOP: recurrent models (state carried between frames on the GPU), **Scalar Input** and
  **Reset State** (for RVM).
- OnnxTOP and MediaPipeTOP no longer cook twice in frames where a result is pending; OnnxTOP has a
  `run_ms` info channel (CPU time of the inference launch).

Docs and scripts:
- A user manual (`docs/MANUAL.md`), and a guide in `docs/MODELS.md` for choosing between similar
  models (bodies, hands, faces, objects, mattes, depth) with times and licenses.
- `fetch_models.cmd` downloads RVM and DAViD (both ask first) as well as YOLO26 and Kokoro.

## v0.2.5 (2026-11-10)

- ONNX models (YOLO, MoveNet, YuNet, HSEmotion): **Wait for Result** on the Model page. On (the
  default, as before): detections match the image exactly. Off: TouchDesigner's cook no longer
  waits for the inference; results arrive a frame later (`result_delay` info channel). Depth
  Anything no longer waits for its inference at all, with the same, same-frame result. `infer_ms`
  now reports the GPU inference time.
- ONNX models build their Info DAT faster (header cached, cheaper number formatting).
- Boxes and faces (YOLO, YuNet, HSEmotion) no longer glide in from where a track was held when it's
  found again after 2 or more lost frames; they start at the new detection, like the skeletons.

- MediaPipe Sound Classifier (and Speech to Text): their output channels run at the timeline rate
  instead of the audio's 16 kHz. The wrapper's score smoothing (a Lag CHOP over all 521 classes)
  had been producing ~270 samples per class every frame, about 20 ms of TouchDesigner's frame.

## v0.2.4 (2026-11-10)

- MediaPipe Holistic (and any tracker whose missing parts come in at 0, 0): with **Output
  Smoothing** up, a hand or the face mesh no longer flies in from the corner when it's found again.
  An unseen part holds its last position, hidden; when it's back it starts at its new reading and
  stays hidden for 3 frames while smoothing settles. A whole track picked back up after 2 or more
  lost frames also starts at its new detection instead of gliding from where it was held.
- MediaPipe Hands: **Output World** on its Model page (world landmark columns, as on Pose and
  Holistic).
- MediaPipe models no longer stall TouchDesigner's cook waiting for the GPU: the frame's copy to
  the CPU is asynchronous and reaches MediaPipe a cook later. Results are about two frames behind
  the input; the new `result_delay` info channel says exactly how many (a Cache TOP on the input
  with Output Index `-result_delay` shows the matching frame).
- MediaPipe models: **Wait for Result** and **Max Wait (ms)** on the Model page wait in the cook
  for each frame's result, so fast models (Face Detector, Hands) give landmarks that match the
  image exactly. Off by default.
- MediaPipe models build their Info DAT faster (the header is cached), and the trackers skip
  re-applying a result they've already applied while a newer one is on its way.

## v0.2.3 (2026-11-09)

- MediaPipe models (Hands, Gestures, Face, Pose, Holistic, Face Detector, Segmentation) recover
  from a MediaPipe graph error within about a second. Before, the node stayed dead (0 detections)
  until TouchDesigner restarted; seen with the gesture recognizer's "Packet isn't the sole owner of
  the holder" warning.

## v0.2.2 (2026-11-09)

- YOLO26 Segmentation: masks fade out past their box (**Mask Box Margin**) instead of being cut at
  it, which clipped hair and raised fingertips in blocky steps when a box was tight.
- YOLO26 Segmentation: **Matte Encoding = Instances** keeps which detection owns each pixel (G) and
  its class (B), with overlaps going to the most confident mask. **Matte NMS IoU** keeps a duplicate
  detection of one person out of the matte (it split that person's pixels in two). Tracks get a `det_index` column,
  and `Yolo26Seg.tox` has a new TOP 4 that paints each tracked object in its track color.
- MediaPipe Hands, Pose and Holistic output landmark depth by default (`<joint>_z` columns and
  channels, `z` in `joints`); **Landmark Z** is on their Model page, and on Face's (off there).
- Every tox shows a card with its model name, engine and version in its network node, rendered
  when the tox is built (no renderer runs inside the tox).

## v0.2.1 (2026-11-08)

- `fetch_models.cmd`: double-click to download YOLO26 and the Kokoro voice. Right-clicking
  `fetch_models.ps1` > Run with PowerShell failed on machines whose execution policy refuses
  unsigned scripts from a downloaded zip (`RemoteSigned`, common); the window closed with the error.
- `fetch_models.ps1` checks downloads with .NET's SHA-256 instead of `Get-FileHash`, which can be
  missing when Windows PowerShell is started from a PowerShell 7 terminal.

## v0.2.0 (2026-11-07)

Audio, through the new `MediaPipeCHOP.dll` (MediaPipe audio tasks, CPU):

- `MediaPipeSpeechToText.tox`: streaming speech to text from any audio CHOP (Moonshine or
  Whisper), with transcript / latest-sentence DATs, speaking and new-sentence channels, and a
  closed-caption TOP. Only speech reaches the model (Skip Silence, against a tracked noise floor),
  so room noise doesn't turn into text.
- `MediaPipeTextToSpeech.tox`: Kokoro text to speech (54 voices, 9 languages) from a parameter or
  any DAT, played on the default audio device and output as 24 kHz audio, with a caption of the
  line being spoken. Its voice model (280 MB) downloads with `fetch_models.ps1`, which now also
  continues without YOLO26 if you decline its license.
- `MediaPipeSoundClassifier.tox`: YAMNet's 521 sound classes as smoothed channels, a top-results
  DAT and display, and score / active / onset channels for chosen classes.
- `AudioDemo.tox`: the three together, with an option to speak what it hears.
- The plugins report the package version in their info popup.

## v0.1.0 (2026-11-07)

First release.

- **13 drop-in model toxes**: MediaPipe Hands/Gesture, Pose, Face Landmarks, Face Detector,
  Holistic and Segmentation; YOLO26 Detection, Segmentation and Pose; MoveNet MultiPose; YuNet;
  Depth Anything V2; HSEmotion. Each outputs a transparent debug overlay, the input image, a
  tracking table with stable ids (plus joints/bones), and CHOP channels. Notes: docs/MODELS.md.
- **VisionDemo.tox**: every video model in one COMP, switched on individually; disabled models don't cook.
- Scale-relative skeleton matching (one setting for small and large people), MediaPipe-style joints
  with a white outline.
- **Two native plugins** (Custom OPs): OnnxTOP (GPU, TouchDesigner's ONNX Runtime + TensorRT) and
  MediaPipeTOP (Google MediaPipe Tasks). Install by copying one folder into
  Documents/Derivative/Plugins; relative model paths resolve against that folder.
- Bundles every redistributable model. YOLO26 (AGPL-3.0) is fetched by fetch_models.ps1: downloads checksum-verified ONNX exports from Hugging Face, no Python needed.
