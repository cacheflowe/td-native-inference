# td-native-inference

![](./docs/images/screenshot.png)

Native (C++) machine learning operators for TouchDesigner. Track hands, bodies, faces and objects,
segment people and estimate depth on live video; transcribe speech, speak text and recognize
sounds from audio.

The ONNX models run on the ONNX Runtime, CUDA and TensorRT that ship with TouchDesigner, and frames
stay on the GPU from the input TOP to the result. Nothing is copied to the CPU and back, and there's
no Python ML stack to install. The MediaPipe models (Google's own library, bundled) run on the CPU.

Each model is a ready-made `.tox`: drag it in, wire video (or audio) into it, and get a debug
image, tables with stable track ids, and CHOP channels. More detail on each:
[docs/MODELS.md](docs/MODELS.md). How the pieces fit together (wiring, tracking, latency, recipes):
[docs/MANUAL.md](docs/MANUAL.md).

## Requirements

- Windows 10 or 11 with an NVIDIA GPU.
- TouchDesigner **2025.32302 or later**, installed with the **Public ONNX** option (the ONNX models
  use TouchDesigner's own ONNX Runtime and TensorRT). Tested on 2025.33230.

## Install

1. Download `td-native-inference-vX.Y.Z.zip` from
   [Releases](https://github.com/cacheflowe/td-native-inference/releases) and extract it.
2. Copy its `td-native-inference` folder into `Documents\Derivative\Plugins\` (create `Plugins` if
   it doesn't exist). Restart TouchDesigner, and click **Allow** when it asks to load
   `OnnxTOP.dll`, `MediaPipeTOP.dll`, `MediaPipeCHOP.dll`, `TrackerDAT.dll` and `PuppetCHOP.dll`.
3. **Models over about 20 MB download themselves**, which keeps the zip small (the MediaPipe models, MoveNet, YuNet,
   PaddleOCR and the sound classifier are in it). Drop a tox in and, if its model isn't installed yet, its node shows a
   blue **DOWNLOADING MODEL** card with a progress bar, then the model starts on its own. Models under a restrictive
   license wait for you: YOLO26 (AGPL-3.0, also Holistic GPU's person detector), Robust Video Matting (GPL-3.0) and
   DepthART (non-commercial weights) show an orange **MODEL NEEDED** card until you tick **Accept License** on the
   tox's **Download** page. Each file is pinned to a tested version and checksum-verified, and goes to
   `Documents\Derivative\Plugins\td-native-inference\models\` (next to the bundled ones, shared by every project, so a
   model downloads once per machine; a project with its own `models\` folder next to its `.toe` is checked first):

   | Downloads by itself | Size | | Needs Accept License | Size |
   |---|---|---|---|---|
   | Depth Anything V2 | 99 MB | | YOLO26 Detect / Seg / Pose | 36 MB each |
   | Depth Anything 3 | 413 MB | | Robust Video Matting | 15 MB |
   | Depth Clean | 136 MB | | DepthART | 24 MB |
   | DAViD Normals / Matte | 449 MB each | | | |
   | DAViD Depth + Normals + Matte | 1.4 GB | | | |
   | MODNet | 26 MB | | | |
   | HSEmotion | 31 MB | | | |
   | NeuFlow v2 | 42 MB | | | |
   | Speech to Text (Moonshine; Whisper when chosen) | 30 / 42 MB | | | |
   | Text to Speech (the Kokoro voice) | 295 MB | | | |

   There is no separate download step or script: opening a tox (and ticking **Accept License** where one is needed) is all it takes.
   **Offline machine:** download the models on a machine with internet (open each tox you need), then copy that machine's
   `Documents\Derivative\Plugins\td-native-inference\models\` folder over to the same place on the offline one.

Keep the `tox` folder wherever you like, for example next to your projects.

**Updating:**
- Replace the installed `td-native-inference` folder with the new one, then restart TouchDesigner.
- Keep the old folder's `models\` (the downloaded models), or let the toxes download them again.
- Replace the `.tox` files in your projects too: each tox expects the plugins of its own version (its **About** page shows which).

Install the plugins in **one** place per machine. That's either `Documents\Derivative\Plugins\`, or a `Plugins` folder next to a show's `.toe` (handy for a portable show machine), but not both: TouchDesigner would load two copies of the same operators.

## Models

| | Model | What it does |
|---|---|---|
| <img src="docs/images/models/MediaPipeHands.jpg" width="200"> | **MediaPipe Hands** | Finds hands and the 21 joints of each finger, with depth. Gesture mode also names the hand shape (thumbs up, victory, open palm, ...) and flags the frame a gesture starts. |
| <img src="docs/images/models/MediaPipePose.jpg" width="200"> | **MediaPipe Pose** | A 33-point body skeleton (head, arms, hands, legs, feet) for a few people. |
| <img src="docs/images/models/MediaPipeFace.jpg" width="200"> | **MediaPipe Face Landmarks** | A detailed 478-point face mesh, plus optional expression scores (smile, jaw open, blink, ...). |
| <img src="docs/images/models/MediaPipeFaceDetector.jpg" width="200"> | **MediaPipe Face Detector** | Fast boxes around faces with 6 reference points. Use it when you need where faces are, not their shape. |
| <img src="docs/images/models/MediaPipeHolistic.jpg" width="200"> | **MediaPipe Holistic** | Body, both hands and the face of one person from a single model. |
| <img src="docs/images/models/MediaPipeHolisticGPU.jpg" width="200"> | **MediaPipe Holistic GPU** | The same models on the GPU through ONNX, in the background: a fraction of the CPU version's cost to TouchDesigner, one frame behind instead of two or more, several people, same output. Needs YOLO26 to find people: tick **Accept License** on its **Download** page. |
| <img src="docs/images/models/MediaPipeSegment.jpg" width="200"> | **MediaPipe Segmentation** | A mask separating people from the background, like a green screen without the green. |
| <img src="docs/images/models/Yolo26Detect.jpg" width="200"> | **YOLO26 Object Detection** | Boxes around 80 kinds of everyday objects (people, cars, dogs, cups, ...), each labelled. |
| <img src="docs/images/models/Yolo26Seg.jpg" width="200"> | **YOLO26 Segmentation** | Object detection plus a mask of each object's exact shape; optionally each tracked person or object in their own color, even where they overlap. |
| <img src="docs/images/models/Yolo26Pose.jpg" width="200"> | **YOLO26 Pose** | 17-point skeletons for many people at once, on the GPU; good for crowds. |
| <img src="docs/images/models/MoveNet.jpg" width="200"> | **MoveNet MultiPose** | Fast 17-point skeletons for up to 6 people, on the GPU. |
| <img src="docs/images/models/YuNet.jpg" width="200"> | **YuNet Face Detection** | Very fast face boxes with eye, nose and mouth points, plus which way each head is turned. |
| <img src="docs/images/models/DepthAnything.jpg" width="200"> | **Depth Anything V2** | Estimates how far away everything in the frame is, from a single camera (near is bright). |
| <img src="docs/images/models/DepthAnything3.jpg" width="200"> | **Depth Anything 3** | The newer Depth Anything: crisper edges and more believable structure, a bit heavier. Downloads itself (413 MB). |
| <img src="docs/images/models/DepthART.jpg" width="200"> | **DepthART Fast Depth** | A lighter relative-depth model (near is bright): quicker than Depth Anything V2, a little less accurate. Downloads itself once you accept its non-commercial license. |
| <img src="docs/images/models/MODNet.jpg" width="200"> | **MODNet Portrait Matting** | Cuts a person out of the frame as an alpha matte, hair detail included. |
| <img src="docs/images/models/NeuFlowV2.jpg" width="200"> | **NeuFlow v2 Optical Flow** | How every pixel moved since the last frame, on the GPU, in the same format as TouchDesigner's Optical Flow TOP: for displacing images, steering particles or measuring motion. |
| <img src="docs/images/models/RVM.jpg" width="200"> | **Robust Video Matting** | Cuts a person out of live video as an alpha matte, steadier than a per-frame matte when the subject moves fast. Downloads itself once you accept its license (GPL-3.0). |
| <img src="docs/images/models/DAViDNormals.jpg" width="200"> | **DAViD Normals / Matte** | A person's surface normals (for relighting) or a soft matte, from Microsoft's human-specific models. **DAViD Depth + Normals + Matte** gives depth, normals and matte from one larger model. Downloads itself (449 MB each; 1.4 GB for Depth + Normals + Matte). |
| <img src="docs/images/models/PaddleOCR.jpg" width="200"> | **PaddleOCR Text Reader** | Finds lines of text in the frame (signs, labels, a held-up card), even rotated, and reads them: one row per line with the text and its box. English by default; other languages by swapping the recognizer. |
| <img src="docs/images/models/HSEmotion.jpg" width="200"> | **HSEmotion** | Finds faces and scores each one for 7 emotions (happiness, surprise, anger, ...). |

### Audio

| | Model | What it does |
|---|---|---|
| <img src="docs/images/models/MediaPipeSpeechToText.jpg" width="200"> | **MediaPipe Speech to Text** | Turns speech from a mic or audio file into text as you talk, with a ready-made closed-caption image. |
| <img src="docs/images/models/MediaPipeTextToSpeech.jpg" width="200"> | **MediaPipe Text to Speech** | Speaks text in a natural voice (54 voices, 9 languages), from a parameter or any DAT; plays it or outputs it as audio. |
| <img src="docs/images/models/MediaPipeSoundClassifier.jpg" width="200"> | **MediaPipe Sound Classifier** | Recognizes 521 kinds of sound (speech, music, clapping, dogs, sirens, ...) with a trigger when a chosen sound starts. |

The audio models run on the CPU.

## Components

Components build on the models' outputs; they have no model inside (`tox/components/`).

| Component | Input | What it does |
|---|---|---|
| **Mixamo Puppet** | video + a tracks DAT (Holistic or Pose) | Poses a Mixamo character and draws it over the video or on its own. You supply the character (FBX); see the [manual](docs/MANUAL.md#puppets). |
| **Hands Geometry** | MediaPipe Hands' joints DAT | Draws tracked hands as 3D spheres and cylinders (a POP plus a render). Needs TouchDesigner 2025 or later. |
| **Relight** | DAViD Depth + Normals + Matte's TOPs, optionally MediaPipe Hands' tracks DAT | Relights a person with two colored point lights or spotlights that can follow their hands (PBR or simple shading). See [docs/MODELS.md](docs/MODELS.md#relight-componentsrelighttox). |
| **Person Split** | YOLO26 Segmentation's Instances matte and tracks | A cutout and a matte per person (texture arrays), one picked person, a Kinect-style body index and a slots CHOP for instancing. See [docs/MODELS.md](docs/MODELS.md#person-split-componentspersonsplittox). |
| **Depth Parallax** | an image or video + its depth (live from any depth model, or a baked file) | Moves a virtual camera over a flat picture in real time: 2.5D parallax, dolly, depth of field. Inspired by [DepthFlow](https://github.com/BrokenSource/DepthFlow). See [docs/MODELS.md](docs/MODELS.md#depth-parallax-componentsdepthparallaxtox). |

## Demos

`tox/demos/VisionDemo.tox` and `tox/demos/AudioDemo.tox` put every video or audio model on a toggle,
for trying them side by side.

The thumbnails are each model's debug output (video models: over their input, image results beside
it), generated by `tests/td_wrapper_lab.py` from the photos in `docs/images/sources/`. Every video
model also outputs a tracking table and CHOP channels; tracking is ByteTrack-style, in C++ (the
Tracker DAT, see [docs/MODELS.md](docs/MODELS.md#tracking)).

## Use

Drag any `.tox` from `tox/` into a network and wire a video TOP (Video Device In, Movie File In,
...) into it. It starts running right away, and its node shows which model it is.

- **TOP 1**: the debug overlay on a transparent background (or the result image, for segmentation
  and depth). Composite it over **TOP 2**, the input, to see it in place.
- **DAT 1** `tracks`: one row per tracked hand, person, face or object, with a stable `track_id`,
  its box and keypoints in 0–1 coordinates (origin bottom left).
- **CHOP**: the same values as channels (`t1_cx`, `t1_gesture_onset`, ...) plus status and timing.

The parameters are grouped on **Model**, **Tracking**, **Debug** and **About** pages.

Audio models take an audio CHOP instead (Audio Device In for a mic, Audio File In, ...); text to
speech takes text from its **Text** parameter or a DAT. Each one's outputs are listed in
[docs/MODELS.md](docs/MODELS.md#audio-models).

To try models side by side, use `demos/VisionDemo.tox` or `demos/AudioDemo.tox` and switch models on
their **Models** page.

The first run of each ONNX model builds a TensorRT engine in the background (a few minutes, lower
frame rate meanwhile); after that it loads in seconds.

## Troubleshooting

- **"The plugin required for this Custom OP was not found"**: the plugins aren't installed. Check
  that `Documents\Derivative\Plugins\td-native-inference\` contains the `.dll` and `.exe` files,
  then restart TouchDesigner.
- **TouchDesigner warns that plugins were found twice**: there's more than one `td-native-inference`
  install it can see (Documents and a project's `Plugins` folder). Remove one and restart.
- **No sound from text to speech**: **Play Audio** (Output page) uses the default audio device; to
  pick a device, turn it off and wire CHOP 1 into your own Audio Device Out.
- **"Model not found ... Looked for models/... in the project folder and in ..."**: the model isn't
  in the installed `models\` folder. The tox's **Download** page fetches it.
- **ONNX models run on CUDA with a TensorRT warning**: the engine is still building (the node
  shows a **BUILDING TENSORRT ENGINE** card, and **Acceleration** on the Model page says so), or an NVIDIA Background TOP loaded its own TensorRT first in this
  session; see [cpp/OnnxTOP/README.md](cpp/OnnxTOP/README.md).

## Skills for AI agents

If you work on TouchDesigner projects with a coding agent (Claude Code, Codex, Cursor, ...), the
[skills/](skills/) folder teaches it this package:

| Skill | What it covers |
|---|---|
| [td-native-inference](skills/td-native-inference.md) | Picking a model, loading and wiring a tox from Python, reading `tracks` / `joints` / channels, latency, swapping models safely |
| [td-native-inference-setup](skills/td-native-inference-setup.md) | Installing and updating, fetching models, and diagnosing "plugin not found", "Model not found", TensorRT and duplicate-install problems |

For Claude Code, copy one to `~/.claude/skills/<name>/SKILL.md` (every project) or
`<project>/.claude/skills/<name>/SKILL.md` (one project). Other agents have their own folders for
skills or instructions; the files are plain Markdown. They pair well with
[td-http-api](https://github.com/cacheflowe/td-http-api), which lets an agent work in a running
TouchDesigner.

## Development

The repo holds the plugins' C++ sources (`cpp/OnnxTOP`, `cpp/MediaPipeTOP`, `cpp/MediaPipeCHOP`,
the tracker in `cpp/Tracking` and the puppet solver in `cpp/Puppet`; how the puppets work:
[docs/PUPPETS.md](docs/PUPPETS.md)), the builders (`python/`), the debug visualizers (`tox/shared/`) and the dev project
`td-native-inference.toe`. Each model tox is generated from a spec in `wrappers/` by
`python/wrapper_builder.py`, with a node icon from `scripts/build_icons.py`.
[CLAUDE.md](CLAUDE.md) covers building, regenerating and testing; [docs/RELEASING.md](docs/RELEASING.md)
covers releases. Plugin parameters in depth: [cpp/OnnxTOP/README.md](cpp/OnnxTOP/README.md),
[cpp/MediaPipeTOP/README.md](cpp/MediaPipeTOP/README.md).

Building the plugins needs the CUDA Toolkit 12.x, CMake 3.24+, Ninja and an MSVC toolset your CUDA
supports (CUDA before 12.4 needs MSVC v142): run `cpp\OnnxTOP\build.cmd`,
`cpp\MediaPipeTOP\build.cmd`, `cpp\MediaPipeCHOP\build.cmd`, `cpp\Tracking\build.cmd` and `cpp\Puppet\build.cmd`. Models for a source checkout go in
`models/` (see [models/README.md](models/README.md)).

The build lands in `plugins/`, which TouchDesigner scans as the dev project's own Plugins folder. If a
release is also installed in `Documents\Derivative\Plugins\`, the dev project loads two copies of
each operator. `scripts\plugins.ps1` switches between them (close TouchDesigner first):

```
powershell -ExecutionPolicy Bypass -File scripts\plugins.ps1 dev       # move the installed binaries aside; use the project's plugins\ build
powershell -ExecutionPolicy Bypass -File scripts\plugins.ps1 install   # copy the local build into Documents\Derivative\Plugins\td-native-inference\
powershell -ExecutionPolicy Bypass -File scripts\plugins.ps1 status    # show which binaries are installed, set aside and built locally
```

Only the compiled files move. The installed `models\` folder stays where it is; the toxes fill it. `dev` puts the installed binaries in `Documents\Derivative\td-native-inference.disabled\`.
After `install`, TouchDesigner asks you to allow the new DLLs on its next launch. Run `dev` again
before reopening the dev project.

## License

Apache-2.0 (see [LICENSE](LICENSE)). Third-party software and models keep their own licenses,
listed in [NOTICE](NOTICE). YOLO26 is AGPL-3.0 and is not distributed here.
