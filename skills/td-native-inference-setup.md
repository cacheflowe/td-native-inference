---
name: td-native-inference-setup
description: Install, update and troubleshoot td-native-inference, the native ML operators for TouchDesigner (OnnxTOP, MediaPipeTOP, MediaPipe audio CHOP, Tracker DAT, Puppet CHOP and the model .tox files built on them). Use when installing or updating the package, fetching its models, or when one of its toxes shows "plugin required for this Custom OP was not found", "Model not found", runs on CUDA instead of TensorRT, is slow on first run, warns about duplicate plugins, or crashes.
---

# td-native-inference: install and troubleshooting

td-native-inference is a set of C++ TouchDesigner plugins plus ready-made `.tox` wrappers (one per
model). The toxes contain **Custom OPs** (`OnnxTOP`, `MediapipeTOP`, `MediapipeaudioCHOP`,
`TrackerDAT`, `PuppetCHOP`) that TouchDesigner registers from a Plugins folder at startup. A tox on its
own does nothing: the plugin folder has to be installed. Most problems are an install problem.

Repository and releases: https://github.com/cacheflowe/td-native-inference. User docs inside the
release: `README.md`, `docs/MANUAL.md` (section 8 is troubleshooting), `docs/MODELS.md`.

## What needs a person

You can check, copy, download and explain. These steps belong to the user; ask, don't do them silently:

- **Restarting TouchDesigner.** Plugins only load at startup. Ask the user to save and restart; never
  kill a TD process yourself (unsaved work, and a show machine may be live).
- **Clicking Allow.** On the first launch after an install or update, TD asks permission to load each
  DLL. Only the user can click it.
- **Accepting model licenses.** `fetch_models` asks before YOLO26 (AGPL-3.0), Robust Video Matting
  (GPL-3.0), DAViD and DepthART (non-commercial weights). Don't pass the `-Accept*` switches unless the
  user has said yes to that specific license; they carry obligations for a distributed or commercial
  project.

## Requirements

- **Windows 10 or 11 with an NVIDIA GPU** and a recent driver (CUDA 12 support). There is no macOS or
  AMD/Intel GPU build. The MediaPipe models run on the CPU but their plugins still ship in the same
  Windows-only package.
- **TouchDesigner 2025.32302 or later, installed with the "Public ONNX" option** of the installer. The
  ONNX models load TD's own `onnxruntime.dll`, CUDA, cuDNN and TensorRT from TD's `bin\` folder; the
  package ships none of them. Without that option the ONNX toxes fail to load; the MediaPipe ones still
  work.

## A correct install

```
Documents\Derivative\Plugins\td-native-inference\
    OnnxTOP.dll  onnxtop_tool.exe          (the .exe must sit next to OnnxTOP.dll: it builds TensorRT engines)
    MediaPipeTOP.dll  MediaPipeCHOP.dll  libmediapipe.dll   (libmediapipe.dll next to both)
    TrackerDAT.dll  PuppetCHOP.dll
    fetch_models.cmd  fetch_models.ps1
    models\mediapipe\  models\onnx\<model>\  models\asr\  models\tts\
```

The `tox\` folder from the zip goes anywhere (next to the user's projects is usual); toxes find their
models through the plugin folder, not their own location.

**Alternative:** a `Plugins\td-native-inference\` folder next to a show's `.toe` (portable show
machine). Use one location per machine, never both: TD loads two copies of each operator and warns.

## Install steps

1. Download `td-native-inference-vX.Y.Z.zip` from the GitHub Releases page; extract it.
2. Copy its `td-native-inference` folder into `Documents\Derivative\Plugins\` (create `Plugins` if
   missing). Resolve Documents with `[Environment]::GetFolderPath('MyDocuments')`; it is often
   redirected to OneDrive, so don't assume `C:\Users\<name>\Documents`.
3. Optional models, from the installed folder: `fetch_models.cmd` (double-click) or
   `powershell -ExecutionPolicy Bypass -File fetch_models.ps1`. It downloads pinned, SHA-256-checked
   files and skips ones already present:

   | Model | Toxes | Size | License |
   |---|---|---|---|
   | YOLO26 | Yolo26Detect / Seg / Pose, and MediaPipeHolisticGPU (finds people with it) | ~90 MB | AGPL-3.0, asks |
   | Robust Video Matting | RVM | ~15 MB | GPL-3.0, asks |
   | Kokoro voice | MediaPipeTextToSpeech | ~280 MB | Apache-2.0 |
   | DAViD | DAViDNormals / Matte / Human | ~2.3 GB | MIT, asks (size) |
   | DepthART | DepthART | ~24 MB | non-commercial, asks |
   | Depth Anything 3 | DepthAnything3 | ~413 MB | Apache-2.0 |

   Switches: `-AcceptAgpl -AcceptGpl -AcceptDavid -AcceptDepthArt` (only with the user's consent),
   `-SkipYolo -SkipRvm -SkipKokoro -SkipDavid -SkipDepthArt -SkipDepthAnything3`. The prompts use
   `Read-Host`, so from a non-interactive agent shell either pass the switches the user agreed to plus
   `-Skip*` for the rest, or ask the user to double-click `fetch_models.cmd`.
4. Ask the user to restart TD and click **Allow** for each DLL.
5. Drag a tox from `tox\` into a network, wire a video TOP in, and check it (below).

**Updating:** replace the plugin folder, but keep (or re-fetch) the downloaded models:
`models\tts\`, `models\onnx\yolo26\`, `models\onnx\rvm\`, `models\onnx\david\`,
`models\onnx\depthart\`, `models\onnx\depth-anything-v3\`. Replace the toxes in the user's projects
too: each tox expects the plugins of its own version (its **About** page, parameter `Version`). Old
`trt_cache\` folders can stay; a changed model builds a new engine anyway.

## Checking from a shell (PowerShell, TD may be running)

```powershell
$docs = [Environment]::GetFolderPath('MyDocuments')
$pkg  = Join-Path $docs 'Derivative\Plugins\td-native-inference'
Get-ChildItem $pkg -File | Select-Object Name, Length, LastWriteTime        # the DLLs and the .exe
Get-ChildItem (Join-Path $docs 'Derivative\Plugins') -Recurse -Filter OnnxTOP.dll | Select-Object FullName   # more than one = duplicate install
Get-ChildItem $pkg\models -Recurse -Filter *.onnx | Select-Object FullName  # fetched models
# TouchDesigner installs, and whether each has the Public ONNX runtime:
Get-ChildItem 'C:\Program Files\Derivative' -Directory | ForEach-Object { "$($_.Name)  onnx=$(Test-Path (Join-Path $_.FullName 'bin\onnxruntime.dll'))" }
```

Also look for a `Plugins\` folder next to the user's `.toe` (a second install) and for the package's
DLLs copied anywhere else on TD's plugin search path.

## Checking from inside TouchDesigner (Python)

With a bridge into the running TD (for example td-http-api) or in the Textport:

```python
import os
print(app.build, os.path.exists(app.binFolder + '/onnxruntime.dll'))   # TD build, Public ONNX present
w = op('/project1/MediaPipeHands1')            # the wrapper COMP
inner = w.op('inference')                      # the plugin node inside every model tox
print(inner.OPType if inner else 'no inference node', w.par.Version.eval())
print(inner.errors(), inner.warnings())        # the plugin's own message, e.g. "Model not found ..."
ch = w.op('out_channels')
print({n: ch[n].eval() for n in ('loaded', 'loading', 'tensorrt', 'trt_building', 'infer_ms') if ch[n] is not None})
```

`inner.OPType` is the Custom OP type (`OnnxTOP`, `MediapipeTOP`, `MediapipeaudioCHOP`). If the
plugin isn't registered, the node is a placeholder and `errors()` says the plugin wasn't found.
Middle-click an OnnxTOP node for its info popup: ORT version and path, the active execution provider,
input/output shapes and recent ONNX Runtime log lines.

## Symptoms

| Symptom | Cause | Fix |
|---|---|---|
| "The plugin required for this Custom OP was not found", or a blank node | Plugins not installed, installed somewhere TD doesn't scan, TD not restarted, or Allow declined | Check the folder layout above; restart TD; click Allow (declined? just restart, TD asks again) |
| TD warns plugins were found twice | Two installs visible (Documents and a `Plugins\` next to the `.toe`, or a renamed copy) | Keep one, restart |
| "Could not load ...\onnxruntime.dll" | TD installed without Public ONNX, or a TD build older than 2025.32302 | Reinstall TD with the Public ONNX option |
| "onnxruntime.dll X does not provide ORT API version N" | TD's bundled ORT is older than the plugin expects | Update TouchDesigner |
| "Model not found ... Looked for models/... in the project folder and in ..." | The model wasn't fetched (YOLO26, RVM, DAViD, DepthART, Depth Anything 3, Kokoro), or the update dropped `models\` | Run `fetch_models`, then pulse **Reload** on the tox |
| Slow or low frame rate for the first minutes, then fine | TensorRT engine building in the background (`trt_building` = 1) | Wait. A few minutes per model; Depth Anything 3 20+ min. Cached in `trt_cache\` next to the model |
| `tensorrt` stays 0, a warning about running on CUDA | Engine still building; or an NVIDIA Background TOP (or anything else loading its own TensorRT) cooked first this session; RVM is CUDA by design | Restart TD and let the ONNX tox cook first, or avoid that TOP |
| Each new **Dynamic Size** (`Dynamicsize1/2`) value is slow again | Every input size is its own TensorRT engine | Pick a size and keep it |
| GPU memory stays high after turning models off | Expected for **Unload After** seconds (default 30) | Pulse **Unload**, or lower **Unload After** (0 = never unload) |
| A tox from another release misbehaves or lacks parameters | Tox and plugin versions differ | Use the toxes from the same release as the installed plugins |
| No sound from Text to Speech | **Play Audio** uses the default device | Turn it off and wire CHOP 1 into an Audio Device Out |
| Overlay trails the image | Result is from an older frame (`result_delay` > 0) | Turn **Wait for Result** on, or use a Cache TOP (see the usage skill) |
| TD crashes when an ONNX tox that is running and feeding a live network is deleted | A known teardown crash | Never delete a running wrapper: cut its outputs, **Active** off, pulse **Unload**, set its cooking off, delete it some frames later (or leave it off). `onnxtop-lifecycle.log` next to `OnnxTOP.dll` shows the last stage a crash reached; include it in a report |

A corrupted engine cache (TD killed mid-build, a driver update) can make a model fail to load or
misbehave: close TD, delete that model's `trt_cache\` folder, and let it rebuild.

## Don't

- Don't copy `onnxruntime.dll`, cuDNN or TensorRT DLLs into the plugin folder or onto PATH. The plugin
  loads TD's own from TD's `bin\` and ignores PATH on purpose.
- Don't separate `onnxtop_tool.exe` from `OnnxTOP.dll`, or `libmediapipe.dll` from the MediaPipe DLLs.
- Don't hand-edit a model tox to fix it; they are generated, and a newer tox from the same release is
  the fix.
- Don't run heavy Python on a background thread inside TD to work around a slow load. The plugins
  already load and run models off the main thread.
