# How models download themselves

A model tox whose model file isn't on disk downloads it by itself. Nothing is installed by hand,
and the node says what is going on: a **DOWNLOADING MODEL** panel with a progress bar over the top half of its icon until the
model is ready, then the model loads and the panel goes away.

This page explains the pieces, what the user sees, and how to add a model. The plan and the open items are in
[TODO-model-downloads.md](TODO-model-downloads.md).

## The pieces

```
models/manifest.json          what can be downloaded: URLs, sizes, SHA-256, licenses, which wrappers use it
        │  (a wrapper's slice of it is embedded in its tox at build time)
        ▼
tox (wrapper)                 python/model_download.py + the Download page + a status card
        │  starts, polls, shows
        ▼
plugins/modelfetch.exe        cpp/ModelFetch: the downloader, its own process
        │  writes
        ▼
%TEMP%\td-native-inference\<id>.json     status: state, bytes, total, file, error
```

| Piece | Where | Job |
|---|---|---|
| Manifest | `models/manifest.json` (tracked; the model files are gitignored) | One entry per model: `files[]` (`path`, `size`, `url`, `sha256`), `license`, `wrappers`, `bundled`, `auto`, `accept`, `skip_switch`. Every file is pinned to a revision and a hash, so a download is the file the tox was tested with. |
| Downloader | `cpp/ModelFetch` → `modelfetch.exe`, built by `cpp\ModelFetch\build.cmd`, ships next to the plugin DLLs | Streams each file, resumes, verifies, renames. A separate process, so a slow network or a 2 GB hash can't stall or crash TouchDesigner. |
| In-tox module | `python/model_download.py`, embedded in each wrapper as the `model_download` DAT | Checks for the files, starts and polls the downloader, drives the Download page and the node's card. Does no heavy work: file existence checks, one `Popen`, one small JSON read per poll. |
| Builder | `python/wrapper_builder.py`: `_model_entry`, `_build_download`, `_wire_download_viewer` | At build time embeds this wrapper's files (`model_manifest` DAT), builds the page, the callbacks and the card. |
| Batch script | `scripts/fetch_models.ps1` | Reads the same manifest to download everything ahead of time (`-DryRun` lists what is missing). |

## What a wrapper downloads

Each wrapper embeds only the files **its own preset points at**, so DAViD Normals downloads 449 MB, not all 2.1 GB of DAViD.
`_model_entry` matches the preset's `models/...` values to the manifest's file paths, and also takes an ONNX external-data
file named `<model>_data` (Depth Anything 3's `model.onnx_data`). A wrapper with no match (the models in the release zip,
MediaPipe's) gets no download page and no card.

The wrapper's download id is `<model id>.<wrapper name>`, for example `david.davidnormals`, so two wrappers of one model
don't share a status file.

## What the user sees

The **Download** page on the tox:

| Parameter | |
|---|---|
| Accept License | Only on models with a restrictive license (YOLO26 AGPL-3.0, RVM GPL-3.0, DepthART non-commercial weights). The par's help shows the terms. **Ticking it starts the download.** |
| Auto Download | Only on models that start on their own (on by default). Off: pulse Download Model. |
| Download Model | Starts (or resumes) the download. |
| Cancel Download | Stops it. The `.part` file stays, so the next start resumes. |
| Model Status | One line: what is happening, bytes, which file. |
| Download Progress | 0 to 1. |
| Model Ready | Read-only. Off while the model is missing. |
| Viewer State | Read-only. 0 icon, 1 downloading, 2 needs a click, 3 failed. |

The node itself (in the network, where the icon is):

| Panel | When |
|---|---|
| Blue **DOWNLOADING MODEL**, status text, a progress bar | Downloading or checking the hash. |
| Orange **MODEL NEEDED** | The model is missing and needs a click: tick Accept License, or pulse Download Model. |
| Red **DOWNLOAD FAILED** | Network error, checksum mismatch, or the downloader missing. The text says why. Pulse Download Model to retry. |
| Purple **BUILDING TENSORRT ENGINE** | An ONNX model's first run: the engine builds in the background (the time so far); the model runs on CUDA meanwhile. |
| The usual icon | Model ready. |

The panel is drawn like the icon's Engine / Package rows (dark, a thin border, an accent bar in the state's colour) over the
top half of the icon, its diagram, so the tox's name and rows stay readable. It is a small network of TOPs composited over the
icon (`dl_card`, its last input the icon) behind a Switch TOP (`viewer_switch`: input 0 the icon, input 1 `dl_card`); the Switch
only cooks the card while it is shown.

### Which models start on their own

`auto` in the manifest, plus the license:

| Model | Behaviour |
|---|---|
| NeuFlow v2, PaddleOCR, Depth Anything 3, Kokoro | `auto`: start by themselves when the model is missing (permissive license, modest size) |
| YOLO26, RVM, DepthART | Start when **Accept License** is ticked |
| DAViD | Waits for **Download Model** (2.3 GB) |

## What happens, step by step

1. **The tox loads** (`model_start` Execute DAT: `onCreate`, `onStart`). `check()` looks for each of the wrapper's files in
   `<project>/models/`, then in `models/` next to `modelfetch.exe` (the folder the plugins load from). That is the same
   order OnnxTOP uses to resolve `models/...`.
2. **All there:** `Model Ready` on, nothing else happens. The icon stays.
3. **Missing:** the plugin's `Active` is `parent().par.Active and parent().par.Modelready`, so with `Modelready` off it
   doesn't try to load (no "model not found" errors). The card appears.
4. If the download is allowed (see above), `begin()` writes the embedded manifest slice to
   `%TEMP%\td-native-inference\<id>.manifest.json` and starts
   `modelfetch.exe --models <dest> --model <id> --manifest ... --status <id>.json [--accept]` with no window.
5. **Polling:** every 12 frames `poll()` reads the status JSON and updates the page and the card. It reschedules itself with the
   DAT object as the `run()` argument, not a path, so renaming the tox after dropping it in doesn't break it.
6. **Done:** `check()` finds the files, `Modelready` goes on, the plugin gets `Reload` and loads the model, the tint and the icon
   return. A tox you dropped in is already Active (its `start_state` onCreate), so it starts running by itself; switch
   Active off during the download and it stays off. The first run of an ONNX model then shows the TensorRT build card
   (`wrapper_runtime.card_state` state 4) until its engine is cached.

Inside VisionDemo and AudioDemo a model that is off doesn't cook, so its check can't run when the demo loads: turning
the model's toggle on runs it (`model_controls.check_model`).

Where the files go (`destination`): into the checkout's `models/` when the exe is the checkout's `plugins/modelfetch.exe`,
else `models/` next to the exe (an installed `Documents/Derivative/Plugins/<folder>/models/`). Both are where OnnxTOP looks.

The downloader is found in `<project>/plugins`, then `Documents/Derivative/Plugins/<folder>/` (the Documents folder is asked
from Windows, so a OneDrive-redirected one works).

## The downloader

```
modelfetch.exe --models <dir> --model <id> [--manifest <file>] [--status <file.json>] [--accept] [--check] [--background]
```

- Streams each file to `<file>.part`, appending from the part's size with a `Range` request (a server that ignores it restarts
  the file; a 416 restarts it too). Up to 4 attempts per file, with a growing pause.
- When a file is complete it computes the SHA-256 and compares it to the manifest's. A mismatch deletes the `.part` and fails,
  so nothing wrong is ever installed. Then it renames the part into place.
- Files already present are skipped (by existence, like the PowerShell script; a 2 GB file isn't re-hashed on every start).
- Status states: `queued`, `downloading`, `verifying`, `ready`, `missing` (`--check`), `needs_accept`, `error`. The file is
  rewritten about 4 times a second, atomically (write a temp file, replace).
- Exit code: 0 ready, 1 error, 2 license not accepted, 3 another `modelfetch` already runs this model (a named mutex per id).
- Runs at below-normal CPU priority so a big download doesn't compete with TouchDesigner's frames. `--background` adds Windows'
  background mode (lower disk priority too); it made a 280 MB download 30 times slower, so it is opt-in.

Measured: a 281 MB file (Kokoro) downloads in about 3 s here, a 100 MB partial resumes and completes with the right hash, a
corrupted partial is rejected and deleted.

It has no dependencies (WinHTTP and BCrypt from Windows, a small JSON parser of its own) and a static runtime, so it starts on a
machine without the VC++ redistributable.

## Adding a model

1. **Get the file's hash and size** (pin the URL to a revision, not `main`):
   `python -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" model.onnx`
2. **Add it to `models/manifest.json`**: a new model entry, or a file on an existing one. Fields: `id`, `name`, `wrappers`
   (wrapper names), `license`, `bundled` (in the release zip), `auto` (starts by itself), `accept` (`switch`, `prompt`,
   `terms` for AGPL, GPL or non-commercial models: the tox shows Accept License and the user must agree first; without
   `terms` it is only `fetch_models.ps1`'s prompt before a large download, as for DAViD), `skip_switch`, `files`. If you add a switch for
   `fetch_models.ps1`, add the `param` there too.
3. **Point the wrapper's spec at it**: the `preset` `Model` value (and any others, like OCR's recognizer and dictionary) must
   be `models/<the manifest path>`. A file a parameter can be switched to (Speech to Text's Whisper) goes in the spec's
   `download_files`: it is embedded too, and only the files the plugin's parameters point at download.
4. `python -m unittest tests.test_model_manifest`: the manifest is well formed, every listed wrapper exists and finds its files,
   DAViD Normals gets one file, an ONNX data file travels with its model.
5. **Regenerate the wrappers and the demos** (`scripts/build_wrappers.py` with `DEMO = True`), so the tox embeds the new list.
6. Only models under about 20 MB go in the release zip (`release-manifest.json`); the rest download. Files we convert
   ourselves (Depth Clean's Any2Full) are attached to this repo's `models-v1` GitHub release and pinned there.
   `models/README.md` lists sources and licenses.

## Testing

- `fetch_models.ps1 -DryRun` against an empty install-style folder shows everything that would download.
- Move a model file aside, then load the exported tox (`tox/<Name>.tox`) into a project and watch it: the card, the status text,
  then Model Ready. This is how PaddleOCR was tested. The files came back byte-identical.
- `tests/test_model_manifest.py` (no TouchDesigner needed).

## Not done yet

- **Text to speech (Kokoro):** the audio wrappers take their model path from the plugin's own default, not the spec's preset, and
  have their own load flow, so MediaPipe Text to Speech has no Download page yet. `fetch_models.cmd` still works for it.
- **The demos** (VisionDemo, AudioDemo) show each wrapper's own card; there is no one button that downloads everything.
- **A clean-install test** with no models at all (`tests/run_clean_wrapper.ps1`).
- `fetch_models.ps1` still downloads with `Invoke-WebRequest` (no resume); it could call `modelfetch.exe`.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Red card: "modelfetch.exe was not found" | Install the release (it ships the exe), or build `cpp/ModelFetch`. It must sit in `<project>/plugins` or `Documents/Derivative/Plugins/<folder>/`. |
| Red card: "checksum mismatch" | The download was damaged or the upstream file changed. The partial file was deleted; pulse Download Model to retry. A changed upstream means the manifest's pin is stale. |
| Orange card and nothing happens | The license isn't accepted, or Auto Download is off, or the model waits for a click (DAViD). Read the status line. |
| "Downloader exited with code ..." | Run `modelfetch.exe` by hand with the same arguments (see the manifest copy in `%TEMP%\td-native-inference\`); it prints the error. |
| Stuck at a percentage | Offline or a proxy that WinHTTP can't use; the status file in `%TEMP%\td-native-inference\<id>.json` shows `bytes`. Cancel and retry. |
| TensorRT builds for minutes after the download | Normal for the first run of a model: it runs on CUDA meanwhile (see the plugin READMEs). |
