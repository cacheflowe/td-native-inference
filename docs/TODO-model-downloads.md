# TODO: per-model downloads with progress in the tox

Today `scripts/fetch_models.ps1` fetches every optional model in one go. Goal: each wrapper
downloads only its own model(s) and shows progress in its custom parameters.

## 1. Manifest as data

- `models/manifest.json` (tracked; the model files stay gitignored). One entry per model:
  `files[]` (`path`, `size`, `url`, `sha256`), `license`, `requiresAccept` (AGPL, GPL,
  non-commercial), `bundled` (in the release zip or not), `group` (models sharing files, e.g. the
  three DAViD wrappers download once).
- Move the existing pins out of `fetch_models.ps1` unchanged (same revisions, same hashes).
- `fetch_models.ps1` becomes a thin "download everything" reader of the manifest; keep its
  `-Accept*` / `-Skip*` switches.

## 2. Downloader process

- `python/fetch_model.py <model> [--accept]`, run as a separate process from TD
  (`subprocess.Popen`; never a Python thread inside TD).
- Streams to `<file>.part`, supports resume (Range header; DAViD is 2.3 GB), verifies SHA-256,
  then renames. Skips files already present and valid.
- Writes `build/downloads/<model>.json` after each chunk (throttled ~4/s): `state`
  (`queued|downloading|verifying|ready|error`), `bytes`, `total`, `file`, `error`.
- Must work from a source checkout and from an installed `Plugins/<folder>/` (same models-dir
  resolution as the PS1).

## 3. Wrapper parameters

Added to the spec-driven pages in `python/wrapper_builder.py` (and `wrapper_runtime.py` for the
callbacks), only for wrappers whose model is not bundled:

- `Accept License` toggle, shown only when `requiresAccept`; the download pulse is disabled until on.
- `Download Models` pulse, `Cancel Download` pulse.
- `Model Status` (read-only string) and `Download Progress` (read-only float 0..1, plus a text
  like `120 / 280 MB`).
- Polling: a Timer CHOP / `run(delayFrames=)` loop reads the progress JSON and sets the pars;
  it stops on `ready` / `error`. Try/except, always restores state.
- On `ready`, reload the model path (pulse the plugin's load / reset) so the wrapper works
  without a TD restart. If the model is missing at cook time, set `Model Status` to
  `missing: pulse Download Models` instead of a bare plugin error.

## 4. Rollout

1. Manifest + `fetch_models.ps1` reading it (behavior unchanged; verify hashes match). **Done Nov 29:** `models/manifest.json` (8 models, 15 files, hashes identical to the old script's; shipped in the release zip), the script reads it and has `-DryRun`. Tested with a dry run and a real RVM download into an empty install-style folder.
2. `fetch_model.py` with resume and progress file; test on a small model (RVM, 15 MB), then DAViD.
3. Wrapper pars + polling in the builder; regenerate one wrapper, test in `WrapperLab`
   (`tests/td_wrapper_lab.py`), then all of them.
4. Regenerate the demos (`DEMO = True`), update `release-manifest.json`, README and
   `docs/MODELS.md`.
5. Test a clean install with `tests/run_clean_wrapper.ps1` (no models present, download from
   the tox, model runs).

## Status (Nov 30)

Decided: the downloader is our own code, a C++ process (not a Python thread, not inside the plugin), so it works for
every plugin and can't take TD down; the tox drives it from embedded Python and shows it on the node.

- Step 1 done: `models/manifest.json`, `fetch_models.ps1` reads it (`-DryRun`).
- Step 2 done: `cpp/ModelFetch` (`modelfetch.exe`): WinHTTP, Range resume, SHA-256, status JSON, one instance per model
  (named mutex), exit codes 0 ready / 1 error / 2 license not accepted / 3 already running. Tested: dry run, accept gate,
  resume of a 100 MB partial, a corrupted partial rejected and removed.
- Step 3 done for the ONNX wrappers (`python/model_download.py`, `wrapper_builder._build_download`): each wrapper embeds the
  pinned files its preset uses (DAViD Normals downloads 449 MB, not 2.1 GB), a **Download** page (Accept License or Auto
  Download, Download Model, Cancel Download, Model Status, Download Progress), holds the plugin off (`Modelready`) until the
  files exist, then pulses Reload. The node's viewer becomes a status card (blue DOWNLOADING MODEL with a bar, orange MODEL
  NEEDED, red DOWNLOAD FAILED) and the node is tinted; the icon returns when ready. Tested with the exported
  `PaddleOCR.tox` dropped into a project with two model files missing: started by itself, downloaded, byte-identical,
  loaded, no errors. `auto` in the manifest: permissive and modest downloads start on their own; accept-gated ones start
  when the license is ticked; DAViD waits for Download Model.
- Not done: the audio wrappers (text to speech's Kokoro file: its path is the plugin's default, not in the preset, and
  `_build_audio` has its own load flow); a nested wrapper's detector model (none is downloadable today); the demos (each
  wrapper inside shows its own card; no aggregate button yet); a clean-install test with no models at all
  (`tests/run_clean_wrapper.ps1`); `fetch_models.ps1` could call `modelfetch.exe` instead of Invoke-WebRequest (resume).

## Open questions

- Python subprocess vs. a native downloader in OnnxTOP (WinHTTP, own thread): the native route
  avoids a Python dependency in the wrapper but is more C++ work.
- Should the demos (VisionDemo / AudioDemo) expose one aggregate download button, or leave it to
  each wrapper?
- Proxy / offline installs: allow a `models/` folder dropped in by hand (already works; keep it).
