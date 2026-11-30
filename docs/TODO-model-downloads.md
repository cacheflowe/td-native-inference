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

## Open questions

- Python subprocess vs. a native downloader in OnnxTOP (WinHTTP, own thread): the native route
  avoids a Python dependency in the wrapper but is more C++ work.
- Should the demos (VisionDemo / AudioDemo) expose one aggregate download button, or leave it to
  each wrapper?
- Proxy / offline installs: allow a `models/` folder dropped in by hand (already works; keep it).
