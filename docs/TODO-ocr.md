# OCR Completion & Follow-Up Plan

## Current State (as of Nov 25, 2026)

PP-OCRv5 mobile OCR is already implemented in C++ and built into `plugins/OnnxTOP.dll` (Nov 23, currently uncommitted in the working tree), with models downloaded in `models/onnx/paddleocr/`:

- **C++ pipeline:**
  - `cpp/OnnxTOP/src/TextOcr.h` / `TextOcr.cpp`: CPU DB post-processing (`dbBoxes`, `sortReadingOrder`, `cropRect`) and greedy `ctcDecode` / `loadDictionary`.
  - `cpp/OnnxTOP/src/OcrRunner.h` / `OcrRunner.cpp`: Reads back the detector probability map `[1, 1, H, W]`, crops rotated text boxes on GPU via `launchCropPreprocess`, batches through the recognizer `[B, 3, 48, W]`, and decodes text.
  - `cpp/OnnxTOP/src/OnnxTOP.h` / `OnnxTOP.cpp`: `ModeOcr` (`"ocr"`), **OCR** parameter page (`Ocrrecmodel`, `Ocrdict`, `Ocrrecwidth`, `Ocrbatch`, `Ocrthresh`, `Ocrboxthresh`, `Ocrunclip`, `Ocrminconf`), companion recognizer loading/TensorRT upgrade, and Info DAT output (`id, class, conf, u1, v1, u2, v2, text, angle, box_conf, tl_u, tl_v, tr_u, tr_v, br_u, br_v, bl_u, bl_v`).
  - `cpp/OnnxTOP/tools/onnxtop_tool.cpp`: `--ocr` CLI mode.
- **Spec, docs, & manifest:**
  - `wrappers/PaddleOCR.json`, `scripts/fetch_models.ps1`, `release-manifest.json`, `tests/td_wrapper_lab.py` (`'PaddleOCR': 'text.jpg'`), `scripts/lab/ocr_reference.py`, `docs/MODELS.md`, `models/README.md`, `cpp/OnnxTOP/README.md`, and `TODO.md`.
- **Gap:** `tox/PaddleOCR.tox` has not been generated yet, `tox/demos/VisionDemo.tox` may need regenerating with it, and the Nov 23 OCR work is uncommitted.

---

## Phase 1: Build, Verify, and Baseline-Commit `PaddleOCR.tox`

1. **Check the running TD bridge:** `GET http://127.0.0.1:3031/server-info` (check `label` per `CLAUDE.md`, since other TD apps may run bridges on 3031–3040).
2. **Generate the wrapper and demos:**
   - Run `scripts/build_wrappers.py` via `POST /run` (first for `PaddleOCR`, and with `DEMO = True` to update `tox/demos/VisionDemo.tox`).
   - Verify `tox/PaddleOCR.tox` exists on disk.
3. **Verify end-to-end:**
   - Run `tests/td_wrapper_lab.py` via `POST /run` on `PaddleOCR` (`docs/images/sources/text.jpg`) and inspect `build/wrapper-lab.json`.
   - Run `tests/run_clean_wrapper.ps1` on `PaddleOCR.tox` to confirm a clean TD process loads and cooks it.
   - Optionally run `onnxtop_tool.exe --ocr` on a test frame to confirm CLI parity.
4. **Commit** the Nov 23 OCR implementation + generated `tox/PaddleOCR.tox` + updated `VisionDemo.tox` before starting new features.

---

## Phase 2: Text Labels on `DebugBB`

Per `TODO.md` and `CLAUDE.md`:

1. Edit the shared `tox/shared/DebugBB.tox` (never an instance) to check whether the incoming tracks DAT has a `text` column.
2. When `text` is present and non-empty, render the decoded string above/inside each bounding box (`u1, v1, u2, v2`), keeping existing behavior unchanged when `text` is absent.
3. Re-test `PaddleOCR` in `/project1/WrapperLab` and `VisionDemo` via the bridge to confirm legible overlays and low cook overhead.

---

**Done Nov 29 (interim):** the wrapper's `debug_table` Script DAT (spec key `debug_adapter: ocr`) turns the raw OCR rows into the tracker's columns, so DebugBB draws a colour box and the text with its confidence per line. DebugBB (shared tox, `scripts/lab/debugbb_quads.py` added the layer) draws each line as a quad through its four corners when the table has `tl_u..bl_v`, so rotated text gets a tight rotated box; other wrappers are unchanged. A label colour readable on light images is still open (the white labels are DebugBB's for every detector). Measured Nov 29: 5.5 ms per cook with TensorRT (detector 1.2, recognizer 1.4, decode 3.75; 5 lines, 1280x720).

## Phase 3: Line Tracking (Hold Text Steady)

Currently `PaddleOCR` has no tracking—rows are per-frame reading order, so box IDs and text flicker on live video.

1. **Extend `TrackerDAT` (`cpp/Tracking/`):** `TrackerDAT` box mode already tracks `u1, v1, u2, v2` by IoU/distance. Extend it (or add an OCR tracking option) to carry through extra columns (`text`, `angle`, `box_conf`, `tl_u..bl_v`) and optionally smooth/debounce `text` (e.g., hold the previous string across transient low-confidence reads or brief dropouts).
2. **Update `wrappers/PaddleOCR.json`:** Wire `kind: "boxes"` through `TrackerDAT` if not already enabled, and expose any text-hold/smoothing parameters on the wrapper's Tracking page.
3. **Add a tracking replay fixture** under `tests/data/tracking/` and verify with `tests/test_tracking_replay.py`.

---

## Phase 4: Multi-Language Presets

`OnnxTOP` already supports swapping `Ocrrecmodel` + `Ocrdict` while sharing `PP-OCRv5_mobile_det.onnx` (`docs/MODELS.md`).

1. **Select target languages** from `monkt/paddleocr-onnx` (e.g., English, Latin, Chinese, Japanese/Korean, Cyrillic) and pin their `rec.onnx` + `dict.txt` SHA-256 hashes in `scripts/fetch_models.ps1` (opt-in flags or on-demand so the base zip stays ~13 MB).
2. **Add a Language menu** in `PaddleOCR` (via `python/wrapper_builder.py` / `wrappers/PaddleOCR.json`) that sets `Ocrrecmodel` and `Ocrdict` together, while still allowing custom paths.
3. **Rebuild** `tox/PaddleOCR.tox` and `tox/demos/VisionDemo.tox`, and document the presets in `docs/MODELS.md` and `models/README.md`.

---

## Phase 5: Optional Performance & Quality Follow-Ups (Only If Needed)

- **Reduce CPU read-back cost:** In `cpp/OnnxTOP/README.md`, read-back + `dbBoxes` is `3.5 ms` of the `7.5 ms` total at `960x544`. If larger `Dynamic Size` values are needed for small text, consider thresholding/downsampling on CUDA before read-back or adding a `Recognize Interval` (like `Classifyinterval` in `ModeCrops`).
- **Rotated box visualization:** `DebugBB` draws axis-aligned `u1..v2`, while `OnnxTOP` also outputs `tl_u..bl_v` and `angle`; optionally draw rotated quads when `tl_u` is present.

---

## Repo Rules to Keep in Mind

- **Never delete a running ONNX wrapper** wired to a live network directly—use `wrapper_builder.remove(comp)` (`CLAUDE.md`).
- **Regenerate demos** (`DEMO = True` in `scripts/build_wrappers.py`) whenever `PaddleOCR.json` changes.
- **Bridge calls** require compact stdout (`build/*.json` for large outputs) and separate `/run` calls when waiting on multi-frame cooks or TensorRT builds.
