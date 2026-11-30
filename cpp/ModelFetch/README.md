# modelfetch

`modelfetch.exe` downloads one model's files listed in `models/manifest.json`. It ships next to the plugin DLLs, and a
wrapper tox starts it as a child process when its model is missing (`python/model_download.py`); you can also run it by hand.

    modelfetch.exe --models <dir> --model <id> [--manifest <file>] [--status <file.json>] [--accept] [--check] [--background]

- Streams each file to `<file>.part` with an HTTP Range resume, checks the SHA-256, then renames it. Files already in
  `--models` are skipped. Up to 4 attempts per file.
- `--status` is rewritten about 4 times a second: `{model, state, file, file_index, files, bytes, total, error, pid}`, state
  `queued | downloading | verifying | ready | missing | needs_accept | error`.
- A model with an `accept` entry (AGPL, GPL, non-commercial) needs `--accept`.
- Runs at below-normal CPU priority so a big download and its hash don't compete with TouchDesigner's frames. `--background`
  also lowers disk priority (Windows background mode), but that made a 280 MB download 30x slower, so it is opt-in.
- One instance per model (a named mutex). Exit code: 0 ready, 1 error (or `--check` with files missing), 2 license not
  accepted, 3 already running.

Build: `cpp\ModelFetch\build.cmd` (MSVC v142, static runtime, no CUDA); it copies the exe into `plugins/`.
