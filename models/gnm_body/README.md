# GNM Body v4 — converted runtime assets

These files are a **converted derivative** of Google's GNM Body v4 model:

- **Source:** [google/GNM](https://github.com/google/GNM). Weights are from
  `huggingface.co/google/gnm-v4` (`v4_0/gnm_body.npz`, `v4_0/gnm_openxr_head.npz`).
- **License:** Apache License 2.0. Copyright 2026 Google LLC.

## Changes made (Apache-2.0 §4(b))

`scripts/prepare-gnm-body-assets.py` generated these files from the original
models. It made these changes:

- It replaced the body's 383 PCA expression components with the OPENXR_HEAD
  variant's 68 named shapes, moved onto the body's head vertices.
- It kept the four largest skinning weights per vertex.
- It stored the identity and expression bases as float16, without the vertices
  a component does not move.
- It sorted the triangles into material groups and computed vertex normals.
- It added a map from Head model vertices to body vertices.

No geometry was edited by hand. The page loads `gnm_body_core.bin` (13 MB) at
start; `gnm_body_shape.bin` (23 MB: body, hands, eyes) and `gnm_body_face.bin`
(12 MB: face, teeth) load when an identity needs them.
