> **Superseded (Dec 21, 2026).** This is the original brief, kept for reference. Model conversion is done
> by `scripts/gnm/convert_models.py` (a uv venv; see [GNM.md](GNM.md#setting-it-up)). No character bundle is
> baked: the lab reads `gnm_head.npz` and captures the identity live. The OpenXR expression mapper isn't
> converted yet (see "Next" in [TODO-GNM.md](TODO-GNM.md)).

# GNM Asset & Model Prep (Windows, Python 3.12)

Run these one-time steps outside TouchDesigner to bake a locked-identity GNM Head character bundle and export the runtime inference models for C++ / ONNX Runtime.

## 1. Environment Setup
```powershell
mamba create -n gnm python=3.12 -y
mamba activate gnm
mamba install -n gnm -c conda-forge libllvm-c19 ffmpeg -y

git clone https://github.com
cd GNM
pip install -e ".[all]"
Use code with caution.
• If LLVM-C.dll is not picked up automatically from the Conda environment, set:powershell
\(env:DRJIT_LIBLLVM_PATH = "\)env:CONDA_PREFIX\Library\bin\LLVM-C.dll"
Use code with caution.
• Optional (only if pulling checkpoints from Kaggle): pip install kagglehub.

2. Download & Cache Pretrained Models

Run the repo's image inference example once (run_gmr_on_image.py) and load the OpenXR expression mapper (google/gnm-expression-mapper-v4) so both .tflite models and their metadata.json files are cached locally:
• gmr_head_v4_0 (~1.87 GB fp32 .tflite, expects a 252x252 cropped RGB uint8 ROI).
• gnm-expression-mapper-v4 (2.58 MiB fp32 MLP .tflite, maps 383 PCA expression coefficients to 68 bounded OpenXR blendshapes; note that the 8 eyes_look_* channels are masked to 0.0).
Copy both model.tflite files and their metadata.json files into a clean export/models/ folder.

3. Fit & Lock Identity Once

Capture a short neutral webcam clip (or reference photo) of the subject and run fit_gnm_to_video.py once to extract the fixed identity vector beta. Save beta to disk so runtime tracking never alters head proportions.

4. Export the Static Character Bundle

From GNM Head's model arrays (T, J, I, E, Q, W, p) and your frozen beta, export the following into export/character/:
• Bind-pose mesh (VB): T + sum(beta_i * I_i) as 17,821 x 3 float32 vertices (outer skin, eyeballs, upper/lower teeth, and tongue).
• Topology: Fixed triangle index buffer (and UVs if used).
• 4-joint skeleton (JB): J + sum(beta_i * Q_i) as 4 x 3 float32 joint centers for neck, head, left_eye, and right_eye.
• Skinning data: Joint parent array p and per-vertex skinning weights W.
• Expression deltas: Either the 383 PCA delta buffers E_j or the 68 OpenXR-mapped blendshape deltas (matching whichever output you bind in your puppet solver).

5. Convert .tflite Models to .onnx

powershell
pip install onnx tf2onnx tflite2onnx

# Convert the small OpenXR mapper first
python -m tf2onnx.convert --tflite export/models/expression_mapper.tflite `
  --output export/models/gnm_expression_mapper_v4.onnx --opset 17

# Convert the feed-forward GMR tracker
python -m tf2onnx.convert --tflite export/models/gmr_head_v4_0.tflite `
  --output export/models/gmr_head_v4_0.onnx --opset 17
Use code with caution.
• Verify input/output tensor names, dtypes, shapes, value ranges, and ROI crop/padding settings against each model's metadata.json (matching GMRModel.roi_from_box(...)).
• If gmr_head_v4_0.tflite hits an unsupported TFLite op during conversion, keep gnm_expression_mapper_v4.onnx as ONNX and load gmr_head_v4_0.tflite directly via LiteRT's C API in your C++ runner.

6. Handoff Checklist

• export/models/gmr_head_v4_0.onnx (or .tflite fallback) + metadata.json
• export/models/gnm_expression_mapper_v4.onnx + metadata.json
• export/character/: VB, triangle indices (and UVs), JB, p, W, and expression delta buffers
• Quick parity check: run one sample crop through Python GMRModel and your exported ONNX graph and confirm expression, rotation, and translation outputs match within fp32/fp16 tolerance.
