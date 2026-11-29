# Downloads the models that aren't in the release zip into the installed models\ folder:
#
#   YOLO26 (Yolo26Detect / Yolo26Seg / Yolo26Pose)  AGPL-3.0, so not bundled; asks first. ~90 MB.
#   Robust Video Matting (RVM)                      GPL-3.0, so not bundled; asks first. ~15 MB.
#   Kokoro-82M (MediaPipeTextToSpeech)              Apache-2.0; left out of the zip for size. ~280 MB.
#   DAViD (DAViDNormals / Matte / Human)           MIT; left out of the zip for size; asks first. ~2.3 GB.
#   DepthART (DepthART)                             Non-commercial weights (trained on CC BY-NC output); asks first. ~24 MB.
#   Depth Anything 3 Base (DepthAnything3)          Apache-2.0; left out of the zip for size. ~413 MB.
#   NeuFlow v2 (NeuFlowV2)                          Apache-2.0; already in the zip, so only a source checkout downloads it. ~42 MB.
#   PaddleOCR PP-OCRv5 (PaddleOCR)                  Apache-2.0; already in the zip, so only a source checkout downloads it. ~13 MB.
#
# Every file is pinned (a Hugging Face revision, or DAViD's release URL) and checked by SHA-256: the same files the toxes
# were tested with. Files already present are skipped. No Python needed.
#
#   powershell -ExecutionPolicy Bypass -File fetch_models.ps1 [-AcceptAgpl] [-AcceptGpl] [-AcceptDavid] [-AcceptDepthArt] [-SkipYolo] [-SkipRvm] [-SkipKokoro] [-SkipDavid] [-SkipDepthArt] [-SkipDepthAnything3] [-SkipNeuFlow] [-SkipPaddleOcr]
param(
	[switch] $AcceptAgpl,
	[switch] $AcceptGpl,
	[switch] $SkipYolo,
	[switch] $SkipRvm,
	[switch] $SkipKokoro,
	[switch] $AcceptDavid,
	[switch] $SkipDavid,
	[switch] $AcceptDepthArt,
	[switch] $SkipDepthArt,
	[switch] $SkipDepthAnything3,
	[switch] $SkipNeuFlow,
	[switch] $SkipPaddleOcr
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'	# Invoke-WebRequest's progress bar slows downloads a lot

# In the source checkout (scripts\, next to cpp\) or installed (Documents/Derivative/Plugins/...).
# Not keyed on OnnxTOP.dll: scripts\plugins.ps1 dev moves the installed binaries out.
$checkout = Split-Path $PSScriptRoot -Parent
if (Test-Path (Join-Path $checkout 'cpp\OnnxTOP')) {
	$models = Join-Path $checkout 'models'
} else {
	$models = Join-Path $PSScriptRoot 'models'
}

$yolo = @(
	@{ path = 'onnx\yolo26\yolo26s.onnx'; size = 38239663
	   url = 'https://huggingface.co/onnx-community/yolo26s-ONNX/resolve/37669b009f416cb1df28751257d6ec5f8e4b4e20/onnx/model.onnx'
	   sha256 = 'c72bc5ad4e7f7c87666a051d0f01fc02d084688c1ca78e825031827a0590efb1' },
	@{ path = 'onnx\yolo26\yolo26s-seg.onnx'; size = 41911848
	   url = 'https://huggingface.co/zwh20081/yolo26-onnx/resolve/08680d55d85937d5b759a9926fd2b1378d413c74/yolo26s-seg.onnx'
	   sha256 = '66e12271280d46570f6afb3da87521b2392848a52ce27223dcfc801847b07c67' },
	@{ path = 'onnx\yolo26\yolo26n-pose.onnx'; size = 12081961
	   url = 'https://huggingface.co/onnx-community/yolo26n-pose-ONNX/resolve/8a9197eeec75fdb4953322a455126ca6d9780b41/onnx/model.onnx'
	   sha256 = '6ca5dc9681e0305708085715427f50779c761d5abfddaa0c38ac7c2d89b56085' }
)
$rvm = @(
	@{ path = 'onnx\rvm\rvm_mobilenetv3_fp32.onnx'; size = 14975696
	   url = 'https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx'
	   sha256 = '88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828' }
)
$kokoro = @(
	@{ path = 'tts\kokoro_int8_fp16.litertlm'; size = 294783298
	   url = 'https://huggingface.co/litert-community/Kokoro-82M/resolve/33ad69fec6c4d9eb10a547aaf9a8c63e7c446a56/kokoro_int8_fp16.litertlm'
	   sha256 = 'e7b931ee5d4b7104012a838c9eee240d19ea69cb3ca269041a3274f83dbb7fa1' }
)

$davidUrl = 'https://facesyntheticspubwedata.z6.web.core.windows.net/iccv-2025/models'
$david = @(
	@{ path = 'onnx\david\normal-model-vitb16_384.onnx'; size = 449232211; url = "$davidUrl/normal-model-vitb16_384.onnx"
	   sha256 = '3d37ecc812b6b50a09c514f3c8c8ad95da5cd6ae9b68c425bc52f1c9cd78c344' },
	@{ path = 'onnx\david\foreground-segmentation-model-vitb16_384.onnx'; size = 449231719; url = "$davidUrl/foreground-segmentation-model-vitb16_384.onnx"
	   sha256 = '2bf71a4756fb4356d98d07fa4a284120a6a08a1b0989d90c01067ef6dd6c489d' },
	@{ path = 'onnx\david\multi-task-model-vitl16_384.onnx'; size = 1380619058; url = "$davidUrl/multi-task-model-vitl16_384.onnx"
	   sha256 = 'cf993e33ac7d6acac642c59b1512bdf97cd576975e93fe5c9697f3425023b6c1' }
)
$depthart = @(
	@{ path = 'onnx\depthart\relative_mnv4m_slim_spf_448_default.onnx'; size = 24155097
	   url = 'https://huggingface.co/Fengxue93/DepthART/resolve/1874712d9eab9e0010695855f1bbf8d480828a29/onnx/relative_mnv4m_slim_spf_448_default.onnx'
	   sha256 = '825114de5341612386de409f82f5dfb0496bb9afa559565ac633466bf172fb71' }
)

$da3Url = 'https://huggingface.co/onnx-community/depth-anything-v3-base/resolve/c56b234c94b459a116d5dc782edf4f2db5889276/onnx'
$da3 = @(
	@{ path = 'onnx\depth-anything-v3\base\model.onnx'; size = 646912; url = "$da3Url/model.onnx"
	   sha256 = 'd9e7775d8b0340ce9416cfdb4356651ef72abab75eb1485f0aeefa352d78255c' },
	@{ path = 'onnx\depth-anything-v3\base\model.onnx_data'; size = 412068352; url = "$da3Url/model.onnx_data"
	   sha256 = '09de4dcff3fefe48b04fedbf146151f3339e6115416a72bf9b36dee3aafd03bd' }
)

$neuflow = @(
	@{ path = 'onnx\neuflow\neuflow_mixed.onnx'; size = 42202229
	   url = 'https://github.com/ibaiGorordo/ONNX-NeuFlowV2-Optical-Flow/releases/download/0.1.0/neuflow_mixed.onnx'
	   sha256 = '7a07929423133f9267e33aec322873ef1dfcb17224020f30c794e569d353624d' }
)

$ocrUrl = 'https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/english'
$paddleocr = @(
	@{ path = 'onnx\paddleocr\PP-OCRv5_mobile_det.onnx'; size = 4819576
	   url = 'https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx'
	   sha256 = '4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae' },
	@{ path = 'onnx\paddleocr\en_PP-OCRv5_mobile_rec.onnx'; size = 7830888; url = "$ocrUrl/rec.onnx"
	   sha256 = '4e16deb22c4da6468bdca539b2cd3c8687825538b67109177c47d359ab994cd7' },
	@{ path = 'onnx\paddleocr\ppocrv5_en_dict.txt'; size = 1416; url = "$ocrUrl/dict.txt"
	   sha256 = 'e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6' }
)

function Get-Sha256([string] $path) {
	# .NET directly: Get-FileHash can be missing when Windows PowerShell inherits PowerShell 7's module path.
	$stream = [IO.File]::OpenRead($path)
	try { return ([BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash($stream)) -replace '-', '').ToLower() }
	finally { $stream.Dispose() }
}

function Get-Missing($files) { @($files | Where-Object { -not (Test-Path (Join-Path $models $_.path)) }) }

function Save-Models($files) {
	foreach ($d in $files) {
		$destination = Join-Path $models $d.path
		New-Item -ItemType Directory -Force (Split-Path $destination) | Out-Null
		Write-Host ("[fetch_models] downloading {0} ({1:N0} MB)..." -f $d.path, ($d.size / 1MB))
		$partial = "$destination.part"
		Invoke-WebRequest -Uri $d.url -OutFile $partial -UseBasicParsing
		$hash = Get-Sha256 $partial
		if ($hash -ne $d.sha256) {
			Remove-Item -Force $partial
			throw "$($d.path): checksum mismatch (got $hash). Nothing was installed; try again later."
		}
		Move-Item -Force $partial $destination
		Write-Host "[fetch_models] -> $destination"
	}
}

$missingYolo = if ($SkipYolo) { @() } else { Get-Missing $yolo }
$missingRvm = if ($SkipRvm) { @() } else { Get-Missing $rvm }
$missingKokoro = if ($SkipKokoro) { @() } else { Get-Missing $kokoro }
$missingDavid = if ($SkipDavid) { @() } else { Get-Missing $david }
$missingDepthArt = if ($SkipDepthArt) { @() } else { Get-Missing $depthart }
$missingDa3 = if ($SkipDepthAnything3) { @() } else { Get-Missing $da3 }
$missingNeuFlow = if ($SkipNeuFlow) { @() } else { Get-Missing $neuflow }
$missingOcr = if ($SkipPaddleOcr) { @() } else { Get-Missing $paddleocr }
if ($missingYolo.Count -eq 0 -and $missingRvm.Count -eq 0 -and $missingKokoro.Count -eq 0 -and $missingDavid.Count -eq 0 -and $missingDepthArt.Count -eq 0 -and $missingDa3.Count -eq 0 -and $missingNeuFlow.Count -eq 0 -and $missingOcr.Count -eq 0) {
	Write-Host "[fetch_models] All models are present in $models"
	exit 0
}

if ($missingYolo.Count -gt 0) {
	Write-Host @"
YOLO26 (Ultralytics) is licensed under AGPL-3.0: https://www.ultralytics.com/license
Using it in a project you distribute or run as a network service carries AGPL obligations
unless you hold an Ultralytics Enterprise license.
"@
	$accepted = $AcceptAgpl -or ((Read-Host 'Download the YOLO26 models under these terms? [y/N]') -match '^[yY]')
	if ($accepted) { Save-Models $missingYolo } else { Write-Host '[fetch_models] Skipped YOLO26.' }
}
if ($missingRvm.Count -gt 0) {
	Write-Host @"
Robust Video Matting (PeterL1n/RobustVideoMatting) is licensed under GPL-3.0:
https://github.com/PeterL1n/RobustVideoMatting/blob/master/LICENSE
Distributing it, or a project that ships it, carries GPL-3.0 obligations.
"@
	$accepted = $AcceptGpl -or ((Read-Host 'Download the RVM model under these terms? [y/N]') -match '^[yY]')
	if ($accepted) { Save-Models $missingRvm } else { Write-Host '[fetch_models] Skipped RVM.' }
}
if ($missingKokoro.Count -gt 0) {
	Write-Host '[fetch_models] Kokoro-82M text to speech (Apache-2.0).'
	Save-Models $missingKokoro
}
if ($missingDavid.Count -gt 0) {
	$gb = [Math]::Round((($missingDavid | ForEach-Object { $_.size } | Measure-Object -Sum).Sum) / 1GB, 1)
	Write-Host "[fetch_models] DAViD human depth / normals / matte (Microsoft, MIT): $($missingDavid.Count) files, $gb GB."
	$accepted = $AcceptDavid -or ((Read-Host 'Download the DAViD models? [y/N]') -match '^[yY]')
	if ($accepted) { Save-Models $missingDavid } else { Write-Host '[fetch_models] Skipped DAViD.' }
}
if ($missingDepthArt.Count -gt 0) {
	Write-Host @"
DepthART (xuefeng-cvr/DepthART): the code is CC BY 4.0, but the checkpoints were trained with supervision from
Depth Anything V2-Large (CC BY-NC 4.0); see "License and Third-Party Notices" in https://github.com/xuefeng-cvr/DepthART
Treat the weights as non-commercial: personal and research use.
"@
	$accepted = $AcceptDepthArt -or ((Read-Host 'Download the DepthART model under these terms? [y/N]') -match '^[yY]')
	if ($accepted) { Save-Models $missingDepthArt } else { Write-Host '[fetch_models] Skipped DepthART.' }
}
if ($missingDa3.Count -gt 0) {
	Write-Host '[fetch_models] Depth Anything 3 Base (ByteDance Seed, onnx-community export, Apache-2.0): 413 MB.'
	Save-Models $missingDa3
}
if ($missingNeuFlow.Count -gt 0) {
	Write-Host '[fetch_models] NeuFlow v2 optical flow (Apache-2.0, ONNX export by ibaiGorordo): 42 MB. The release zip already has it.'
	Save-Models $missingNeuFlow
}
if ($missingOcr.Count -gt 0) {
	Write-Host '[fetch_models] PaddleOCR PP-OCRv5 text detector + English recognizer (Apache-2.0): 13 MB. The release zip already has them.'
	Save-Models $missingOcr
}
Write-Host '[fetch_models] Done. The first run of each YOLO, DAViD, DepthART or Depth Anything 3 model builds a TensorRT engine (a few minutes; Depth Anything 3 can take much longer).'
