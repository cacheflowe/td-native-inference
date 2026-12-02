# Downloads the models that aren't in the release zip into the installed models\ folder:
#
#   YOLO26 (Yolo26Detect / Yolo26Seg / Yolo26Pose)  AGPL-3.0, so not bundled; asks first. ~90 MB.
#   Robust Video Matting (RVM)                      GPL-3.0, so not bundled; asks first. ~15 MB.
#   Kokoro-82M (MediaPipeTextToSpeech)              Apache-2.0; left out of the zip for size. ~280 MB.
#   DAViD (DAViDNormals / Matte / Human)           MIT; left out of the zip for size; asks first. ~2.3 GB.
#   DepthART (DepthART)                             Non-commercial weights (trained on CC BY-NC output); asks first. ~24 MB.
#   Depth Anything 3 Base (DepthAnything3)          Apache-2.0; left out of the zip for size. ~413 MB.
#   NeuFlow v2 (NeuFlowV2)                          Apache-2.0; left out of the zip for size. ~42 MB.
#   Depth Anything V2 Small (DepthAnything)         Apache-2.0; left out of the zip for size. ~99 MB.
#   Any2Full ViT-S (DepthClean)                     Apache-2.0; left out of the zip for size. ~136 MB.
#   HSEmotion (HSEmotion)                           Apache-2.0; left out of the zip for size. ~31 MB.
#   MODNet (MODNet)                                 Apache-2.0; left out of the zip for size. ~26 MB.
#   Moonshine / Whisper Tiny (MediaPipeSpeechToText) MIT; left out of the zip for size. ~71 MB.
#   PaddleOCR PP-OCRv5 (PaddleOCR)                  Apache-2.0; already in the zip, so only a source checkout downloads it. ~13 MB.
#
# The toxes download their own model the first time they run (docs/MODEL-DOWNLOADS.md); this script gets them all
# ahead of time, for an offline machine.
#
# What to download is data: models\manifest.json lists every model with its files, license and the
# switches below. Every file is pinned (a Hugging Face revision, or DAViD's release URL) and checked
# by SHA-256: the same files the toxes were tested with. Files already present are skipped.
# No Python needed.
#
#   powershell -ExecutionPolicy Bypass -File fetch_models.ps1 [-AcceptAgpl] [-AcceptGpl] [-AcceptDavid] [-AcceptDepthArt] [-SkipYolo] [-SkipRvm] [-SkipKokoro] [-SkipDavid] [-SkipDepthArt] [-SkipDepthAnything3] [-SkipNeuFlow] [-SkipPaddleOcr]
#     [-SkipDepthAnything] [-SkipDepthClean] [-SkipHsEmotion] [-SkipModnet] [-SkipSpeechToText] [-DryRun]
#
# -DryRun lists what would be downloaded and downloads nothing.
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
	[switch] $SkipPaddleOcr,
	[switch] $SkipDepthAnything,
	[switch] $SkipDepthClean,
	[switch] $SkipHsEmotion,
	[switch] $SkipModnet,
	[switch] $SkipSpeechToText,
	[switch] $DryRun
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

$manifestPath = Join-Path $models 'manifest.json'
if (-not (Test-Path $manifestPath)) { throw "Model manifest not found: $manifestPath" }
$manifest = Get-Content -Raw -Encoding UTF8 $manifestPath | ConvertFrom-Json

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

function Format-Size([double] $bytes) {
	if ($bytes -ge 1GB) { return ('{0:N1} GB' -f ($bytes / 1GB)) }
	return ('{0:N0} MB' -f ($bytes / 1MB))
}

# The models still to fetch: not skipped by a switch, with files missing.
$todo = @()
foreach ($model in $manifest.models) {
	if ($PSBoundParameters.ContainsKey($model.skip_switch)) { continue }
	$missing = @(Get-Missing $model.files)
	if ($missing.Count -gt 0) { $todo += , @($model, $missing) }
}
if ($todo.Count -eq 0) {
	Write-Host "[fetch_models] All models are present in $models"
	exit 0
}

foreach ($item in $todo) {
	$model, $missing = $item
	$bytes = ($missing | ForEach-Object { $_.size } | Measure-Object -Sum).Sum
	if ($DryRun) {
		Write-Host ("[fetch_models] would download {0} ({1}, {2} file(s), {3}{4}):" -f $model.id, $model.license, $missing.Count, (Format-Size $bytes),
			$(if ($model.accept) { ", asks first" } else { '' }))
		foreach ($d in $missing) { Write-Host ("    {0}  {1}" -f $d.path, $d.url) }
		continue
	}
	if ($model.accept) {
		if ($model.accept.terms) {
			Write-Host $model.accept.terms
		} else {
			Write-Host ("[fetch_models] {0} ({1}): {2} file(s), {3}." -f $model.name, $model.license, $missing.Count, (Format-Size $bytes))
		}
		$accepted = $PSBoundParameters.ContainsKey($model.accept.switch) -or ((Read-Host $model.accept.prompt) -match '^[yY]')
		if ($accepted) { Save-Models $missing } else { Write-Host "[fetch_models] Skipped $($model.name)." }
	} else {
		$note = if ($model.bundled) { ' The release zip already has it.' } else { '' }
		Write-Host ("[fetch_models] {0} ({1}): {2}.{3}" -f $model.name, $model.license, (Format-Size $bytes), $note)
		Save-Models $missing
	}
}
if (-not $DryRun) {
	Write-Host '[fetch_models] Done. The first run of each YOLO, DAViD, DepthART or Depth Anything 3 model builds a TensorRT engine (a few minutes; Depth Anything 3 can take much longer).'
}
