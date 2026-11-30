# Builds the public td-native-inference.toe from scratch in throwaway TouchDesigner processes (close any TD that has it
# open first). Needs build/PublicBuild.tox: POST scripts/lab/make_public_boot.py to the dev project's bridge once.
#   1. TD opens PublicBuild.tox and saves it as build_public.toe in the repo root (so the repo's plugins/ load next time).
#   2. TD opens build_public.toe, builds the network (scripts/lab/public_toe_boot.py), saves td-native-inference.toe.
# Result: build/public_toe.json.
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$td = 'C:\Program Files\Derivative\TouchDesigner\bin\TouchDesigner.exe'
$env:TDNI_REPO = $repo

function Invoke-TD([string] $file, [string] $phase, [int] $seconds) {
	$env:TDNI_PUBLIC_PHASE = $phase
	$p = Start-Process $td -ArgumentList "`"$file`"" -WorkingDirectory $repo -PassThru
	if (-not $p.WaitForExit($seconds * 1000)) {
		Stop-Process -Id $p.Id -Force
		throw "TouchDesigner ($phase) didn't finish in $seconds s (pid $($p.Id), stopped)."
	}
	Write-Host "[public_toe] $phase done (exit $($p.ExitCode))"
}

Remove-Item -ErrorAction SilentlyContinue (Join-Path $repo 'build\public_toe.json'), (Join-Path $repo 'build_public.toe')
Invoke-TD (Join-Path $repo 'build\PublicBuild.tox') 'save' 120
if (-not (Test-Path (Join-Path $repo 'build_public.toe'))) { throw 'build_public.toe was not saved.' }
Invoke-TD (Join-Path $repo 'build_public.toe') 'build' 300
Remove-Item -ErrorAction SilentlyContinue (Join-Path $repo 'build_public.toe')
Get-Content (Join-Path $repo 'build\public_toe.json')
