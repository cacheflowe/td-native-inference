# Switches which td-native-inference plugins TouchDesigner loads on this machine. With an install in
# Documents\Derivative\Plugins\ AND the dev project's own plugins\ folder, TD registers every custom
# OP twice and either copy may serve a node, so only one should hold the binaries at a time.
#
#   dev      Move the installed binaries out of Plugins\ (to ..\Derivative\td-native-inference.disabled\)
#            so the dev project loads its own plugins\ build.
#   install  Install the local build the way the release zip does: every file release-manifest.json maps into
#            td-native-inference\ (the plugins\ build, models\manifest.json and the bundled models), for use in
#            every project. Downloaded models are not in the zip and stay as they are.
#   status   Show which binaries are where.
#   release  Test a release zip the way users install it: move the whole install folder (binaries AND models) aside
#            to ..\Derivative\td-native-inference.release-test-aside\, then extract the zip's td-native-inference
#            folder into Plugins\ and its tox\ folder into build\release-test\. -Zip picks the zip (default: the
#            newest build\td-native-inference-v*.zip). Models start empty, so the downloads run for real.
#   restore  Undo release: delete the test install (and the models it downloaded) and move the aside folder back.
#
# dev moves only the compiled files: the install's models\ folder stays put. TouchDesigner must be closed
# (it locks loaded DLLs).
#
#   powershell -ExecutionPolicy Bypass -File scripts\plugins.ps1 dev|install|status|release|restore [-Zip <path>]
param(
	[Parameter(Mandatory = $true)]
	[ValidateSet('dev', 'install', 'status', 'release', 'restore')]
	[string] $Mode,
	[string] $Zip
)
$ErrorActionPreference = 'Stop'

$repo = Split-Path $PSScriptRoot -Parent
$build = Join-Path $repo 'plugins'
$derivative = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'Derivative'
$install = Join-Path $derivative 'Plugins\td-native-inference'
$stash = Join-Path $derivative 'td-native-inference.disabled'
$aside = Join-Path $derivative 'td-native-inference.release-test-aside'

# What the release zip puts in td-native-inference\ (scripts/release.py reads the same map): repo path -> path in
# the install folder. The binaries are the plugins\ entries.
$map = (Get-Content -Raw (Join-Path $repo 'release-manifest.json') | ConvertFrom-Json).map
$installed = [ordered]@{}
foreach ($entry in $map.PSObject.Properties) {
	if ($entry.Value -like 'td-native-inference/*') {
		$installed[$entry.Name] = $entry.Value.Substring('td-native-inference/'.Length)
	}
}
$binaries = @($installed.Keys | Where-Object { $_ -like 'plugins/*' } | ForEach-Object { $installed[$_] })

function Show-Folder([string] $label, [string] $dir) {
	$present = @($binaries | Where-Object { Test-Path (Join-Path $dir $_) })
	if ($present.Count -eq 0) {
		Write-Host "[plugins] $label ($dir): none"
		return
	}
	$newest = ($present | ForEach-Object { (Get-Item (Join-Path $dir $_)).LastWriteTime } | Measure-Object -Maximum).Maximum
	Write-Host "[plugins] $label ($dir): $($present.Count)/$($binaries.Count), newest $($newest.ToString('yyyy-MM-dd HH:mm'))"
}

function Assert-TdClosed {
	if (Get-Process -Name 'TouchDesigner*' -ErrorAction SilentlyContinue) {
		throw 'TouchDesigner is running; close it first (it locks the plugin DLLs).'
	}
}

switch ($Mode) {
	'status' {
		Show-Folder 'installed' $install
		Show-Folder 'disabled ' $stash
		Show-Folder 'local    ' $build
		$present = @($binaries | Where-Object { Test-Path (Join-Path $install $_) }).Count
		if ($present -gt 0) {
			Write-Host '[plugins] The dev .toe loads two copies of each OP while both installed and local exist.'
		}
	}
	'dev' {
		Assert-TdClosed
		$moved = 0
		New-Item -ItemType Directory -Force $stash | Out-Null
		foreach ($name in $binaries) {
			$src = Join-Path $install $name
			if (Test-Path $src) {
				Move-Item -Force $src (Join-Path $stash $name)
				$moved++
			}
		}
		Write-Host "[plugins] Moved $moved binaries to $stash. TD now loads only the project's plugins\ build."
	}
	'install' {
		Assert-TdClosed
		$missing = @($installed.Keys | Where-Object { -not (Test-Path (Join-Path $repo $_)) })
		$missingBinaries = @($missing | Where-Object { $_ -like 'plugins/*' })
		if ($missingBinaries.Count -gt 0) {
			throw "Local build is missing: $($missingBinaries -join ', ') (build the plugins first)"
		}
		$copied = 0
		foreach ($source in $installed.Keys) {
			if ($missing -contains $source) { continue }
			$target = Join-Path $install $installed[$source]
			New-Item -ItemType Directory -Force (Split-Path $target -Parent) | Out-Null
			Copy-Item -Force (Join-Path $repo $source) $target
			$copied++
		}
		Write-Host "[plugins] Installed $copied files (binaries, model manifest, bundled models) into $install."
		if ($missing.Count -gt 0) {
			Write-Host "[plugins] Not in this repo, so not installed (the release zip has them): $($missing -join ', ')"
		}
		Write-Host '[plugins] TD will ask to allow the new DLLs on first launch. Open the dev .toe and it loads two copies again: run "dev" first.'
	}
	'release' {
		Assert-TdClosed
		if (Test-Path $aside) { throw "$aside already exists: a release test is in progress (run restore first)." }
		if (-not $Zip) {
			$Zip = (Get-ChildItem (Join-Path $repo 'build\td-native-inference-v*.zip') | Sort-Object LastWriteTime | Select-Object -Last 1).FullName
		}
		if (-not $Zip -or -not (Test-Path $Zip)) { throw 'No release zip: run scripts/release.py package, or pass -Zip.' }
		$scratch = Join-Path $repo 'build\release-test'
		Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $scratch
		Expand-Archive -Path $Zip -DestinationPath $scratch
		$top = Get-ChildItem $scratch -Directory | Select-Object -First 1
		if (Test-Path $install) { Move-Item $install $aside } else { New-Item -ItemType Directory $aside | Out-Null }	# restore's marker
		Move-Item (Join-Path $top.FullName 'td-native-inference') $install
		Write-Host "[plugins] Moved your install to $aside."
		Write-Host "[plugins] Installed $(Split-Path $Zip -Leaf) into $install (no downloaded models)."
		Write-Host "[plugins] Its toxes: $(Join-Path $top.FullName 'tox'). Test in a new project outside the repo; run restore when done."
	}
	'restore' {
		Assert-TdClosed
		if (-not (Test-Path $aside)) { throw "Nothing to restore: $aside doesn't exist." }
		if (Test-Path $install) { Remove-Item -Recurse -Force $install }
		if (Get-ChildItem $aside -Force) { Move-Item $aside $install } else { Remove-Item $aside }	# empty: there was no install
		Write-Host "[plugins] Restored your install to $install (the test install and its downloads are gone)."
		Write-Host '[plugins] Back to C++ work: run "dev" so the dev project loads its own plugins\ build.'
	}
}
