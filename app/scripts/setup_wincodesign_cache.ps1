$ErrorActionPreference = "Stop"

$version = "2.6.0"
$zipUrl = "https://github.com/electron-userland/electron-builder-binaries/archive/refs/tags/winCodeSign-$version.zip"

$cacheRoot = Join-Path $env:LOCALAPPDATA "electron-builder\Cache\winCodeSign"
$targetDir = Join-Path $cacheRoot "winCodeSign-$version"

if (Test-Path $targetDir) {
  Write-Host "[setup:wincodesign] cache already present: $targetDir"
  exit 0
}

New-Item -ItemType Directory -Force -Path $cacheRoot | Out-Null

$tmpZip = Join-Path $env:TEMP ("winCodeSign-$version.zip")
$tmpExtract = Join-Path $env:TEMP ("winCodeSign-$version-src")

if (Test-Path $tmpExtract) {
  Remove-Item -Recurse -Force $tmpExtract
}

Write-Host "[setup:wincodesign] downloading $zipUrl"
Invoke-WebRequest -Uri $zipUrl -OutFile $tmpZip

Write-Host "[setup:wincodesign] extracting zip"
Expand-Archive -Path $tmpZip -DestinationPath $tmpExtract -Force

# Expected layout for the source zip:
#   electron-builder-binaries-winCodeSign-<ver>/winCodeSign/
$rootDir = Join-Path $tmpExtract ("electron-builder-binaries-winCodeSign-$version")
$srcDir = Join-Path $rootDir "winCodeSign"

if (-not (Test-Path $srcDir)) {
  # Fallback: search for a directory literally named "winCodeSign"
  $match = Get-ChildItem -Path $tmpExtract -Directory -Recurse | Where-Object { $_.Name -eq "winCodeSign" } | Select-Object -First 1
  if ($match) {
    $srcDir = $match.FullName
  } else {
    throw "[setup:wincodesign] Failed to locate 'winCodeSign' directory in extracted archive."
  }
}

Write-Host "[setup:wincodesign] copying $srcDir -> $targetDir"
Copy-Item -Recurse -Force -Path $srcDir -Destination $targetDir

Write-Host "[setup:wincodesign] done"
