param(
  [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$appDir = Resolve-Path (Join-Path $scriptDir "..")
$pythonDir = Join-Path $appDir "python"
$reqFile = Join-Path $appDir "requirements-runtime.txt"

function Resolve-PythonExe {
  param([string]$Override)

  if ($Override -and $Override.Trim().Length -gt 0) {
    return $Override.Trim()
  }

  $repoVenv = Resolve-Path -ErrorAction SilentlyContinue (Join-Path $appDir "..\.venv\Scripts\python.exe")
  if ($repoVenv) {
    return $repoVenv.Path
  }

  return "python"
}

function Copy-IfExists {
  param(
    [string]$Source,
    [string]$Destination
  )

  if (Test-Path $Source) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null
    Copy-Item -Force $Source $Destination
    return $true
  }

  return $false
}

$py = Resolve-PythonExe -Override $PythonExe

Write-Host "[setup:py] using python: $py"
Write-Host "[setup:py] target runtime: $pythonDir"

if (Test-Path $pythonDir) {
  Remove-Item -Recurse -Force $pythonDir
}

New-Item -ItemType Directory -Force -Path $pythonDir | Out-Null

$basePrefix = (& $py -c "import sys; print(sys.base_prefix)").Trim()
if (-not $basePrefix) {
  throw "Failed to detect Python base_prefix from: $py"
}

Write-Host "[setup:py] base_prefix: $basePrefix"

$copiedMain = Copy-IfExists -Source (Join-Path $basePrefix "python.exe") -Destination (Join-Path $pythonDir "python.exe")
if (-not $copiedMain) {
  throw "python.exe not found under base_prefix: $basePrefix"
}

Copy-IfExists -Source (Join-Path $basePrefix "pythonw.exe") -Destination (Join-Path $pythonDir "pythonw.exe") | Out-Null

$dllCandidates = @("python310.dll", "python311.dll", "python312.dll", "python313.dll")
$copiedDll = $false
foreach ($dllName in $dllCandidates) {
  if (Copy-IfExists -Source (Join-Path $basePrefix $dllName) -Destination (Join-Path $pythonDir $dllName)) {
    $copiedDll = $true
    break
  }
}

if (-not $copiedDll) {
  Write-Warning "[setup:py] Python DLL not found in base_prefix root. Continuing, but runtime may fail if DLL is missing."
}

$srcLib = Join-Path $basePrefix "Lib"
if (-not (Test-Path $srcLib)) {
  throw "Lib folder not found under base_prefix: $basePrefix"
}

Copy-Item -Recurse -Force $srcLib (Join-Path $pythonDir "Lib")

$srcDllDir = Join-Path $basePrefix "DLLs"
if (Test-Path $srcDllDir) {
  Copy-Item -Recurse -Force $srcDllDir (Join-Path $pythonDir "DLLs")
}

$runtimeDllCandidates = @(
  "vcruntime140.dll",
  "vcruntime140_1.dll",
  "msvcp140.dll"
)
foreach ($dllName in $runtimeDllCandidates) {
  Copy-IfExists -Source (Join-Path $basePrefix $dllName) -Destination (Join-Path $pythonDir $dllName) | Out-Null
}

& $py -m pip install --upgrade pip
& $py -m pip install --no-cache-dir --upgrade -r $reqFile --target (Join-Path $pythonDir "Lib\site-packages")

Write-Host "[setup:py] done"
