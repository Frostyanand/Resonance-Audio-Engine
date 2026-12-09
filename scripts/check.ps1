$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ModuleRoot = (Resolve-Path "$ScriptDir\..").Path
$OuterRoot = (Resolve-Path "$ModuleRoot\..\..").Path
$UseOuter = (Test-Path (Join-Path $OuterRoot "modules")) -or (Test-Path (Join-Path $OuterRoot "core\bin\jarvis-core.exe"))
$DataDir = if ($UseOuter) { Join-Path $OuterRoot "workspaces\audio-engine" } else { Join-Path $ModuleRoot "workspace" }

$VenvPy = Join-Path $ModuleRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) { throw "Missing .venv Python at $VenvPy" }
$env:OMNIVOICE_DATA_DIR = $DataDir

Push-Location $ModuleRoot
try {
    & $VenvPy -m backend.studio.cli doctor --json
    if ($LASTEXITCODE -ne 0) { throw "audio-studio doctor failed" }
} finally {
    Pop-Location
}
