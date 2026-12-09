param(
    [switch]$AutoApprove,
    [switch]$SkipModelDownload,
    [switch]$CheckOnly,
    [switch]$SkipFrontend,
    [ValidateSet("Minimal", "Recommended", "Full", "Custom", "Skip", "interactive")]
    [string]$Mode = "Recommended",
    [ValidateSet("balanced", "quality", "speed", "low_memory")]
    [string]$Priority = "balanced"
)

$ErrorActionPreference = "Stop"
[System.Net.WebRequest]::DefaultWebProxy = $null

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ModuleRoot = (Resolve-Path "$ScriptDir\..").Path
$OuterRoot = (Resolve-Path "$ModuleRoot\..\..").Path
$UseOuter = (Test-Path (Join-Path $OuterRoot "modules")) -or (Test-Path (Join-Path $OuterRoot "core\bin\jarvis-core.exe"))
$JarvisRoot = if ($UseOuter) { $OuterRoot } else { $ModuleRoot }

$CoreDir = Join-Path $JarvisRoot "core"
$UvExe = Join-Path $CoreDir "toolchain\uv.exe"
$BunDir = Join-Path $CoreDir "toolchain\bun"
$DataDir = if ($UseOuter) { Join-Path $OuterRoot "workspaces\audio-engine" } else { Join-Path $ModuleRoot "workspace" }

if (-not (Test-Path $UvExe)) { throw "Portable uv.exe not found at $UvExe" }
if (-not (Test-Path $DataDir)) { New-Item -ItemType Directory -Path $DataDir -Force | Out-Null }

$env:PATH = "$BunDir;$CoreDir\toolchain;$env:PATH"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $CoreDir "toolchain\python"
$env:UV_CACHE_DIR = Join-Path $CoreDir "cache\uv"
$env:UV_LINK_MODE = "hardlink"
$env:OMNIVOICE_DATA_DIR = $DataDir

if ($CheckOnly) {
    $py = Join-Path $ModuleRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $py)) { throw "Missing .venv at $ModuleRoot\.venv" }
    & $py -m backend.studio.cli doctor --json
    exit $LASTEXITCODE
}

Push-Location $ModuleRoot
try {
    if (-not $SkipFrontend) {
        bun install --frozen-lockfile
        if ($LASTEXITCODE -ne 0) { throw "bun install failed" }
    }
    node scripts/setup-api.mjs
    if ($LASTEXITCODE -ne 0) { throw "setup-api.mjs failed" }

    $VenvPy = Join-Path $ModuleRoot ".venv\Scripts\python.exe"
    & $UvExe pip install --python $VenvPy --no-deps -e .
    if ($LASTEXITCODE -ne 0) { throw "Failed updating editable package entrypoints" }

    & $VenvPy -m backend.studio.cli doctor --json
    if ($LASTEXITCODE -ne 0) { throw "audio-studio doctor check failed" }

    $wizardArgs = @("scripts/setup_wizard.py", "--mode", $(if ($SkipModelDownload) { "Skip" } else { $Mode }), "--priority", $Priority)
    if ($AutoApprove) { $wizardArgs += "--auto-approve" }
    & $VenvPy @wizardArgs
    if ($LASTEXITCODE -ne 0) { throw "setup_wizard failed" }
} finally {
    Pop-Location
}
