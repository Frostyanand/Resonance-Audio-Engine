param(
    [int]$WaitSeconds = 25
)

$ErrorActionPreference = "Stop"
$ModuleRoot = Split-Path -Parent $PSScriptRoot
$OuterRoot = Split-Path -Parent (Split-Path -Parent $ModuleRoot)
$UseOuter = (Test-Path (Join-Path $OuterRoot "modules")) -or (Test-Path (Join-Path $OuterRoot "core\bin\jarvis-core.exe"))
$JarvisRoot = if ($UseOuter) { $OuterRoot } else { $ModuleRoot }
$CoreStartBat = Join-Path $JarvisRoot "core\START_CORE.bat"
$VenvPython = Join-Path $ModuleRoot ".venv-speech\Scripts\python.exe"
$WorkRoot = if ($UseOuter) { Join-Path $OuterRoot "workspaces\audio-engine" } else { Join-Path $ModuleRoot "workspace" }
$LogDir = Join-Path $WorkRoot "logs"
$PidFile = Join-Path $WorkRoot "audio_server.pid"

if (-not (Test-Path $VenvPython)) {
    throw "Missing .venv-speech at $VenvPython. Run SETUP.bat first."
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# Disable default system proxy for loopback calls
[System.Net.WebRequest]::DefaultWebProxy = $null

# Ensure Jarvis Core is online first
try {
    $null = Invoke-RestMethod -Uri "http://127.0.0.1:11440/health" -TimeoutSec 2
} catch {
    if (Test-Path $CoreStartBat) {
        Write-Host "[audio-engine] Starting Jarvis Core..."
        & $CoreStartBat
    }
}

# Check if already running
try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:11460/health" -TimeoutSec 2
    if ($h.ok) {
        Write-Host "[audio-engine] Already online at http://127.0.0.1:11460 (profile=$($h.profile))"
        exit 0
    }
} catch {}

$StdoutLog = Join-Path $LogDir "audio_server.stdout.log"
$StderrLog = Join-Path $LogDir "audio_server.stderr.log"

$proc = Start-Process -FilePath $VenvPython `
    -ArgumentList "-m", "app.server" `
    -WorkingDirectory $ModuleRoot `
    -RedirectStandardOutput $StdoutLog `
    -RedirectStandardError $StderrLog `
    -WindowStyle Hidden `
    -PassThru

Set-Content -Path $PidFile -Value $proc.Id -Encoding ASCII

$deadline = (Get-Date).AddSeconds($WaitSeconds)
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds 300
    try {
        $h = Invoke-RestMethod -Uri "http://127.0.0.1:11460/health" -TimeoutSec 2
        if ($h.ok) {
            Write-Host "[audio-engine] Online at http://127.0.0.1:11460 (PID=$($proc.Id), profile=$($h.profile))"
            exit 0
        }
    } catch {}
}

throw "Audio server failed to start within $WaitSeconds seconds. See $StderrLog"
