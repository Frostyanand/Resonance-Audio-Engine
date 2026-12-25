param(
    [int]$Port = 11461,
    [string]$BindHost = "127.0.0.1"
)

$ErrorActionPreference = "Stop"
[System.Net.WebRequest]::DefaultWebProxy = $null

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ModuleRoot = (Resolve-Path "$ScriptDir\..").Path
$OuterRoot = (Resolve-Path "$ModuleRoot\..\..").Path
$UseOuter = (Test-Path (Join-Path $OuterRoot "modules")) -or (Test-Path (Join-Path $OuterRoot "core\bin\jarvis-core.exe"))
$DataDir = if ($UseOuter) { Join-Path $OuterRoot "workspaces\audio-engine" } else { Join-Path $ModuleRoot "workspace" }
$LogsDir = Join-Path $DataDir "studio_logs"
if (-not (Test-Path $LogsDir)) { New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null }

$healthUrl = "http://${BindHost}:${Port}/health"
try {
    $r = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 1
    if ($r.ok) {
        Write-Host "[Audio Voice Daemon] Already running on http://${BindHost}:${Port}" -ForegroundColor Green
        exit 0
    }
} catch {}

$VenvPy = Join-Path $ModuleRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) { throw "Missing .venv Python at $VenvPy. Run SETUP.bat first." }

$env:OMNIVOICE_DATA_DIR = $DataDir
$env:OMNIVOICE_VOICE_PORT = "$Port"
if (-not $env:OMNIVOICE_VOICE_PRELOAD_ASR) { $env:OMNIVOICE_VOICE_PRELOAD_ASR = "1" }
if (-not $env:OMNIVOICE_VOICE_DEFAULT -and $UseOuter) {
    $rtCfgPath = Join-Path $OuterRoot "app\runtime.json"
    if (Test-Path $rtCfgPath) {
        try {
            $rtCfg = Get-Content $rtCfgPath -Raw | ConvertFrom-Json
            if ($rtCfg.voice -and $rtCfg.voice.tts_voice_command) {
                $env:OMNIVOICE_VOICE_DEFAULT = [string]$rtCfg.voice.tts_voice_command
            }
        } catch {}
    }
}

$outLog = Join-Path $LogsDir "voice_daemon.stdout.log"
$errLog = Join-Path $LogsDir "voice_daemon.stderr.log"

$proc = Start-Process -FilePath $VenvPy `
    -ArgumentList "-m", "backend.studio.voice_daemon", "--host", $BindHost, "--port", "$Port" `
    -WorkingDirectory $ModuleRoot `
    -WindowStyle Hidden `
    -RedirectStandardOutput $outLog `
    -RedirectStandardError $errLog `
    -PassThru

$ready = $false
for ($i = 0; $i -lt 40; $i++) {
    if ($proc.HasExited) {
        $errTail = if (Test-Path $errLog) { (Get-Content $errLog -Tail 25) -join "`n" } else { "" }
        throw "Audio Voice Daemon exited early (code $($proc.ExitCode)). $errTail"
    }
    try {
        $r = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 1
        if ($r.ok) {
            $ready = $true
            break
        }
    } catch {}
    Start-Sleep -Milliseconds 150
}
if (-not $ready) { throw "Timed out waiting for Audio Voice Daemon on $healthUrl" }
Write-Host "[Audio Voice Daemon] Ready on http://${BindHost}:${Port} (PID $($proc.Id), 0 MB VRAM)" -ForegroundColor Green
