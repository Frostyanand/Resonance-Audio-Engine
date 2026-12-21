param(
    [int]$Port = 11460,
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

$healthUrl = "http://${BindHost}:${Port}/api/v1/health"
try {
    $r = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
    if ($r.ok) {
        Write-Host "[Audio Studio] Already running on http://${BindHost}:${Port}" -ForegroundColor Green
        exit 0
    }
} catch {}

$VenvPy = Join-Path $ModuleRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) { throw "Missing .venv Python at $VenvPy. Run SETUP.bat first." }

$env:OMNIVOICE_DATA_DIR = $DataDir
$env:OMNIVOICE_PORT = "$Port"
$env:OMNIVOICE_BIND_HOST = $BindHost
$env:OMNIVOICE_EAGER_STARTUP = "1"

$outLog = Join-Path $LogsDir "headless.stdout.log"
$errLog = Join-Path $LogsDir "headless.stderr.log"

$proc = Start-Process -FilePath $VenvPy `
    -ArgumentList "-m", "backend.studio.headless_host", "--host", $BindHost, "--port", "$Port" `
    -WorkingDirectory $ModuleRoot `
    -WindowStyle Hidden `
    -RedirectStandardOutput $outLog `
    -RedirectStandardError $errLog `
    -PassThru

$ready = $false
for ($i = 0; $i -lt 45; $i++) {
    if ($proc.HasExited) {
        $errTail = if (Test-Path $errLog) { (Get-Content $errLog -Tail 25) -join "`n" } else { "" }
        throw "Audio Studio headless host exited early (code $($proc.ExitCode)). $errTail"
    }
    try {
        $r = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
        if ($r.ok) {
            $ready = $true
            break
        }
    } catch {}
    Start-Sleep -Milliseconds 500
}
if (-not $ready) { throw "Timed out waiting for Audio Studio on $healthUrl" }
Write-Host "[Audio Studio] Headless service ready on http://${BindHost}:${Port} (PID $($proc.Id))" -ForegroundColor Green
