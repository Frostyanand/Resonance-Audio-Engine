param(
    [int]$Port = 11461
)

$ErrorActionPreference = "SilentlyContinue"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ModuleRoot = (Resolve-Path "$ScriptDir\..").Path
$OuterRoot = (Resolve-Path "$ModuleRoot\..\..").Path
$UseOuter = (Test-Path (Join-Path $OuterRoot "modules")) -or (Test-Path (Join-Path $OuterRoot "core\bin\jarvis-core.exe"))
$DataDir = if ($UseOuter) { Join-Path $OuterRoot "workspaces\audio-engine" } else { Join-Path $ModuleRoot "workspace" }
$PidFile = Join-Path $DataDir "studio_logs\voice_daemon.pid"

try {
    Invoke-RestMethod -Uri "http://127.0.0.1:${Port}/shutdown" -Method Post -Body "{}" -ContentType "application/json" -TimeoutSec 2 | Out-Null
} catch {}

if (Test-Path $PidFile) {
    $pidRaw = (Get-Content $PidFile -Raw).Trim()
    if ($pidRaw -match '^\d+$') {
        & taskkill /F /T /PID $pidRaw 2>$null | Out-Null
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}

try {
    $conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
        if ($c.OwningProcess -gt 0) {
            & taskkill /F /T /PID $c.OwningProcess 2>$null | Out-Null
        }
    }
} catch {}

try {
    $normRoot = $ModuleRoot.TrimEnd('\')
    $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" -ErrorAction SilentlyContinue
    foreach ($p in $procs) {
        $cmd = [string]$p.CommandLine
        if ($cmd -and $cmd.Contains($normRoot) -and $cmd.Contains('backend.studio.voice_daemon')) {
            & taskkill /F /T /PID $p.ProcessId 2>$null | Out-Null
        }
    }
} catch {}

Write-Host "[Audio Voice Daemon] Stopped cleanly." -ForegroundColor Green
exit 0
