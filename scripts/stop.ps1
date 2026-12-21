param(
    [int]$Port = 11460
)

$ErrorActionPreference = "SilentlyContinue"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ModuleRoot = (Resolve-Path "$ScriptDir\..").Path
$OuterRoot = (Resolve-Path "$ModuleRoot\..\..").Path
$UseOuter = (Test-Path (Join-Path $OuterRoot "modules")) -or (Test-Path (Join-Path $OuterRoot "core\bin\jarvis-core.exe"))
$DataDir = if ($UseOuter) { Join-Path $OuterRoot "workspaces\audio-engine" } else { Join-Path $ModuleRoot "workspace" }
$PidFile = Join-Path $DataDir "studio_server.pid"

if (Test-Path $PidFile) {
    $pidRaw = (Get-Content $PidFile -Raw).Trim()
    if ($pidRaw -match '^\d+$') {
        try {
            Invoke-RestMethod -Uri "http://127.0.0.1:${Port}/system/shutdown-intent" -Method Post -TimeoutSec 2 | Out-Null
        } catch {}
        & taskkill /F /T /PID $pidRaw 2>$null | Out-Null
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}

# Also reap any orphaned listener or worker trees tied to this repo/port (prevents DataDirectoryBusy).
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
        if ($cmd -and $cmd.Contains($normRoot) -and ($cmd -match 'backend\.studio\.(headless_host|worker_host|mcp_bridge)')) {
            & taskkill /F /T /PID $p.ProcessId 2>$null | Out-Null
        }
    }
} catch {}

Remove-Item (Join-Path $DataDir ".runtime.lock") -Force -ErrorAction SilentlyContinue
$stopVoice = Join-Path $ScriptDir "stop_voice.ps1"
if (Test-Path $stopVoice) { & $stopVoice }
Write-Host "[Audio Studio] Stopped cleanly." -ForegroundColor Green
exit 0
