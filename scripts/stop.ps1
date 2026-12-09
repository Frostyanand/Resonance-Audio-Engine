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
Write-Host "[Audio Studio] Stopped cleanly." -ForegroundColor Green
exit 0
