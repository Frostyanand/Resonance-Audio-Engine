$ErrorActionPreference = "SilentlyContinue"
$ModuleRoot = Split-Path -Parent $PSScriptRoot
$OuterRoot = Split-Path -Parent (Split-Path -Parent $ModuleRoot)
$UseOuter = (Test-Path (Join-Path $OuterRoot "modules")) -or (Test-Path (Join-Path $OuterRoot "core\bin\jarvis-core.exe"))
$WorkRoot = if ($UseOuter) { Join-Path $OuterRoot "workspaces\audio-engine" } else { Join-Path $ModuleRoot "workspace" }
$PidFile = Join-Path $WorkRoot "audio_server.pid"

if (Test-Path $PidFile) {
    $pidText = (Get-Content $PidFile -Raw).Trim()
    if ($pidText -match "^\d+$") {
        $proc = Get-Process -Id ([int]$pidText) -ErrorAction SilentlyContinue
        if ($proc) {
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            Write-Host "[audio-engine] Stopped server PID $($proc.Id)."
        }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}

# Also clean up any orphan app.server python processes bound to audio-engine
$orphans = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object {
    $_.CommandLine -and $_.CommandLine -like "*app.server*" -and $_.CommandLine -like "*audio-engine*"
}
foreach ($o in $orphans) {
    Stop-Process -Id $o.ProcessId -Force -ErrorAction SilentlyContinue
    Write-Host "[audio-engine] Stopped orphan server PID $($o.ProcessId)."
}

[System.Net.WebRequest]::DefaultWebProxy = $null

# Release any audio-* leases on Jarvis Core
try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:11440/v1/leases" -TimeoutSec 2
    if ($h -and $h.leases) {
        foreach ($lease in $h.leases) {
            if ($lease.module -like "audio*") {
                $body = @{ lease_id = $lease.lease_id; unload = $true } | ConvertTo-Json
                $null = Invoke-RestMethod -Uri "http://127.0.0.1:11440/v1/runtime/release" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 3
                Write-Host "[audio-engine] Released Core lease $($lease.lease_id)."
            }
        }
    }
} catch {}

Write-Host "[audio-engine] Stopped cleanly."
exit 0
