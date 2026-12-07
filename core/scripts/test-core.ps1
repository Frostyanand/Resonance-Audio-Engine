$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$CoreRoot = (Resolve-Path "$ScriptDir\..").Path
$CoreExe = Join-Path $CoreRoot "bin\jarvis-core.exe"
$BaseUrl = "http://127.0.0.1:11440"

function Assert-True {
    param([bool]$Cond, [string]$Msg)
    if (-not $Cond) { throw "ASSERTION FAILED: $Msg" }
    Write-Host "  [PASS] $Msg" -ForegroundColor Green
}

function Invoke-CorePost {
    param([string]$Path, [hashtable]$Body)
    $json = $Body | ConvertTo-Json -Compress
    $req = [System.Net.HttpWebRequest]::Create("$BaseUrl$Path")
    $req.Method = "POST"
    $req.ContentType = "application/json; charset=utf-8"
    $req.Timeout = 15000
    $req.Proxy = $null
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($json)
    $req.ContentLength = $bytes.Length
    $s = $req.GetRequestStream(); $s.Write($bytes, 0, $bytes.Length); $s.Close()
    try {
        $resp = [System.Net.HttpWebResponse]$req.GetResponse()
        $sr = New-Object System.IO.StreamReader($resp.GetResponseStream())
        $txt = $sr.ReadToEnd(); $sr.Close()
        return @{ status = [int]$resp.StatusCode; body = ($txt | ConvertFrom-Json) }
    } catch [System.Net.WebException] {
        $resp = [System.Net.HttpWebResponse]$_.Exception.Response
        if (-not $resp) { throw }
        $sr = New-Object System.IO.StreamReader($resp.GetResponseStream())
        $txt = $sr.ReadToEnd(); $sr.Close()
        return @{ status = [int]$resp.StatusCode; body = ($txt | ConvertFrom-Json) }
    }
}

Write-Host "=== Core Broker Gate 1 Validation ===" -ForegroundColor Cyan
& $CoreExe ensure --port 11440 | Out-Null

# Ensure clean slate
$null = Invoke-CorePost -Path "/v1/runtime/stop-all" -Body @{}

# 1. Hardware probe & audio_tier recommendation
$hw = Invoke-RestMethod -Uri "$BaseUrl/v1/system/hardware" -TimeoutSec 5
Assert-True ($hw.total_ram_mb -gt 0) "Hardware probe reports total_ram_mb=$($hw.total_ram_mb)"
Assert-True (-not [string]::IsNullOrWhiteSpace($hw.recommendations.audio_tier)) "Hardware probe computes audio_tier=$($hw.recommendations.audio_tier)"

# 2. Normal priority=60 gpu-slot lease should get evicted by exclusive priority=70
$r1 = Invoke-CorePost -Path "/v1/runtime/acquire" -Body @{
    module = "test-normal"; engine = "gpu-slot"; model = "dummy"; priority = 60; vram_est_mb = 500
}
Assert-True ($r1.status -eq 200 -and $r1.body.ok) "Acquired normal priority=60 gpu-slot ($($r1.body.lease_id))"

$r2 = Invoke-CorePost -Path "/v1/runtime/acquire" -Body @{
    module = "test-exclusive"; engine = "gpu-slot"; model = "dummy"; priority = 70; exclusive = $true; vram_est_mb = 500
}
Assert-True ($r2.status -eq 200 -and $r2.body.ok) "Acquired exclusive priority=70 gpu-slot ($($r2.body.lease_id))"
Assert-True (@($r2.body.evicted_leases) -contains $r1.body.lease_id) "Exclusive job evicted non-P0 lease $($r1.body.lease_id)"

$null = Invoke-CorePost -Path "/v1/runtime/release" -Body @{ lease_id = $r2.body.lease_id }

# 3. P0 protected lease (priority=95) MUST block exclusive priority=70 preemption with 409 busy_with_p0
$p0 = Invoke-CorePost -Path "/v1/runtime/acquire" -Body @{
    module = "audio-live-p0"; engine = "gpu-slot"; model = "voice"; priority = 95; vram_est_mb = 500
}
Assert-True ($p0.status -eq 200 -and $p0.body.ok) "Acquired P0 protected gpu-slot ($($p0.body.lease_id))"

$blocked = Invoke-CorePost -Path "/v1/runtime/acquire" -Body @{
    module = "music-exclusive"; engine = "gpu-slot"; model = "ace-step"; priority = 70; exclusive = $true; vram_est_mb = 1000
}
Assert-True ($blocked.status -eq 409 -and $blocked.body.code -eq "busy_with_p0") "Exclusive job refused with 409 busy_with_p0 while P0 active"

$null = Invoke-CorePost -Path "/v1/runtime/release" -Body @{ lease_id = $p0.body.lease_id }

# 4. RAM gate rejects impossible min_ram_mb cleanly with 409 insufficient_ram
$ramFail = Invoke-CorePost -Path "/v1/runtime/acquire" -Body @{
    module = "test-ram-hog"; engine = "gpu-slot"; model = "huge"; min_ram_mb = 999999; priority = 50
}
Assert-True ($ramFail.status -eq 409 -and $ramFail.body.code -eq "insufficient_ram") "Impossible min_ram_mb rejected with 409 insufficient_ram"

# 5. Verify zero lingering leases
$leases = Invoke-RestMethod -Uri "$BaseUrl/v1/leases" -TimeoutSec 5
Assert-True ($leases.leases.Count -eq 0) "Zero lingering leases remain after cleanup"

Write-Host "ALL CORE GATE 1 CHECKS PASSED!" -ForegroundColor Green
