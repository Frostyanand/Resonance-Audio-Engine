$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ModuleRoot = (Resolve-Path "$ScriptDir\..").Path
$JarvisRoot = (Resolve-Path "$ModuleRoot\..\..").Path
$VenvPython = Join-Path $ModuleRoot ".venv-speech\Scripts\python.exe"
$ActiveProfilePath = Join-Path $ModuleRoot "config\active_profile.json"
$CoreUrl = "http://127.0.0.1:11440"

Write-Host "=== Jarvis Audio Engine Diagnostics ===" -ForegroundColor Cyan

# 1. Core check
try {
    $hc = Invoke-RestMethod -Uri "$CoreUrl/health" -TimeoutSec 2
    Write-Host "  [OK] Jarvis Core online on port $($hc.port)" -ForegroundColor Green
} catch {
    Write-Host "  [WARN] Jarvis Core not running (run core\START_CORE.bat or SETUP.bat)" -ForegroundColor Yellow
}

# 2. Python env & package imports
if (-not (Test-Path $VenvPython)) {
    throw "Missing .venv-speech at $VenvPython. Run SETUP.bat first."
}
$pyCheck = @'
import json
import sherpa_onnx, faster_whisper, onnxruntime, sounddevice, soundfile, fastapi, uvicorn, numpy
devs = sounddevice.query_devices()
inputs = [d["name"] for d in devs if d["max_input_channels"] > 0]
outputs = [d["name"] for d in devs if d["max_output_channels"] > 0]
print(json.dumps({
    "ok": True,
    "sherpa_onnx": getattr(sherpa_onnx, "__version__", "ok"),
    "onnxruntime_providers": onnxruntime.get_available_providers(),
    "input_devices_count": len(inputs),
    "output_devices_count": len(outputs),
    "default_input": sounddevice.default.device[0],
    "default_output": sounddevice.default.device[1],
}))
'@
$res = $pyCheck | & $VenvPython -
if ($LASTEXITCODE -ne 0) { throw "Python environment check failed." }
Write-Host "  [OK] .venv-speech imports & audio I/O: $res" -ForegroundColor Green

# 3. Active profile & installed models
if (Test-Path $ActiveProfilePath) {
    $ap = Get-Content $ActiveProfilePath -Raw | ConvertFrom-Json
    Write-Host "  [OK] Active profile: $($ap.selected_profile) ($($ap.profile_label))" -ForegroundColor Green
    $inst = @()
    $ap.models.PSObject.Properties | ForEach-Object {
        if ($_.Value.installed) { $inst += $_.Name }
    }
    Write-Host "  [OK] Installed models ($($inst.Count)): $($inst -join ', ')" -ForegroundColor Green
} else {
    Write-Host "  [WARN] active_profile.json not yet created (run SETUP.bat)" -ForegroundColor Yellow
}
