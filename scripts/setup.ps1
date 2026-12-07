param(
    [string]$Profile = "",
    [switch]$AutoApprove,
    [switch]$IncludeOptional,
    [switch]$ProvisionExpressive,
    [switch]$ProvisionMeeting,
    [switch]$ProvisionMusic,
    [switch]$SkipModelDownload,
    [switch]$InstallCudaTorch,
    [switch]$CheckOnly,
    [string]$CoreUrl = "http://127.0.0.1:11440"
)

[System.Net.WebRequest]::DefaultWebProxy = $null

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ModuleRoot = (Resolve-Path "$ScriptDir\..").Path
$OuterRoot = (Resolve-Path "$ModuleRoot\..\..").Path
$UseOuter = (Test-Path (Join-Path $OuterRoot "modules")) -or (Test-Path (Join-Path $OuterRoot "core\bin\jarvis-core.exe")) -or (Test-Path (Join-Path $OuterRoot "core\scripts\src\JarvisCore.cs"))
$JarvisRoot = if ($UseOuter) { $OuterRoot } else { $ModuleRoot }

$CoreExe = Join-Path $JarvisRoot "core\bin\jarvis-core.exe"
$UvExe = Join-Path $JarvisRoot "core\toolchain\uv.exe"
$VenvDir = Join-Path $ModuleRoot ".venv-speech"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$WorkspacesDir = if ($UseOuter) { Join-Path $OuterRoot "workspaces\audio-engine" } else { Join-Path $ModuleRoot "workspace" }
$ModelsAudioDir = Join-Path $ModuleRoot "models"
$ReqFile = Join-Path $ModuleRoot "requirements-speech.txt"
$HelperPy = Join-Path $ScriptDir "setup_helper.py"

$CoreSetupScript = Join-Path $JarvisRoot "core\scripts\setup.ps1"
if ((-not (Test-Path $CoreExe) -or -not (Test-Path $UvExe)) -and (Test-Path $CoreSetupScript)) {
    Write-Host "[0/4] Bootstrapping Jarvis Core broker & portable uv toolchain..." -ForegroundColor Yellow
    & $CoreSetupScript -SkipOllamaDownload
}
if (-not (Test-Path $CoreExe)) { throw "Jarvis Core not found at $CoreExe. Run core\SETUP.bat first." }
if (-not (Test-Path $UvExe)) { throw "Portable uv.exe not found at $UvExe. Run core\SETUP.bat first." }

foreach ($d in @($WorkspacesDir, "$WorkspacesDir\phase0-benchmark", "$WorkspacesDir\sessions", "$WorkspacesDir\jobs", "$WorkspacesDir\artifacts", $ModelsAudioDir)) {
    if (-not (Test-Path $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null }
}

Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "      JARVIS AUDIO INTELLIGENCE ENGINE - HARDWARE SETUP         " -ForegroundColor Green
Write-Host "================================================================" -ForegroundColor Cyan

# 1. Probe hardware via Jarvis Core
Write-Host "[1/4] Probing host hardware via Jarvis Core..." -ForegroundColor Yellow
$null = & $CoreExe ensure --port 11440
$HwJsonPath = Join-Path $WorkspacesDir "_setup_hardware.json"
$hw = Invoke-RestMethod -Uri "$($CoreUrl.TrimEnd('/'))/v1/system/hardware" -TimeoutSec 5
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
[System.IO.File]::WriteAllText($HwJsonPath, ($hw | ConvertTo-Json -Depth 6), $utf8NoBom)

Write-Host "  CPU:  $($hw.cpu) ($($hw.logical_processors) threads)" -ForegroundColor White
Write-Host "  RAM:  $($hw.total_ram_gb) GB total ($($hw.free_ram_gb) GB free)" -ForegroundColor White
if ($hw.nvidia_gpu_found) {
    Write-Host "  GPU:  $($hw.nvidia_gpu_name) ($($hw.total_vram_gb) GB VRAM, $($hw.free_vram_gb) GB free)" -ForegroundColor Green
} else {
    Write-Host "  GPU:  None (CPU-only mode)" -ForegroundColor Yellow
}
Write-Host "  Recommended Audio Tier: $($hw.recommendations.audio_tier)" -ForegroundColor Cyan

# 2. Provision portable Python & .venv-speech via core\toolchain\uv.exe
Write-Host "`n[2/4] Provisioning isolated Python environment (.venv-speech via uv)..." -ForegroundColor Yellow
$env:UV_PYTHON_INSTALL_DIR = Join-Path $JarvisRoot "core\toolchain\python"
$env:UV_CACHE_DIR = Join-Path $JarvisRoot "core\cache\uv"
$env:UV_LINK_MODE = "hardlink"

if (-not (Test-Path $VenvPython)) {
    Write-Host "  Creating .venv-speech (Python 3.11)..." -ForegroundColor Cyan
    & $UvExe venv $VenvDir --python 3.11
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPython)) {
        throw "Failed to create .venv-speech via uv."
    }
}

Write-Host "  Syncing speech packages (sherpa-onnx, faster-whisper, sounddevice, fastapi)..." -ForegroundColor Gray
& $UvExe pip install --python $VenvPython -r $ReqFile
if ($LASTEXITCODE -ne 0) { throw "Failed installing requirements-speech.txt" }

if ($InstallCudaTorch -and $hw.nvidia_gpu_found) {
    Write-Host "  Installing CUDA PyTorch into .venv-speech..." -ForegroundColor Cyan
    & $UvExe pip install --python $VenvPython torch torchaudio --index-url https://download.pytorch.org/whl/cu124
}
Write-Host "  [OK] .venv-speech ready." -ForegroundColor Green

if ($ProvisionExpressive) {
    $ExpVenvDir = Join-Path $ModuleRoot ".venv-expressive"
    $ExpPython = Join-Path $ExpVenvDir "Scripts\python.exe"
    $ExpReq = Join-Path $ModuleRoot "requirements-expressive.txt"
    Write-Host "  Provisioning isolated Expressive/Cloning environment (.venv-expressive)..." -ForegroundColor Cyan
    if (-not (Test-Path $ExpPython)) {
        & $UvExe venv $ExpVenvDir --python 3.11
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $ExpPython)) { throw "Failed creating .venv-expressive" }
    }
    if ($hw.nvidia_gpu_found) {
        & $UvExe pip install --python $ExpPython torch --index-url https://download.pytorch.org/whl/cu124
    }
    & $UvExe pip install --python $ExpPython -r $ExpReq
    if ($LASTEXITCODE -ne 0) { throw "Failed installing requirements-expressive.txt" }
    Write-Host "  [OK] .venv-expressive ready." -ForegroundColor Green
}

if ($ProvisionMeeting) {
    $MtgVenvDir = Join-Path $ModuleRoot ".venv-meeting"
    $MtgPython = Join-Path $MtgVenvDir "Scripts\python.exe"
    $MtgReq = Join-Path $ModuleRoot "requirements-meeting.txt"
    Write-Host "  Provisioning isolated Meeting Diarization environment (.venv-meeting)..." -ForegroundColor Cyan
    if (-not (Test-Path $MtgPython)) {
        & $UvExe venv $MtgVenvDir --python 3.11
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $MtgPython)) { throw "Failed creating .venv-meeting" }
    }
    if ($hw.nvidia_gpu_found) {
        & $UvExe pip install --python $MtgPython torch --index-url https://download.pytorch.org/whl/cu124
    }
    & $UvExe pip install --python $MtgPython -r $MtgReq
    if ($LASTEXITCODE -ne 0) { throw "Failed installing requirements-meeting.txt" }
    Write-Host "  [OK] .venv-meeting ready." -ForegroundColor Green
}

if ($ProvisionMusic) {
    $MusVenvDir = Join-Path $ModuleRoot ".venv-music"
    $MusPython = Join-Path $MusVenvDir "Scripts\python.exe"
    $MusReq = Join-Path $ModuleRoot "requirements-music.txt"
    Write-Host "  Provisioning isolated Music Generation environment (.venv-music)..." -ForegroundColor Cyan
    if (-not (Test-Path $MusPython)) {
        & $UvExe venv $MusVenvDir --python 3.11
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $MusPython)) { throw "Failed creating .venv-music" }
    }
    if ($hw.nvidia_gpu_found) {
        & $UvExe pip install --python $MusPython torch torchaudio --index-url https://download.pytorch.org/whl/cu124
    }
    & $UvExe pip install --python $MusPython -r $MusReq
    if ($LASTEXITCODE -ne 0) { throw "Failed installing requirements-music.txt" }
    Write-Host "  [OK] .venv-music ready." -ForegroundColor Green
}

# 3. Compute Hardware-Adaptive Model & Pipeline Plan
Write-Host "`n[3/4] Evaluating recommended pipeline and models..." -ForegroundColor Yellow
$planArgs = @($HelperPy, "--module-root", $ModuleRoot, "--jarvis-root", $JarvisRoot, "--hardware-json", $HwJsonPath, "--action", "plan")
if ($Profile) { $planArgs += @("--profile", $Profile) }
if ($IncludeOptional) { $planArgs += "--include-optional" }
$planJson = (& $VenvPython @planArgs) -join "`n"
if ($LASTEXITCODE -ne 0) { throw "Failed generating setup plan." }
$plan = $planJson | ConvertFrom-Json

Write-Host "`n  Selected Tier: $($plan.selected_profile) ($($plan.profile_label))" -ForegroundColor Green
Write-Host "  Strategy:      $($plan.profile_description)" -ForegroundColor Gray
Write-Host "  Live Pipeline: VAD=$($plan.live_voice.vad_model) | ASR=$($plan.live_voice.asr_model) ($($plan.live_voice.asr_device)) | TTS=$($plan.live_voice.tts_model) ($($plan.live_voice.tts_device))" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Models for this tier:" -ForegroundColor White
foreach ($m in $plan.models_plan) {
    $st = if ($m.installed) { "[INSTALLED]" } else { "[DOWNLOAD ~$([math]::Round($m.size_mb,0)) MB]" }
    $clr = if ($m.installed) { "Green" } else { "Yellow" }
    Write-Host ("    - {0,-28} {1,-18} {2}" -f $m.id, $st, $m.display_name) -ForegroundColor $clr
}
Write-Host ("  Pending download total: {0} MB" -f $plan.total_download_mb) -ForegroundColor White

if ($CheckOnly) {
    Write-Host "`n[CHECK ONLY] No downloads performed and active_profile.json unchanged." -ForegroundColor Cyan
    return
}

# 4. Approval & Model Download + Profile Lock
$doDownload = $false
if (-not $SkipModelDownload -and $plan.total_download_mb -gt 0) {
    if ($AutoApprove) {
        $doDownload = $true
    } else {
        Write-Host ""
        $ans = Read-Host "Approve downloading pending models and locking '$($plan.selected_profile)'? [Y/n/skip]"
        if ([string]::IsNullOrWhiteSpace($ans) -or $ans -match '^[Yy]') {
            $doDownload = $true
        }
    }
}

Write-Host "`n[4/4] Applying model plan & locking active_profile.json..." -ForegroundColor Yellow
$act = if ($doDownload) { "install" } else { "lock" }
$applyArgs = @($HelperPy, "--module-root", $ModuleRoot, "--jarvis-root", $JarvisRoot, "--hardware-json", $HwJsonPath, "--action", $act, "--profile", $plan.selected_profile)
if ($IncludeOptional) { $applyArgs += "--include-optional" }
& $VenvPython @applyArgs
if ($LASTEXITCODE -ne 0) { throw "Failed applying audio engine setup." }

# Trigger Jarvis Core rescan so new audio models are immediately visible
try {
    $scanRes = Invoke-RestMethod -Uri "$($CoreUrl.TrimEnd('/'))/v1/models/scan" -Method Post -ContentType "application/json" -Body "{}" -TimeoutSec 10
    Write-Host "  [OK] Jarvis Core rescan complete (total models indexed across Jarvis: $($scanRes.count))." -ForegroundColor Green
} catch {}

Write-Host "`nAudio Engine setup complete!" -ForegroundColor Green
