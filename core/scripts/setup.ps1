param(
    [switch]$UpdateRuntimes,
    [switch]$SkipUvDownload,
    [switch]$SkipOllamaDownload
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$CoreRoot = (Resolve-Path "$ScriptDir\..").Path
$JarvisRoot = (Resolve-Path "$CoreRoot\..").Path

$BinDir = Join-Path $CoreRoot "bin"
$RuntimeOllamaDir = Join-Path $CoreRoot "runtime\ollama"
$ToolchainDir = Join-Path $CoreRoot "toolchain"
$CacheUvDir = Join-Path $CoreRoot "cache\uv"
$ToolsDir = Join-Path $CoreRoot "tools"
$StateDir = Join-Path $CoreRoot "state"
$LogsDir = Join-Path $CoreRoot "logs"

$isStandaloneModuleCore = ((Test-Path (Join-Path $JarvisRoot "MCP_SERVER.bat")) -or (Test-Path (Join-Path $JarvisRoot "requirements-speech.txt"))) -and -not (Test-Path (Join-Path $JarvisRoot "modules"))
$WorkspacesRoot = if ($isStandaloneModuleCore) { Join-Path $JarvisRoot "workspace" } else { Join-Path $JarvisRoot "workspaces" }

foreach ($d in @($BinDir, $RuntimeOllamaDir, $ToolchainDir, $CacheUvDir, $ToolsDir, $StateDir, $LogsDir, $WorkspacesRoot)) {
    if (-not (Test-Path $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null }
}

# 1. Compile jarvis-core.exe using built-in .NET Framework 4.x csc.exe
$Src = Join-Path $ScriptDir "src\JarvisCore.cs"
$Exe = Join-Path $BinDir "jarvis-core.exe"
if (Test-Path $Exe) {
    try { & $Exe stop 2>$null | Out-Null } catch {}
    Get-Process -Name "jarvis-core" -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $Exe } | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 300
}
$csc = @(
    "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
    "C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $csc) { throw ".NET Framework 4.x csc.exe not found." }
Write-Host "[1/4] Compiling core\bin\jarvis-core.exe..." -ForegroundColor Yellow
& $csc /nologo /target:exe "/out:$Exe" /r:System.Web.Extensions.dll $Src
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $Exe)) { throw "Failed to compile JarvisCore.cs" }
Write-Host "  [OK] Built jarvis-core.exe" -ForegroundColor Green

# 2. Seed or download Ollama runtime
Write-Host "[2/4] Checking core\runtime\ollama\ollama.exe..." -ForegroundColor Yellow
$OllamaExe = Join-Path $RuntimeOllamaDir "ollama.exe"
$SeedRuntimeCandidates = @(
    (Join-Path $JarvisRoot "runtime"),
    (Join-Path $JarvisRoot "modules\Portable_Agentic-dev-kit\runtime"),
    (Join-Path $JarvisRoot "Portable_Agentic-dev-kit\runtime")
)
$KitRuntimeDir = $SeedRuntimeCandidates | Where-Object { Test-Path (Join-Path $_ "ollama.exe") } | Select-Object -First 1
if ((-not (Test-Path $OllamaExe)) -and (-not $UpdateRuntimes) -and $KitRuntimeDir) {
    Write-Host "  Seeding Ollama + CUDA runtime from $KitRuntimeDir..." -ForegroundColor Cyan
    robocopy $KitRuntimeDir $RuntimeOllamaDir /E /MT:8 /NFL /NDL /NJH /NJS | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy failed with code $LASTEXITCODE" }
    Write-Host "  [OK] Seeded Ollama runtime." -ForegroundColor Green
} elseif ((-not $SkipOllamaDownload) -and (-not (Test-Path $OllamaExe) -or $UpdateRuntimes)) {
    [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.SecurityProtocolType]::Tls12
    $zipPath = Join-Path $LogsDir "ollama-windows-amd64.zip"
    $url = "https://github.com/ollama/ollama/releases/latest/download/ollama-windows-amd64.zip"
    Write-Host "  Downloading Ollama from $url..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $url -OutFile $zipPath -UseBasicParsing
    Expand-Archive -Path $zipPath -DestinationPath $RuntimeOllamaDir -Force
    Remove-Item $zipPath -Force -ErrorAction SilentlyContinue
    Write-Host "  [OK] Ollama runtime ready." -ForegroundColor Green
} elseif ($SkipOllamaDownload -and -not (Test-Path $OllamaExe)) {
    Write-Host "  [SKIP] Ollama runtime download skipped (pass without -SkipOllamaDownload if LLM chat needed)." -ForegroundColor DarkGray
} else {
    Write-Host "  [SKIP] Ollama runtime already present." -ForegroundColor DarkGreen
}

# 3. Shared CLI tools & uv portable Python manager
Write-Host "[3/4] Checking shared tools (sqlite3, rg, uv)..." -ForegroundColor Yellow
$KitBin = @((Join-Path $JarvisRoot "agent\bin\sqlite3.exe"), (Join-Path $JarvisRoot "modules\Portable_Agentic-dev-kit\agent\bin\sqlite3.exe"), (Join-Path $JarvisRoot "Portable_Agentic-dev-kit\agent\bin\sqlite3.exe")) | Where-Object { Test-Path $_ } | Select-Object -First 1
$KitRg = @((Join-Path $JarvisRoot "agent\cache\opencode\bin\rg.exe"), (Join-Path $JarvisRoot "modules\Portable_Agentic-dev-kit\agent\cache\opencode\bin\rg.exe"), (Join-Path $JarvisRoot "Portable_Agentic-dev-kit\agent\cache\opencode\bin\rg.exe")) | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($KitBin -and -not (Test-Path (Join-Path $ToolsDir "sqlite3.exe"))) {
    Copy-Item $KitBin (Join-Path $ToolsDir "sqlite3.exe") -Force
}
if ($KitRg -and -not (Test-Path (Join-Path $ToolsDir "rg.exe"))) {
    Copy-Item $KitRg (Join-Path $ToolsDir "rg.exe") -Force
}

$UvExe = Join-Path $ToolchainDir "uv.exe"
if (-not (Test-Path $UvExe) -and -not $SkipUvDownload) {
    try {
        [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.SecurityProtocolType]::Tls12
        $uvZip = Join-Path $LogsDir "uv-x86_64-pc-windows-msvc.zip"
        $uvExtract = Join-Path $LogsDir "uv_extract"
        if (Test-Path $uvExtract) { Remove-Item $uvExtract -Recurse -Force }
        $uvUrl = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
        Write-Host "  Downloading portable uv.exe..." -ForegroundColor Cyan
        Invoke-WebRequest -Uri $uvUrl -OutFile $uvZip -UseBasicParsing -TimeoutSec 25
        Expand-Archive -Path $uvZip -DestinationPath $uvExtract -Force
        $foundUv = Get-ChildItem -Path $uvExtract -Filter "uv.exe" -Recurse -File | Select-Object -First 1
        if ($foundUv) {
            Copy-Item $foundUv.FullName $UvExe -Force
            Write-Host "  [OK] Portable uv.exe installed to core\toolchain\uv.exe" -ForegroundColor Green
        }
        Remove-Item $uvZip, $uvExtract -Recurse -Force -ErrorAction SilentlyContinue
    } catch {
        Write-Host "  [WARN] Could not download uv.exe (offline or rate-limited): $($_.Exception.Message)" -ForegroundColor DarkYellow
    }
}

# 4. Run initial probe & model scan
Write-Host "[4/4] Running initial hardware probe and models scan..." -ForegroundColor Yellow
$null = & $Exe probe
$null = & $Exe scan
Write-Host "  [OK] Jarvis Core setup complete." -ForegroundColor Green
