# Jarvis Core Runtime Provisioner (`core/`)

Central, zero-host-install runtime, hardware discovery, and VRAM/RAM resource broker for **Jarvis-Automation** and standalone Jarvis modules.

## Responsibilities (Infrastructure Only)
1. **Hardware Discovery (`probe` / `GET /v1/system/hardware`)**: Audits CPU, total/free RAM, NVIDIA GPU/driver/total+free VRAM, and computes adaptive context, concurrency, and `audio_tier` recommendations (`cpu_only`, `laptop_6gb`, `mid_12gb`, `workstation_24gb`).
2. **Per-Module Auto-Discovery (`scan` / `GET /v1/models`)**: Dynamically scans internal `models/` directories across `modules/*/models/` (and standalone root `<module>/models/` when embedded inside a module repo) and writes `core\state\models_index.json` (`module_model_dirs` + `models`).
3. **VRAM/RAM-Aware Runtime Leasing (`POST /v1/runtime/acquire`, `release`, `heartbeat`)**:
   - **`ollama`**: Spawns or reuses an isolated `core\runtime\ollama\ollama.exe` worker on dynamic localhost ports (`11451..11489`) with `OLLAMA_MODELS` pointed directly at the owning module's `models\` directory, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, and hardware-adaptive `num_ctx`.
   - **`llama-server`**: Spawns `core\runtime\ollama\lib\ollama\llama-server.exe` directly for standalone `.gguf` weights.
   - **`gpu-slot`**: Coordinates Python/ONNX/PyTorch/Diffusers VRAM & RAM leases with **`ProtectedP0` (`priority >= 90`) preemption guards** (`409 busy_with_p0`), `exclusive` eviction of lower-priority non-P0 workers, and `min_ram_mb` safety checks (`409 insufficient_ram`).
4. **Portable Toolchain**: Provisions `core\toolchain\uv.exe`, Python interpreters (`UV_PYTHON_INSTALL_DIR`), `uv` package cache (`UV_CACHE_DIR`), `sqlite3.exe`, and `rg.exe` inside `core/` with zero global host installs.

## Scripts & CLI
- `SETUP.bat` — Compiles `bin\jarvis-core.exe`, seeds/downloads `runtime\ollama\`, shared tools (`sqlite3.exe`, `rg.exe`), and `toolchain\uv.exe`, and runs initial `probe` + `scan` (supports `-UpdateRuntimes`, `-SkipUvDownload`, `-SkipOllamaDownload`).
- `START_CORE.bat` — Ensures the HTTP daemon is running on `http://127.0.0.1:11440`.
- `CHECK_CORE.bat` — Prints live status, hardware specs, discovered per-module model index, and active leases JSON.
- `STOP_CORE.bat` — Stops all core-leased workers and `jarvis-core.exe` cleanly.
