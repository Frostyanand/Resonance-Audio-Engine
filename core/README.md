# Jarvis Core Runtime Provisioner (`core/`)

Central, zero-host-install runtime and hardware provisioning layer for **Jarvis-Automation**.

## Responsibilities (Infrastructure Only)
1. **Hardware Discovery (`probe` / `GET /v1/system/hardware`)**: Audits CPU, total/free RAM, NVIDIA GPU/driver/total+free VRAM, and computes adaptive context/concurrency recommendations.
2. **Unified Model Catalog (`scan` / `GET /v1/models`)**: Scans `..\models\<domain>\` (e.g. `agentic-coding`, `image-generation`, `vision`, `audio`, `embeddings`, `shared`) at startup and builds `core\state\models_index.json`.
3. **VRAM-Aware Runtime Leasing (`POST /v1/runtime/acquire`, `release`, `heartbeat`)**:
   - **`ollama`**: Spawns or reuses an isolated `core\runtime\ollama\ollama.exe` worker on a dynamically allocated localhost port (`11451..11489`) with `OLLAMA_MODELS` pointed at the requested model domain, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, and hardware-adaptive `num_ctx`.
   - **`llama-server`**: Spawns `core\runtime\ollama\lib\ollama\llama-server.exe` directly for standalone `.gguf` weights.
   - **`gpu-slot`**: Evicts competing LLM leases when VRAM is tight and reserves GPU + portable toolchain paths (`UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`, `HF_HOME`, `TORCH_HOME`) for Python/PyTorch/Diffusers modules.
4. **Zero Business Logic**: Modules and the Master Brain decide *what* model to use and *how* to run their workflows; `core` only provisions hardware info, dependencies, and isolated runtime endpoints.

## Scripts & CLI
- `SETUP.bat` — Compiles `bin\jarvis-core.exe`, verifies `runtime\ollama\`, shared tools, and `toolchain\uv.exe`, and runs initial `probe` + `scan`.
- `START_CORE.bat` — Ensures the HTTP daemon is running in the background on `http://127.0.0.1:11440`.
- `CHECK_CORE.bat` — Prints live hardware, models index, and active leases JSON.
- `STOP_CORE.bat` — Stops all core-leased workers and the `jarvis-core.exe` daemon cleanly.
