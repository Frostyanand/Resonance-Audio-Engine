# Resonance Audio Engine — Complete Setup, Core Integration & Agent Guide

This guide gives developers and AI agents everything needed to clone **Resonance-Audio-Engine** onto any Windows machine as an independent plug-and-use audio microservice (or inside an orchestrator like `Jarvis-Automation/modules/`), provision hardware-appropriate models and isolated Python environments, run live voice/telephony/meeting/music workflows, and connect via **Core runtime** + MCP.

---

## 1. Supported Directory Layouts

Resonance Audio Engine automatically adapts its paths depending on where it runs:

### A. Standalone Repository Clone (New PC / Independent Microservice)
```text
Resonance-Audio-Engine/
├── core/                              # Embedded Core runtime broker & toolchain (bootstrapped by SETUP.bat)
│   ├── bin/jarvis-core.exe            # Compiled by SETUP.bat / core\SETUP.bat
│   ├── toolchain/uv.exe + python/     # Zero-host-install Python manager & CPython 3.11
│   └── cache/uv/
├── models/                            # Module-internal audio model store (downloaded per host tier)
│   ├── vad/silero-vad-v5/
│   ├── asr/{qwen3-asr-0.6b-int8, faster-whisper-small, ...}
│   ├── tts/{kokoro-int8-en, indic-tiny-tts-english, qwen3-tts-*, moss-tts-nano-100m}
│   ├── diarization/moss-transcribe-diarize/
│   └── music/ace-step-1.5-turbo/
├── workspace/                         # Isolated runtime state (SQLite DB, sessions, artifacts, jobs, logs)
├── .venv-speech/                      # Lean CPU/ONNX speech runtime (managed by uv)
├── .venv-expressive/                  # Optional PyTorch CUDA/CPU env for Qwen3-TTS / MOSS-TTS-Nano
├── .venv-meeting/                     # Optional PyTorch CUDA env for MOSS-Transcribe-Diarize
├── .venv-music/                       # Optional PyTorch CUDA env for ACE-Step 1.5
├── app/                               # FastAPI/WS server, MCP server, VAD/ASR/TTS/Call/Meeting/Music
├── config/                            # models_catalog.json, resource_profiles.json, active_profile.json
├── scripts/                           # setup.ps1, setup_helper.py, check.ps1, start.ps1, stop.ps1
├── tests/                             # Phases 1–5 unittest suite (25 automated tests)
└── SETUP.bat / CHECK.bat / START.bat / STOP.bat / PTT_CHAT.bat / MCP_SERVER.bat
```

### B. Hosted Inside an Orchestrator (`modules/audio-engine/`)
```text
<OrchestratorRoot>/
├── core/                              # Shared Core broker (:11440)
├── workspaces/audio-engine/           # Isolated runtime state
└── modules/audio-engine/              # Keeps internal models/ and .venv-* locally
```

---

## 2. Host Prerequisites (Zero Global Installs)

- **OS:** Windows 10 or Windows 11 (x64).
- **Built-in Tools:** Windows PowerShell 5.1+ and `.NET Framework 4.x` (`csc.exe`, built into Windows) to compile `jarvis-core.exe`.
- **Audio Hardware:** Working WASAPI mic/speaker for `PTT_CHAT.bat` / speaker playback (`tests/` run headless via `dry_run_audio=True` where needed).
- **GPU (Optional):** NVIDIA GPU (`nvidia-smi`) enables hybrid/GPU tiers (`laptop_6gb`, `mid_12gb`, `workstation_24gb`); CPU-only PCs cleanly select `cpu_only`.
- **No Global Python Required:** `SETUP.bat` automatically fetches portable `uv.exe` and CPython `3.11.x` inside `core\toolchain\`.

---

## 3. Step-by-Step Setup (`SETUP.bat`)

### 1. Clone & Bootstrap
```powershell
git clone https://github.com/Frostyanand/Resonance-Audio-Engine.git
cd Resonance-Audio-Engine
.\SETUP.bat
```
What `SETUP.bat` (`scripts\setup.ps1`) performs step-by-step:
1. **Bootstraps Jarvis Core (`core/`):** Compiles `core\bin\jarvis-core.exe` (`-SkipOllamaDownload` when standalone unless Ollama runtime is already seeded/requested), downloads portable `core\toolchain\uv.exe`, creates `workspace/` (or `..\..\workspaces\audio-engine\`), and runs hardware probe.
2. **Provisions `.venv-speech` via `uv`:** Installs CPython `3.11` into `core\toolchain\python\` and syncs `requirements-speech.txt` (`sherpa-onnx`, `kokoro-onnx`, `misaki`, `faster-whisper`, `onnxruntime`, `sounddevice`, `soundfile`, `fastapi`, `uvicorn`, `websockets`, `httpx`, `huggingface-hub`, `pydantic`).
3. **Computes Hardware Tier & Prompts for Model Downloads:** Reads `GET /v1/system/hardware` from `jarvis-core.exe`, selects the best profile from `config/resource_profiles.json`, lists all models needed with size/status (`[INSTALLED]` vs `[DOWNLOAD ~X MB]`), and downloads approved weights from `config/models_catalog.json` (with `HF_HUB_DISABLE_XET=1` & resumable HTTP `Range`).
4. **Locks Active Profile & Rescans Core:** Writes `config/active_profile.json` and calls `POST /v1/models/scan` so `jarvis-core` indexes `models\`.

### Scripted & Optional Upgrade Flags (`scripts\setup.ps1`)
```powershell
# Non-interactive automated setup (used on CI/new workstations):
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -AutoApprove

# Force a specific tier (cpu_only | laptop_6gb | mid_12gb | workstation_24gb) + include optional upgrade models:
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -Profile mid_12gb -IncludeOptional -AutoApprove

# Provision isolated CUDA PyTorch virtual environments for Phases 2, 4, or 5 heavy models:
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -AutoApprove -SkipModelDownload -ProvisionExpressive
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -AutoApprove -SkipModelDownload -ProvisionMeeting
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -AutoApprove -SkipModelDownload -ProvisionMusic

# Inspect recommended tier & pending downloads without modifying disk:
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -CheckOnly
```

> **Optional LLM Chat Note:** `PTT_CHAT.bat` with local Master LLM (`master_mode="ollama"`, default `qwen3.5:9b`) expects Ollama inside `core\runtime\ollama\` and an agentic/chat model indexed by `jarvis-core` (provided automatically when paired with `Portable_Agentic-dev-kit`, or by running `core\SETUP.bat` without `-SkipOllamaDownload` and pulling an Ollama model). All speech, TTS, VAD, call-controller, diarization, and UI SFX features work independently even without Ollama!

---

## 4. Hardware Tiers & Available Model Catalog

`config/resource_profiles.json` automatically scales the live and async pipelines across 4 hardware tiers:

| Tier | Trigger Specs | Live VAD | Live ASR | Live TTS | Heavy / Expressive Models |
|---|---|---|---|---|---|
| **`cpu_only`** | No NVIDIA GPU (4+ GB RAM) | `silero-vad-v5` | `qwen3-asr-0.6b-int8` (CPU) + `faster-whisper-small` | `kokoro-int8-en` (CPU) + `indic-tiny-tts-english` | CPU fallbacks only |
| **`laptop_6gb`** | 4–9 GB VRAM + 8+ GB RAM | `silero-vad-v5` | `qwen3-asr-0.6b-int8` (CPU co-resident) | `kokoro-int8-en` / `indic-tiny-tts-english` (CPU) | Optional exclusive GPU: `qwen3-tts-0.6b-custom`, `moss-tts-nano-100m`, `moss-transcribe-diarize`, `ace-step-1.5-turbo` |
| **`mid_12gb`** | 10–19 GB VRAM + 16+ GB RAM | `silero-vad-v5` | `qwen3-asr-0.6b-hf` / `faster-whisper-large-v3-turbo` (CUDA) | `qwen3-tts-0.6b-custom` (CUDA) + `kokoro-int8-en` | `qwen3-tts-0.6b-base`, `moss-transcribe-diarize`, `ace-step-1.5-turbo` |
| **`workstation_24gb`** | 20+ GB VRAM + 24+ GB RAM | `silero-vad-v5` | `qwen3-asr-1.7b-hf` / `faster-whisper-large-v3-turbo` (CUDA) | `qwen3-tts-0.6b-custom` (CUDA) | Concurrent `qwen3-tts-0.6b-base`, `moss-transcribe-diarize`, `ace-step-1.5-turbo` |

---

## 5. How Audio Engine Works via Jarvis Core & MCP

1. **Core Resource Broker (`127.0.0.1:11440`):**
   - `jarvis-core.exe` scans `modules/audio-engine/models` (or `./models` standalone) into `core/state/models_index.json`.
   - **`ProtectedP0` Live Voice & Phone Calls:** `SessionManager` (`priority=95`, `protected_p0=true`) and `CallSessionManager` (`priority=98`, `protected_p0=true`) acquire P0 leases from Core (`POST /v1/runtime/acquire`). Any lower-priority `exclusive=true` job (music or meeting GPU load) is refused cleanly with `409 busy_with_p0` and deferred to `needs_user_action` — live calls/voice are **never** preempted.
   - **RAM Admission Gate:** Heavy exclusive workers check live `free_ram_mb` via `min_ram_mb` and cleanly defer (`409 insufficient_ram` -> `needs_user_action`) when host RAM is constrained.
2. **Control Plane vs. Data Plane:**
   - **MCP (`MCP_SERVER.bat`, stdio JSON-RPC 2.0):** Auto-starts `app.server` detached on `127.0.0.1:11460` if offline and exposes 18 tools:
     - Live & Core: `audio.capabilities`, `audio.session_start`, `audio.session_stop`, `audio.transcribe`, `audio.speak`, `audio.play`, `audio.stop_playback`, `audio.job_status`, `audio.cancel_job`
     - Expressive & Cloning: `audio.voice_profiles_list`, `audio.voice_profile_register`, `audio.voice_profile_delete`
     - Outbound Telephony (Exotel/Sim): `audio.call_prepare`, `audio.call_start`, `audio.call_status`, `audio.call_hangup`, `audio.call_result`
     - Meetings & Music/SFX: `audio.meeting_transcribe`, `audio.music_generate`
   - **HTTP & WebSockets (`127.0.0.1:11460`):**
     - `WS /ws/sessions/{session_id}?token=...` for 16 kHz PCM16 mic chunks, Silero VAD endpointing, barge-in interrupts, and clause-streamed TTS.
     - `WS /ws/calls/{call_id}/media?token=...` for bidirectional Exotel JSON `mulaw`/`pcm16` 8 kHz media streaming.
   - **Opaque URIs & SQLite WAL (`workspace/audio_engine.db`):** Artifacts, voice cloning references (`audio://voice-refs/...`), call recordings (gated on disclosure/consent), and meeting transcripts (`audio://jobs/...`) are tracked cleanly without leaking raw paths.

### Exotel Environment Variables (Live PSTN Calls Only)
For real PSTN outbound calling beyond `provider="loopback_sim"`, set via environment (never hardcoded or stored in DB):
`EXOTEL_ACCOUNT_SID`, `EXOTEL_API_KEY`, `EXOTEL_API_TOKEN`, `EXOTEL_EXOPHONE`, `EXOTEL_SUBDOMAIN` (optional), and `EXOTEL_PUBLIC_WSS_URL` (`wss://...`).

---

## 6. Running & Verification Checklist

```powershell
# 1. Verify Core, .venv-speech imports, WASAPI devices & installed models
.\CHECK.bat

# 2. Ensure Core + run full 25-test validation suite (Phases 1-5)
.\core\START_CORE.bat   # or ..\..\core\START_CORE.bat inside Jarvis-Automation
$env:PYTHONPATH = (Get-Location).Path
.\.venv-speech\Scripts\python.exe -m unittest discover -s tests -v

# 3. Interactive Push-to-Talk voice session
.\PTT_CHAT.bat

# 4. Clean teardown (releases Core leases and stops 11460 server)
.\STOP.bat
.\core\STOP_CORE.bat    # or ..\..\core\STOP_CORE.bat
```
