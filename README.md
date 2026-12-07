# Resonance Audio Engine

> **Developer & Agent Onboarding:** See [SETUP_GUIDE.md](SETUP_GUIDE.md) for complete directory structures, standalone vs. orchestrator-hosted layouts, hardware-tier models, Core P0 leasing, and MCP API documentation.

Hardware-adaptive, local-first speech, companion, telephony, meeting diarization, and music/SFX **plug-and-use microservice** — built to run **standalone** in any project (via its bundled `core/` + `workspace/` + stdio MCP server) or mounted cleanly inside an outer orchestrator (e.g., `modules/audio-engine/` with `../../core/` + `../../workspaces/audio-engine/`).

## Quick Start on Any Windows Machine

1. **Run `SETUP.bat`** once:
   - Auto-bootstraps `core\bin\jarvis-core.exe` + portable `core\toolchain\uv.exe` if not already built (zero global Python installs needed).
   - Probes CPU, system RAM, and NVIDIA GPU/VRAM via `jarvis-core`.
   - Recommends the strongest tier (`cpu_only`, `laptop_6gb`, `mid_12gb`, or `workstation_24gb`) and asks approval to download models into internal `models\`.
   - Creates `workspace\` (or `..\..\workspaces\audio-engine\` when inside Jarvis-Automation) for isolated SQLite WAL DBs, sessions, artifacts, recordings, and jobs.
   - Provisions `.venv-speech` via `uv` and locks `config\active_profile.json`.
   - Optional heavy environments: pass `-ProvisionExpressive`, `-ProvisionMeeting`, or `-ProvisionMusic` to `scripts\setup.ps1`.
2. **Verify diagnostics anytime:** `CHECK.bat`
3. **Interactive Push-to-Talk voice chat:** `PTT_CHAT.bat`
4. **Control-plane MCP server (stdio JSON-RPC 2.0):** `MCP_SERVER.bat`
5. **Start / Stop background HTTP + WebSocket media server (`127.0.0.1:11460`):** `START.bat` / `STOP.bat`

## Capabilities & Phases
- **Phase 1 — Live Voice Core:** Silero VAD v5, Qwen3-ASR 0.6B INT8 / Faster-Whisper, Kokoro-82M INT8 + Indic Tiny TTS, P0 Core lease protection, sample-accurate barge-in flush & heard-text truncation.
- **Phase 2 — Expressive Companion & Consented Cloning:** Provider-neutral `DeliveryPlan` prosody adapter (`emotion`, `intensity`, `rate`, `pause_after_ms`), managed `voice_id` consent/provenance registry (`audio://voice-refs/`), Qwen3-TTS / MOSS-TTS-Nano isolated workers.
- **Phase 3 — Outbound Phone Call Agent:** Validated Call Brief Contract, strict FSM (`AWAITING_APPROVAL -> PREFLIGHT -> DIALING -> DISCLOSURE -> ACTIVE -> CLOSING -> COMPLETED`), G.711 mu-law <-> PCM16 codec, prompt-injection-isolated call controller, DND opt-out persistence, and Exotel-compatible WebSocket adapter (`/ws/calls/{call_id}/media`).
- **Phase 4 — Meeting Transcription & Diarization:** Source hash preservation, automatic stereo channel separation & overlap flagging, Silero VAD + ASR + spectral/pitch clustering or isolated `MOSS-Transcribe-Diarize` worker, speaker mapping history, JSON & Markdown transcripts.
- **Phase 5 — Creative Music & UI SFX:** Composition Brief validation, artist-imitation guardrail, fast cached UI SFX synth, isolated ACE-Step 1.5 worker with P0-safe exclusive GPU leases, raw + loudness-normalized exports.

## Running Automated Validation
```bat
..\..\core\START_CORE.bat
.venv-speech\Scripts\python.exe -m unittest discover -s tests -v
STOP.bat
```
