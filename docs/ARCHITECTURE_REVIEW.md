# Adaptive Local AI Audio Studio — Architectural Review

**Baseline Inspected:**
- Upstream base: `VoiceStudio-Labs/VoiceStudio v0.5.10` (`aee7183fb`)
- Module path: `modules/audio-engine/`
- Immutable Baseline Certification Archive preserved untouched at: `workspaces/audio-engine/reports/final-certification/` (`FINAL_CERTIFICATION_REPORT.md`, `TEST_RESULTS.json`, `MODEL_INSTALLATION_MANIFEST.json`, and 43 artifacts under `SAMPLE_OUTPUTS/`)

---

## 1. Existing Architecture & Component Boundaries

### 1.1 High-Level Stack
1. **Host / Resource Control Plane (`core/scripts/src/JarvisCore.cs` -> `jarvis-core.exe` on `127.0.0.1:11440`):**
   - Authoritative machine-wide GPU/RAM/swap probe (`/v1/system/hardware`), priority lease broker (`/v1/runtime/acquire`, `/v1/runtime/heartbeat`, `/v1/runtime/report`, `/v1/runtime/release`), cooperative preemption callbacks (`unload_url`), eviction snapshots & restoration (`/v1/runtime/snapshots`, `/v1/runtime/restore`), and dead-PID/TTL pruning.
2. **Audio Studio Control Plane (`modules/audio-engine/backend/studio/`, 32 Python modules):**
   - Mounted additively onto upstream FastAPI (`backend/main.py`) under `/api/v1/*` (`api_v1.py`, 63 additive HTTP/WebSocket routes) and `StudioError` exception handler.
   - Exposed equivalently over CLI (`backend/studio/cli.py`, 15 command groups, entrypoint `audio-studio`) and FastMCP (`backend/mcp_server.py` + `backend/studio/mcp_bridge.py`, 23 `studio_*` tools + 3 `studio://` resources alongside 19 upstream tools + 5 upstream resources).
   - Backed by SQLite WAL (`db.py`), artifact provenance store (`artifacts.py`), persistent job state machine (`jobs.py`), and SHA-256 multi-layer LRU cache (`cache.py`).
3. **Model Supervision & Worker Isolation (`model_registry.py`, `worker_supervisor.py`, `worker_host.py`):**
   - `ModelRegistry` stores 59 curated/discovered manifests + disk state in SQLite (`studio_models_state`).
   - `WorkerSupervisor` spawns isolated HTTP loopback Python workers (`worker_host.py`) supporting separate interpreter paths (`python_executable`, e.g., `.venv-acestep/Scripts/python.exe` for ACE-Step 1.5), idle TTL reclamation, LRU eviction under memory contention, and WDDM NVML / PyTorch VRAM accounting.
4. **Domain Pipelines (`backend/studio/`):**
   - **ASR / VAD:** `asr.py`, `asr_workers.py` (`Qwen3-ASR 0.6B INT8`, `Faster-Whisper`), `vad.py` (`Silero VAD v5`), `subtitles.py`.
   - **TTS / Cloning / Prosody:** `tts.py`, `tts_workers.py` (`Kokoro`, `Indic Tiny TTS`, `OmniVoice`, `MOSS-TTS-Nano`), `voice_profiles.py`, `prosody.py`.
   - **DSP / Enhancement / Stems:** `dsp.py` (`GTCRN` ONNX + Pedalboard + LUFS/TP + `Demucs htdemucs`), `benchmark.py`.
   - **Diarization:** `diarization.py` (`sherpa_pyannote_neural` ONNX + `acoustic_cluster` fallback).
   - **Music & SFX:** `music.py`, `music_workers.py` (`ACE-Step 1.5 Turbo`, harmonic synth fallback, `foley-sfx-v1` procedural SFX).
   - **Real-Time Duplex:** `realtime_voice.py` (NLMS AEC + Silero VAD + turn-based ASR + clause-streamed TTS + `<40 ms` barge-in preemption over `/api/v1/ws/conversation/{session_id}`).
   - **Dubbing & Audiobooks:** `dubbing.py` (media extraction, diarize/transcribe, glossary, timing fit, ducked bed, MP4 remux, scripted chapter M4B rendering).
   - **Telephony Boundary:** `telephony.py` (`CallBrief` approval FSM, AI disclosure, DNC, prompt-injection defense, G.711 u-law, `loopback_sim` + Exotel adapter skeleton).
   - **Devices:** `audio_devices.py` (Windows PortAudio / WASAPI mic capture, playback, WASAPI loopback).
5. **Upstream VoiceStudio Preservation (`backend/api/routers/` + `electron/`):**
   - 48 upstream FastAPI routers and 22-locale Electron + React shell preserved, with `electron/src/renderer/src/features/audio-studio/audio-studio-page.tsx` mounted at `/audio-studio`.

---

## 2. Concrete Architectural Problems & Technical Debt Discovered

### 2.1 Tight Hardware, OS, Path & Accelerator Coupling
1. **Mandatory Jarvis Core Coupling (`resource_adapter.py`, `worker_supervisor.py`, `jobs.py`, domain services):**
   - `CoreResourceAdapter._request_json` raises HTTP 503 (`core_unavailable`) whenever `127.0.0.1:11440` is unreachable. `WorkerSupervisor` defaults `require_core=True` and never switches to a safe local allocator fallback when Core is absent.
   - Direct `acquire_context`/`acquire_lease`/`get_hardware` calls in `dsp.py`, `diarization.py`, `music.py`, `dubbing.py`, `telephony.py`, and `/api/v1/resources/*` fail standalone VoiceStudio startups without Core.
2. **Windows-Only & NVIDIA-Only Hardware Classification (`hardware.py`, `paths.py`, `worker_supervisor.py`, `worker_host.py`):**
   - `classify_hardware_tier` (`hardware.py:62-92`) classifies any non-NVIDIA host (`AMD ROCm`, `DirectML`, `Apple Silicon`, `64 GB RAM CPU Workstation`) as `T0`.
   - No probe for CPU ISA features (`AVX2`, `AVX-512`, `NEON`), physical vs logical cores, GPU vendor/backend matrix (`CUDA`, `ROCm`, `DirectML`, `MPS`, `ONNX Runtime providers`), or CUDA toolkit version.
   - `paths.py:52` assumes `jarvis-core.exe` and `models_dir = module_root / "models"` (cannot override model/cache directories via settings).
   - `model_registry.py:432` hardcodes Windows path `.venv-acestep/Scripts/python.exe`; `worker_supervisor.py:81` shells `taskkill`.
   - `audio_devices.py:124-142` hardcodes `"microphone array"`, `"speakers (realtek"`, `"wasapi"`, imports `pyaudiowpatch` unconditionally on loopback, and returns `"builtin_microphone"` while `run_certification_suite.py` read `"builtin_mic"` (`null` discrepancy).
3. **Hardcoded Model IDs Across Orchestrators (Zero Capability Abstraction):**
   - `asr.py` (`studio/qwen3-asr-0.6b-int8`, `studio/silero-vad-v5`), `tts.py` (`studio/kokoro-int8-en`, `studio/indic-tiny-tts-english`), `voice_profiles.py` (`k2-fsa/OmniVoice`, `backend_model == "studio/kokoro-int8-en"` literal check), `dsp.py` (`studio_gtcrn-denoise`, `demucs/htdemucs` running in-process!), `diarization.py` (`studio_neural-diarizer`), `music.py` (`studio/ace-step-1.5-turbo`, `studio/foley-sfx-v1`), `realtime_voice.py`, and `telephony.py` bypass a capability contract. Adding a new ASR, TTS, enhancement, or SFX model requires editing service internals instead of registering a manifest + capability adapter.
4. **Absence of Execution Planner, Pipeline Engine & Distributed Node Contract:**
   - Complex workflows (`dubbing.py`, `diarization.py`, `realtime_voice.py`) are monolithic Python methods, not portable JSON/YAML DAG definitions with typed Stage Contracts, pre-flight execution plans, stage-level checkpoints/resumability, cross-machine model substitution, or transport-independent remote node dispatch.
5. **Setup & Bootstrap Limitations (`scripts/setup.ps1`):**
   - Assumes Core `core/toolchain/uv.exe` and `bun` exist, performs no hardware telemetry report, offers no configurable hardware profiles (`Entry` through `Distributed`), and offers no explainable Minimal / Recommended / Full / Custom interactive model selection or installation report.
6. **Electron Standalone UI Bugs & Missing Workflows (`audio-studio-page.tsx`, `routes/`, `ipc.ts`, `web-api-routing.ts`):**
   - **Broken Routing Prefix (404):** Calls `apiJson('/v1/...')`, which gets `/api` stripped by `proxyToBackend` (`protocol.ts`) and Vite proxy (`electron.vite.config.ts`, `web-api-routing.ts`), hitting `/v1/...` instead of `/api/v1/...`.
   - **Hardware Schema Mismatch:** Reads `hw.tier` at root instead of `hw.hardware.tier`.
   - **Core-Offline Fatal Crash:** `Promise.all` includes `/api/v1/resources/leases` (503 when Core offline), breaking initial render.
   - **Hardcoded WS Allowlist:** `ipc.ts`, `preload/index.d.ts`, `websocket.ts` reject `/api/v1/ws/conversation/{id}`.
   - **Thin Dashboard Only:** Lacks Model Library (recommend/install/swap/profiles), Pipeline Studio, Workspace/Artifacts, Job Timeline/Logs/Cancel, Audio Tools (Enhance/Stems/SFX/Diarize/Dub/Audiobook/Realtime/Telephony), Hardware/Runtime controls, Node Manager, and Settings persistence; `en`-only hardcoded labels; 0 Electron tests covering `/audio-studio`.
7. **Known Quality, Verification & Upstream Gaps (Section 10):**
   - **GTCRN Evaluation Conflation:** `dsp.py` blended 35% denoised + 65% noisy input and evaluated SI-SNR after HPF + compressor + makeup gain, showing negative SNR deltas (`-1.06 dB`, `-2.66 dB`). Raw neural GTCRN vs mastered output must be separated and tested across noise types/SNRs cleanly.
   - **Diarization Overlap & Threshold Tuning:** `sherpa_pyannote_neural` merged 3 speakers into 2 on short overlaps (`0.5889` recall vs `0.7778` acoustic). Needs multi-condition annotated corpus, DER/JER scoring, and tunable threshold/clustering parameters.
   - **Real-Time ASR Chunking & Stage Latency:** Certification input chopped WAV at 5.0 s mid-word, and `realtime_voice.py` only emits final offline transcripts without VAD-window partial streaming, explicit segment flushing, or per-stage latency telemetry (`capture`, `VAD`, `ASR`, `responder`, `TTS TTFA`, `barge-in`).
   - **Speaker-to-Mic Acoustic Verification:** Unattended mic test verified ambient silence only; automated speaker-playback-to-physical-mic ASR test is required.
   - **MCP Tool Exhaustiveness & Upstream Route Inventory:** Live verification exercised 5 of 23 Studio MCP tools; all 23 tools & 3 resources plus error/exhaustion paths must be exercised. Upstream `tests/test_api_route_inventory.py` has `2` snapshot/floor failures (`493` live routes vs `tests/fixtures/api_routes.txt` and `_ROUTE_FLOOR=400`).

---

## 3. Proposed Target Architecture

```
+-----------------------------------------------------------------------------+
|   Callers: Electron App | HTTP/WS API | CLI | FastMCP (42+) | Master Brain  |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
|  Execution & Capability Control Plane (`backend/studio/`)                   |
|  - `capabilities.py` & `adapter_sdk.py` (Versioned Capability/Adapter API)  |
|  - `hardware.py` & `recommender.py` (Entry..Distributed Profiles, multi-OS) |
|  - `model_registry.py` & `install_manager.py` (Catalog, Profiles, Safe Swap)|
|  - `planner.py` (Resource-aware Execution Plan, fallback & node assignment) |
|  - `pipeline_engine.py` (Versioned DAG YAML/JSON, checkpoints, retry, DAG)  |
+-----------------------------------------------------------------------------+
          |                                 |                       |
          v                                 v                       v
+-----------------------+      +-------------------------+   +----------------+
| ResourceManager iface |      | Local WorkerSupervisor  |   | Node Scheduler |
| - CoreResourceAdapter |      | - CUDA/CPU/ORT/DirectML |   | - NodeRegistry |
|   (when Core active)  |      | - Platform process mgr  |   | - WorkerProto  |
| - LocalResourceManager|      | - Dynamic python_exec   |   | - Signed HMAC  |
|   (standalone mode)   |      |                         |   | - ArtifactSync |
+-----------------------+      +-------------------------+   +----------------+
```

### Core Design Decisions
1. **Backward-Compatible Evolution:** Preserve `/api/v1/*`, CLI 15 commands, all 23+ MCP tools, SQLite schema (additive migrations only), and upstream VoiceStudio routes/UI. Existing services (`AudioTranscriber`, `SpeechSynthesizer`, `StudioDspService`, etc.) become thin facades/executors backed by the unified capability resolver, planner, and pipeline stages.
2. **Resource Abstraction (`ResourceManager` protocol):** Keep `JarvisCore.cs` strictly authoritative whenever reachable (`CoreResourceAdapter`), and provide `LocalStandaloneResourceManager` ONLY when Core is absent (enforcing local RAM/VRAM/P0 reservations behind the exact same interface without ever racing Core).
3. **Model-Agnostic Capability Contracts (`v1`):** Separate manifest metadata (`.json`/built-in schema v1), runtime execution backends (`cuda`, `cpu`, `onnx_cpu`, `onnx_cuda`, `onnx_dml`, `mps`, `rocm`), and versioned `ModelAdapter` adapters so adding or swapping models never touches orchestrators or UI.
4. **First-Class Portable Pipeline Engine:** Declarative DAG (`PipelineSpec` JSON/YAML) with stage dependency resolution, pre-run `ExecutionPlan` inspection, SQLite stage checkpoints (`studio_pipeline_runs`, `studio_pipeline_stages`), safe parallel fan-out, cancellation, and capability-based fallback substitution across machines.
5. **Distributed Foundation Without Premature Complexity:** Transport-independent `RemoteStageRequest` / `RemoteStageResult` contract (v1), HMAC-SHA256 signed requests + replay nonce protection + explicit node registration/capability advertisement, validated locally via a real multi-process HTTP orchestrator-to-worker node test harness (plus artifact chunked transfer & SHA-256 verification before commit).

---

## 4. Migration Strategy, Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Breaking upstream VoiceStudio UI/routes or DB | Additive DB tables (`CREATE TABLE IF NOT EXISTS`), non-destructive wrapper fixes in Electron (`rewriteDevApiProxyPath`, `/api/v1/*`), regenerating `tests/fixtures/api_routes.txt` intentionally without touching upstream routers. |
| Destroying/invalidating baseline certification comparison | Never modify `workspaces/audio-engine/reports/final-certification/`. Store new post-certification outputs/benchmarks under `workspaces/audio-engine/reports/post-certification/`. |
| Competing with Jarvis Core when Core is running | Strictly probe Core dynamically (`is_core_online()` + configurable override); `LocalStandaloneResourceManager` ONLY activates if Core is offline/disabled, and tests assert zero bypass when Core is online. |
| Circular imports between services/pipeline/planner | Strict dependency hierarchy: `errors/paths/db` -> `hardware/resources` -> `capabilities/registry` -> `workers/adapters` -> `planner/pipeline_engine` -> `domain services/master_brain` -> `api_v1/cli/mcp_bridge`. |
| Unstable distributed complexity blocking local quality | Remediate all 10 baseline quality/test gaps (Phase 2) and solidify local capability/pipeline/Electron stack (Phases 3–7) BEFORE implementing the Phase 8 remote node transport & multi-node harness. |

---

## 5. Phased Implementation Plan (Aligned to Initiative Section 18)

- **Phase 1 (Complete):** Architectural Audit & `ARCHITECTURE_REVIEW.md` + `implementation_plan.md`.
- **Phase 2:** Remediate all 10 quality & test gaps (GTCRN raw vs mastered SNR/SI-SNR/STOI, diarization annotated DER/JER + tunable clustering, streaming ASR transcript integrity & truncation fix, speaker-to-mic automated acoustic test + `builtin_mic` fix, real-time stage latency instrumentation, 30-min soak / reliability validation, expanded Demucs multi-genre suite, expanded dubbing/audiobook suite, exhaustive 23-tool MCP exercise, upstream `api_routes.txt` snapshot update).
- **Phase 3:** Capability abstraction, versioned manifest & adapter SDK (`backend/studio/capabilities.py`, `adapter_sdk.py`), safe transactional model swapping & rollback, configuration profiles (`Low Resource` .. `CPU Only`), installation/uninstall/cache management.
- **Phase 4:** Cross-platform CPU/GPU/ORT/DirectML hardware probes, 7 hardware profiles (`Entry`..`Distributed`), explainable recommendation engine, and interactive `SETUP.bat` / `scripts/setup_wizard.py` supporting `Minimal`/`Recommended`/`Full`/`Custom` + simulated hardware profile tests.
- **Phase 5:** First-class Pipeline Engine (`pipeline_engine.py`, `planner.py`) with versioned JSON/YAML DAGs, 10 built-in customizable templates, SQLite stage checkpoints, retry/resume, portability fallback substitution, and hardware-aware concurrency policies.
- **Phase 6:** Electron Standalone Product (`/audio-studio` full multi-tab workspace matching VoiceStudio design tokens & 22 locales: Dashboard, Model Library, Hardware/Runtime, Pipeline Studio, Workspace/Artifacts, Job Manager, Audio Tools, Node Manager, Settings + `/api/v1` proxy & WS fixes + Vitest UI tests).
- **Phase 7:** Core + Standalone unified `ResourceManager`, versioned Master Brain capability-invocation API (`POST /api/v1/brain/invoke`, CLI, MCP), guaranteeing all callers share one pipeline execution engine.
- **Phase 8:** Distributed Node Architecture (`node_agent.py`, `node_scheduler.py`, `node_transport.py`) with signed capability advertisements, artifact transfer + SHA-256 verification, replay/auth security, stage assignment, failure/disconnection recovery, and multi-process multi-node integration tests.
- **Phase 9:** Full regression, hardware simulation matrix, real-model validation on `T1` host, baseline comparison (`final-certification/` vs `post-certification/`), all 21 `docs/*.md` reference documents, and `FINAL_ENGINEERING_REPORT.md`.
