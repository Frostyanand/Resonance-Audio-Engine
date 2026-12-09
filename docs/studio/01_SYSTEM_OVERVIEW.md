# System Overview — Adaptive Local AI Audio Studio

The **Jarvis-Automation Adaptive Local AI Audio Studio** (`modules/audio-engine/`) extends **VoiceStudio v0.5.10** (`aee7183fb`) into a hardware-adaptive, capability-abstracted, DAG-pipelined local AI audio platform.

## Core Design Principles

1. **Authoritative Resource Coordination (`UnifiedResourceManager`)**
   - When `jarvis-core.exe` (`127.0.0.1:11440`) is running, Audio Studio delegates every GPU/RAM lease, heartbeat, cooperative eviction, and snapshot restoration exclusively to Jarvis Core (`CoreResourceAdapter`), guaranteeing peaceful coexistence with other modules such as `Portable_Agentic-dev-kit`.
   - When Jarvis Core is offline, Audio Studio transitions automatically to `LocalStandaloneResourceManager` so the Electron app, HTTP API, CLI, and MCP server operate standalone without requiring external broker processes.
2. **Model-Agnostic Capability Layer (`backend/studio/capabilities.py`)**
   - Domain services (`asr.py`, `tts.py`, `dsp.py`, `diarization.py`, `music.py`, `dubbing.py`, `realtime_voice.py`, `telephony.py`) resolve abstract capabilities (`asr`, `tts`, `vad`, `diarization`, `speech_enhancement`, `source_separation`, `music_generation`, `sfx_generation`, `dubbing`, `audiobook_generation`) via `ModelRegistry` instead of hardcoding specific weights.
3. **Hardware-Adaptive Execution & Setup**
   - Dynamically probes CPU ISA flags, physical cores, host RAM/pagefile pressure, NVIDIA CUDA / DirectML / ROCm / MPS / ONNX Runtime providers, disk free space, and physical audio devices.
   - Classifies hosts across 7 conceptual profiles (`Entry` through `Distributed`) while remaining compatible with Jarvis Core `T0`–`T4` policy tiers.
4. **First-Class Portable DAG Pipelines & Distributed Readiness**
   - Multi-stage workflows run as validated DAGs (`PipelineSpec`) with pre-execution planning (`ExecutionPlan`), SQLite WAL checkpoints, resume/retry support, cross-machine capability fallback substitution, and HMAC-SHA256 authenticated multi-node stage dispatch (`backend/studio/distributed.py`).
