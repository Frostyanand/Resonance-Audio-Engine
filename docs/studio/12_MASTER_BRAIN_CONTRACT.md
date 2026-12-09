# Master Brain Decoupled Capability Contract (`v1.0.0`)

Implemented in `modules/audio-engine/backend/studio/master_brain.py`.

## Purpose & Decoupling Guarantee

Audio Studio never embeds or depends on an external conversational LLM / Jarvis Master Brain process. Instead, it publishes a versioned, self-describing contract (`BRAIN_CONTRACT_VERSION = "1.0.0"`) over HTTP, CLI, and MCP so any future Master Brain orchestrator can discover capabilities and execute audio tasks cleanly:

- **Contract Inspection (`GET /api/v1/brain/contract`):**
  - Returns `contract_version`, `standalone_mode`, detected `hardware_profile`, active `configuration_profile`, active model defaults per capability, and all supported capability descriptors (`asr`, `tts`, `vad`, `diarization`, `speech_enhancement`, `source_separation`, `music_generation`, `sfx_generation`, `dubbing`, `audiobook_generation`, `pipeline`).
- **Capability Execution (`POST /api/v1/brain/invoke`):**
  - Accepts `BrainInvokeRequestV1` (`capability`, `input_data`, `parameters`, optional `model_id` / `device`, `execution_mode`: `"sync"` or `"async_job"`, and `correlation_id`).
  - Routes through the shared Audio Studio runtime, capability services, `ExecutionPlanner`, and `PipelineEngine`.
  - Returns standardized `BrainInvokeResponseV1` (`ok`, `contract_version`, `capability`, `correlation_id`, `selected_model`, `execution_mode`, `job_id`, `result`).

## CLI & MCP Bindings

```powershell
# Export capability schema
.\.venv\Scripts\python.exe -m studio.cli --json brain contract

# Invoke SFX or any capability via contract
.\.venv\Scripts\python.exe -m studio.cli --json brain invoke --capability sfx_generation --input-json "{\"prompt\":\"notification chime\"}"
```

- FastMCP tools: `studio_brain_contract`, `studio_brain_invoke`.
