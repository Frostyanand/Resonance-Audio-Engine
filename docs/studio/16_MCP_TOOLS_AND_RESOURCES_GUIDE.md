# FastMCP Tools & Resources Guide

Defined in `modules/audio-engine/backend/mcp_server.py` and `modules/audio-engine/backend/studio/mcp_bridge.py`.

## Loopback Proxy Bypass Fix (`trust_env=False`)

In `mcp_server.py`, `_client(timeout)` inspects `_api_base()` and automatically sets `trust_env=False` whenever the backend host is `127.0.0.1`, `localhost`, or `::1`, ensuring ambient corporate `HTTP_PROXY` / `HTTPS_PROXY` environment variables never break local FastMCP tool calls.

## Studio MCP Surface (`32` Tools & `3` Resources)

- **Hardware & Models:** `studio_hardware`, `studio_models`, `studio_models_recommend`, `studio_model_install`, `studio_model_unload`, `studio_capabilities`, `studio_capability_swap`, `studio_profile_select`.
- **Jobs, Resources & Artifacts:** `studio_job_submit`, `studio_job_status`, `studio_job_cancel`, `studio_resources`, `studio_devices`, `studio_mic_test`.
- **Audio Processing:** `studio_transcribe`, `studio_tts`, `studio_voice_clone`, `studio_enhance`, `studio_stems`, `studio_diarize`, `studio_music_generate`, `studio_sfx_generate`, `studio_dub`, `studio_longform`.
- **Conversation & Telephony:** `studio_conversation_start`, `studio_telephony_call`.
- **DAG Pipelines:** `studio_pipelines_list`, `studio_pipeline_plan`, `studio_pipeline_execute`, `studio_pipeline_run_status`.
- **Master Brain & Distributed Cluster:** `studio_brain_contract`, `studio_brain_invoke`, `studio_nodes`, `studio_node_register`.
- **Read-Only MCP Resources:** `studio://hardware`, `studio://models`, `studio://resources/leases`.

All tool outputs pass through `scrub_fn` to mask local home paths (`C:\Users\<user>` -> `~`) and prevent credential leakage.
