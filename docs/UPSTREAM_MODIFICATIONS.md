# Upstream Modifications Log (`VoiceStudio-Labs/VoiceStudio` @ `aee7183fb`)

Every modification made to upstream VoiceStudio files is documented here so upstream syncs remain straightforward.

| File | Phase | Reason |
|---|---|---|
| `backend/main.py` | Phase 1 | Register additive `/api/v1` router (`studio.api_v1`), `StudioError` handler, `reconcile_interrupted_jobs()` at startup, and `shutdown_pool()` at teardown. |
| `pyproject.toml` | Phase 1 | Add `audio-studio = "backend.studio.cli:main"` console script entrypoint. |
| `backend/mcp_server.py` | Phase 3 | Register Audio Studio MCP tools & resources (`studio.mcp_bridge.register_studio_mcp_tools`) inside `create_mcp_server()`. |
