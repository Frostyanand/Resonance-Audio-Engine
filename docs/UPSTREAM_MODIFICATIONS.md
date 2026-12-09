# Upstream Modifications Log (`VoiceStudio-Labs/VoiceStudio` @ `aee7183fb`)

Every modification made to upstream VoiceStudio files is documented here so upstream syncs remain straightforward.

| File | Phase | Reason |
|---|---|---|
| `backend/main.py` | Phase 1 | Register additive `/api/v1` router (`studio.api_v1`), `StudioError` handler at app init, `reconcile_interrupted_jobs()` at startup, and `shutdown_pool()` at teardown. |
| `pyproject.toml` | Phase 1 | Add `audio-studio = "backend.studio.cli:main"` console script entrypoint. |
| `backend/mcp_server.py` | Phase 3 / Post-Cert P7 | Register Audio Studio MCP tools & resources (`studio.mcp_bridge`) and bypass ambient proxy env vars (`trust_env=not is_loopback`) for local loopback calls. |
| `tests/fixtures/api_routes.txt` & `tests/test_api_route_inventory.py` | Post-Cert P5/P8 | Synchronize route snapshot (`523` routes including `/api/v1/*`, `/pipelines/*`, `/brain/*`, `/nodes/*`) and `_ROUTE_FLOOR = 490`. |
| `electron/src/shared/web-api-routing.ts`, `electron.vite.config.ts`, `vite.web.config.ts` | Post-Cert P6 | Preserve `/api/v1/*` and `/api/v1/ws/*` proxy paths cleanly across dev & packaged Electron builds. |
| `electron/src/main/{ipc.ts,backend.ts,remote-backend.ts}`, `preload/index.d.ts`, `renderer/src/lib/api/websocket.ts` | Post-Cert P6 | Allow `/api/v1/ws/conversation/{session_id}` WebSocket URL resolution alongside legacy sockets. |
| `electron/src/renderer/src/features/audio-studio/*` | Post-Cert P6 | Expand standalone Audio Studio page into 9 organized tabs + `@xyflow/react` DAG canvas + Vitest component suite. |
