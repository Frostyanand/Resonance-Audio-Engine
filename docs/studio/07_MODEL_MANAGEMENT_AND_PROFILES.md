# Model Management, Safe Swapping & Configuration Profiles

Implemented across `model_registry.py`, `cache.py`, `worker_supervisor.py`, and `/api/v1/profiles*`.

## Configuration Profiles (`CONFIGURATION_PROFILES`)

Users can switch global behavior atomically via UI Settings, CLI (`profiles select`), HTTP (`POST /api/v1/profiles/select`), or MCP (`studio_profile_select`):
- `Low Resource`, `Balanced`, `High Quality`, `Fastest Response`, `GPU Intensive`, `CPU Only`, `Custom`.
- Settings persist across restarts in the SQLite `studio_preferences` table (`studio_db`).

## Transactional Model Swapping (`swap_capability_model`)

`POST /api/v1/capabilities/{capability}/swap`:
1. Validates that the requested `model_id` supports `capability` and selects a valid execution backend (`select_execution_backend`), checking live RAM/VRAM headroom.
2. Refuses unsafe operations if the currently loaded worker holds an active busy job.
3. Optionally performs a live load/smoke verification (`test_load=true`) via `WorkerSupervisor`; if loading fails, rolls back to the previous selection cleanly without corrupting active preferences.

## Safe Uninstall & Cache Cleanup

- `DELETE /api/v1/models/{model_id}` refuses deletion while any active worker is serving that model (`BUSY` / `LOADED` guard), returning HTTP `409 Conflict` until unloaded (`POST /api/v1/models/{model_id}/unload`).
- `StudioCacheManager` tracks intermediate audio outputs by SHA-256 and enforces bounded LRU + TTL cleanup without deleting model weights or source uploads.
