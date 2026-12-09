# HTTP & WebSocket API Reference (`/api/v1/*`)

Mounted on FastAPI under `/api/v1` in `modules/audio-engine/backend/studio/api_v1.py`. All domain errors serialize cleanly via `StudioError` (`studio_error_handler`) with structured `ok: false`, `error_code`, `message`, `stage`, and `retryable`.

## Endpoint Families (`77+` Studio Routes Across `523` Total App Routes)

- **Health, Hardware & Capabilities:**
  - `GET /api/v1/health`, `GET /api/v1/ready`, `GET /api/v1/hardware`, `GET /api/v1/capabilities`
  - `GET /api/v1/capabilities/{capability}/resolve`, `POST /api/v1/capabilities/{capability}/swap`
  - `GET /api/v1/profiles`, `POST /api/v1/profiles/select`
- **Model Registry & Worker Lifecycle:**
  - `GET /api/v1/models`, `GET /api/v1/models/recommend`, `POST /api/v1/models/register`, `GET /api/v1/models/{id}/contract`
  - `POST /api/v1/models/{id}/install`, `POST /api/v1/models/{id}/load`, `POST /api/v1/models/{id}/unload`, `DELETE /api/v1/models/{id}`
  - `GET /api/v1/workers`, `POST /api/v1/workers/{id}/infer`, `POST /api/v1/workers/{id}/cancel`
- **Core / Standalone Resources & Jobs:**
  - `GET /api/v1/resources/leases`, `GET /api/v1/resources/status`, `GET /api/v1/resources/snapshots`, `POST /api/v1/resources/restore`, `GET /api/v1/resources/toolchain`
  - `POST /api/v1/jobs`, `GET /api/v1/jobs`, `GET /api/v1/jobs/{job_id}`, `GET /api/v1/jobs/{job_id}/events`, `POST /api/v1/jobs/{job_id}/cancel`
- **Audio Domain Capabilities:**
  - `POST /api/v1/transcribe`, `POST /api/v1/tts`, `GET /api/v1/voices`, `POST /api/v1/voices/clone`, `DELETE /api/v1/voices/{id}`
  - `POST /api/v1/enhance`, `POST /api/v1/dsp/qc`, `POST /api/v1/stems/separate`, `POST /api/v1/diarize`, `POST /api/v1/music/generate`, `POST /api/v1/sfx/generate`, `POST /api/v1/dub`, `POST /api/v1/longform/render`
  - `POST /api/v1/conversation/start`, `POST /api/v1/conversation/{sid}/turn`, `POST /api/v1/conversation/{sid}/barge-in`, `POST /api/v1/conversation/{sid}/stop`, `WS /api/v1/ws/conversation/{sid}`
  - `GET /api/v1/devices`, `POST /api/v1/devices/mic-test`, `POST /api/v1/devices/playback-test`, `POST /api/v1/devices/loopback-test`, `POST /api/v1/devices/acoustic-mic-test`
  - `POST /api/v1/telephony/calls`, `POST /api/v1/telephony/calls/{id}/approve`, `POST /api/v1/telephony/calls/{id}/turn`
- **Pipelines, Master Brain & Distributed Nodes:**
  - `GET /api/v1/pipelines`, `POST /api/v1/pipelines`, `POST /api/v1/pipelines/import`, `POST /api/v1/pipelines/plan`, `POST /api/v1/pipelines/{id}/execute`, `GET /api/v1/pipelines/runs/{run_id}`, `POST /api/v1/pipelines/runs/{run_id}/resume`, `POST /api/v1/pipelines/runs/{run_id}/cancel`, `GET /api/v1/pipelines/{id}/export`
  - `GET /api/v1/brain/contract`, `POST /api/v1/brain/invoke`
  - `GET /api/v1/nodes`, `POST /api/v1/nodes/register`, `POST /api/v1/nodes/heartbeat`, `POST /api/v1/nodes/{id}/revoke`, `POST /api/v1/nodes/schedule`, `POST /api/v1/remote/execute`, `POST /api/v1/nodes/artifacts/chunk`, `GET /api/v1/nodes/artifacts/{name}`
