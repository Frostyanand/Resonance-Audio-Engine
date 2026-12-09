# Architecture & Component Boundaries

```
+-------------------------------------------------------------------------+
| Callers: Electron Desktop App | Headless HTTP/WS API | CLI | FastMCP   |
|          External Master Brain (`v1.0.0` Capability Contract)           |
+-------------------------------------------------------------------------+
                                   |
                                   v
+-------------------------------------------------------------------------+
| Studio Control Plane (`modules/audio-engine/backend/studio/`)           |
| - `api_v1.py`: Versioned `/api/v1/*` FastAPI + WebSocket router         |
| - `master_brain.py`: Decoupled Brain contract (`GET /brain/contract`)    |
| - `planner.py` & `pipeline_engine.py`: DAG validation, plan, checkpoints |
| - `capabilities.py`, `recommender.py`, `model_registry.py`, `adapter_sdk`|
| - `jobs.py`, `cache.py`, `artifacts.py`, `db.py` (SQLite WAL)            |
+-------------------------------------------------------------------------+
          |                             |                          |
          v                             v                          v
+--------------------+      +-----------------------+      +----------------+
| ResourceManager    |      | WorkerSupervisor      |      | Distributed    |
| - CoreResource     |      | - Isolated Subprocess |      | Coordinator    |
| - LocalStandalone  |      |   (`worker_host.py`)  |      | - NodeRegistry |
|   (Core offline)   |      | - `.venv` / `.venv-   |      | - HMAC Signer  |
|                    |      |   acestep` runtimes   |      | - Chunked Sync |
+--------------------+      +-----------------------+      +----------------+
```

## Preserved Upstream Foundation

- Upstream VoiceStudio `backend/api/routers/*` (48 routers), `backend/main.py`, and the 22-locale Electron + React shell remain intact.
- Additive `/api/v1/*` routes coexist cleanly with upstream endpoints, tracked deterministically via `scripts/dump_api_routes.py` -> `tests/fixtures/api_routes.txt` (`523` verified routes).
- Isolated model workers run in separate Python subprocesses (`worker_host.py`) so heavy CTranslate2, PyTorch, or ONNX runtimes can be unloaded cleanly to reclaim GPU VRAM without restarting the HTTP control plane.
