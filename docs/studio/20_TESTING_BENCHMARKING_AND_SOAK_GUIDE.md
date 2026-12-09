# Testing, Benchmarking & Soak Validation Guide

## Automated Verification Commands

```powershell
# 1. Static analysis & typing (0 issues required)
cd modules\audio-engine
.\.venv\Scripts\python.exe -m ruff check backend\studio tests\audio_studio scripts\setup_wizard.py scripts\run_soak_validation.py
.\.venv\Scripts\ty.exe check backend\studio

# 2. Route inventory regression guard (523 live routes)
.\.venv\Scripts\python.exe scripts\dump_api_routes.py
.\.venv\Scripts\python.exe -m pytest tests\test_api_route_inventory.py -n 0 -v

# 3. Full Audio Studio suite (all 18 test modules)
$env:HF_HUB_OFFLINE="1"
.\.venv\Scripts\python.exe -m pytest tests\audio_studio -n 0 -v

# 4. Electron standalone checks & build
cd electron
$env:CI="true"
bun run locale:check
bun run typecheck
bun run test
bun run build
```

## Benchmarking & 30-Minute Soak Validation

- `scripts/run_post_cert_benchmarks.py`: Captures live hardware telemetry, 9-host simulated profile recommendation matrix, raw vs mastered GTCRN enhancement (`SNR`/`SI-SNR`/`SC`), neural vs clustering diarization (`DER`/`JER`), and end-to-end DAG pipeline timing to `workspaces/audio-engine/reports/post-certification/POST_CERT_BENCHMARKS.json`.
- `scripts/run_soak_validation.py --duration-sec 1800`: Exercises sustained turn cycles, barge-in preemption, worker lifecycle cleanup, RSS/VRAM tracking, handle count checks, Core lease leak verification, and SQLite WAL integrity.
