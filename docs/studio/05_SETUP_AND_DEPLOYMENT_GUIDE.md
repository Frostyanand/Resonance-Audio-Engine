# Setup & Deployment Guide

## Entry Points

- **Windows Interactive Setup (`SETUP.bat` / `scripts/setup.ps1` / `scripts/setup_wizard.py`):**
  - Detects CPU cores/ISA, RAM/pressure, GPU VRAM/CUDA, runtime backends, storage space, audio devices, and optional Jarvis Core connectivity.
  - Operates cleanly **with or without Jarvis Core** running.
- **Installation Modes:**
  - `--mode Minimal`: Core speech + VAD (`~200–500 MB`), low RAM footprint.
  - `--mode Recommended`: Balanced profile tailored to detected hardware (`Entry`..`Workstation`).
  - `--mode Full`: All feasible local capabilities within disk/RAM/VRAM safety guardrails.
  - `--mode Custom`: Interactive per-capability selection.
  - `--mode Skip`: Validates environment and writes `setup_installation_report.json` without downloading weights.

## Command Examples

```powershell
# Inspect hardware + explainable recommendations without downloading
.\.venv\Scripts\python.exe scripts\setup_wizard.py --mode skip --json

# Interactive wizard
SETUP.bat

# Automated recommended setup
.\.venv\Scripts\python.exe scripts\setup_wizard.py --mode recommended --yes
```

## Guardrails

- Setup refuses to initiate downloads that would exhaust available free space on the target models drive, explaining the exact deficit cleanly.
- Smoke checks verify loaded artifacts before transitioning installed weights to `READY`.
- Generates an auditable installation report at `<OMNIVOICE_DATA_DIR>/setup_installation_report.json`.
