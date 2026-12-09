# Execution Planner & Resource-Aware Concurrency

Implemented in `modules/audio-engine/backend/studio/planner.py`.

## Pre-Execution Planning (`ExecutionPlanner.create_plan`)

Before executing any job or multi-stage pipeline, `ExecutionPlanner` inspects live hardware telemetry (`HardwareSnapshot`), available backends, active memory headroom, and worker state to produce an inspectable `ExecutionPlan`:
- **Per-Stage Selection:** Assigns concrete `selected_model`, `selected_backend`, `selected_device`, `selected_precision`, `execution_node`, and `concurrency_policy`.
- **Cross-Machine Substitution:** If a requested model is missing or incompatible with the current machine's VRAM/RAM or backends, automatically substitutes the best compatible installed candidate for the required capability and records a structured `substitutions` entry explaining why.
- **Layer Contention Analysis:** Partitions topological DAG levels so heavy GPU models (such as exclusive neural music generation or concurrent large CUDA workers exceeding available VRAM) serialize safely (`exclusive` / `deferred`) while CPU preprocessing or lightweight stages can fan out (`shared`).

## Inspecting a Plan Before Execution

- HTTP: `POST /api/v1/pipelines/plan`
- CLI: `python -m studio.cli pipelines plan --id <pipeline_id>`
- MCP: `studio_pipeline_plan(pipeline_id, model_overrides)`
- Electron: Pipeline Studio -> **Inspect Plan** button displays `peak_estimated_vram_mb`, `peak_estimated_ram_mb`, model substitutions, and warnings.
