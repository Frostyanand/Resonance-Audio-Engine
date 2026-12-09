# Hardware Detection & Adaptive Profiles

Implemented in `modules/audio-engine/backend/studio/hardware.py`.

## Probed Hardware Telemetry (`probe_hardware`)

- **OS & CPU:** OS/architecture, processor brand string, physical core count (`physical_cores`), logical thread count (`cpu_count`), and CPU ISA extensions (`avx2`, `avx512`, `neon`, `sse2`).
- **Memory & Pressure:** Total/free physical RAM (`total_ram_mb`, `free_ram_mb`), Windows pagefile limits, `usable_ram_budget_mb`, and dynamic `memory_pressure` (`low` / `moderate` / `high` / `critical`).
- **GPU & Accelerators:** Vendor-neutral multi-GPU list (`gpus`) via NVML / `nvidia-smi` (plus Apple MPS / DirectML / ROCm hooks), CUDA availability + toolkit version + SM compute capability, per-process GPU consumption, and runtime backend availability (`probe_available_runtime_backends()` -> `cpu`, `onnx_cpu`, `cuda`, `onnx_cuda`, `onnx_dml`, `mps`, `rocm`).
- **Storage & Devices:** Target model directory path (`models_storage_path`), free space (`models_disk_free_gb`), write-permission probe (`models_disk_writable`), physical audio device count (`audio_devices_count`), and Jarvis Core policy tier.

## Conceptual Hardware Profiles (`HARDWARE_PROFILES`)

| Profile | Typical Machine Target | Scheduling Characteristics |
|---|---|---|
| `Entry` | CPU-only or <2 GB VRAM, <=8 GB RAM | Lightweight quantized INT8/CPU models, sequential jobs |
| `Low` | 8–16 GB RAM, 2–4 GB VRAM | Light local inference, conservative concurrency |
| `Mid` | 16–32 GB RAM, 4–8 GB VRAM (or >=24 GB CPU workstation) | Quantized + offloaded GPU inference (e.g., RTX 4050 6 GB laptop) |
| `High` | 32–64 GB RAM, 8–16 GB VRAM | Larger checkpoints + concurrent lightweight workloads |
| `Enthusiast` | 64+ GB RAM, 16–24 GB VRAM | Full-precision models & un-offloaded neural music |
| `Workstation` | Multi-GPU or >=32 GB VRAM | Parallel heavy generation and high batch concurrency |
| `Distributed` | Multi-node cluster (>1 registered node) | Cross-machine DAG stage offloading |

Eligibility is evaluated dynamically against *measured free RAM/VRAM* rather than static tier assumptions alone. Core `T0`–`T4` policy tiers remain computed alongside profiles for Jarvis Core compatibility.
