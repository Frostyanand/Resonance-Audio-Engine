# Model Catalogue & Explainable Recommendations

Implemented in `modules/audio-engine/backend/studio/model_registry.py` and `backend/studio/recommender.py`.

## Model Lifecycle States (`MODEL_STATES`)

Models are never marked ready simply because an adapter exists in code:
`REGISTERED` -> `NOT_INSTALLED` -> `DOWNLOADING` -> `INSTALLED` -> `VERIFIED` -> `READY` -> `LOADED` -> `BUSY` -> `UNLOADED` (with explicit `FAILED` and `UNSUPPORTED_ON_THIS_HARDWARE` error states).

## Explainable Recommendation Engine (`recommend_models_for_hardware`)

Supports four ranking priorities (`balanced`, `speed`, `quality`, `low_memory`) via `GET /api/v1/models/recommend?priority=...`:
1. Verifies runtime backend compatibility (`select_execution_backend`) against the host's installed providers (`cuda`, `cpu`, `onnx_cpu`, `onnx_dml`, etc.).
2. Evaluates RAM/VRAM headroom and checks whether `models_disk_free_gb` safely covers uninstalled downloads (`estimated_recommended_download_gb`).
3. Returns per-role `primary`, `alternatives`, `not_recommended` blockers, and human-readable `reason` explanations (e.g., rejecting heavy GPU music generation on 8 GB CPU-only machines while recommending remote/distributed offload).

## Verified Models Installed in Default Test Environment

- **ASR / VAD:** `studio/qwen3-asr-0.6b-int8` (`CPU`), `studio/faster-whisper-small` (`CUDA`), `studio/faster-whisper-large-v3-turbo` (`CUDA`), `studio/silero-vad-v5` (`ONNX/CPU`).
- **TTS & Cloning:** `studio/kokoro-int8-en` (`CPU`), `studio/indic-tiny-tts-english` (`CPU`), `k2-fsa/OmniVoice` (`CUDA`, `CC-BY-NC-4.0`), `studio/moss-tts-nano-100m` (`CUDA`, noted partial English pacing limitation).
- **Enhancement / Diarization / Stems / Music:** `studio/gtcrn-denoise` (`ONNX/CPU`), `studio/neural-diarizer` (`pyannote + WeSpeaker`), `demucs/htdemucs` (`CUDA`), `studio/ace-step-1.5-turbo` (`CUDA` INT8 + CPU/DiT offload via `.venv-acestep`).
