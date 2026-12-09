# Capability Abstraction & Custom Adapter SDK

Implemented in `modules/audio-engine/backend/studio/capabilities.py` and `backend/studio/adapter_sdk.py`.

## Versioned Capability Contract (`ModelAdapterContractV1`)

Every model registered in Audio Studio exposes a normalized contract (`GET /api/v1/models/{model_id}/contract`) declaring:
- Identity: `model_id`, `display_name`, `version`, `provider`, `license`.
- Capabilities: one or more of 18 canonical `Capability` values (`asr`, `streaming_asr`, `vad`, `tts`, `voice_cloning`, `speaker_embedding`, `diarization`, `speech_enhancement`, `noise_suppression`, `source_separation`, `music_generation`, `sfx_generation`, `audio_classification`, `translation`, `forced_alignment`, `dubbing`, `audiobook_generation`, `audio_mastering`).
- Formats & Context: `supported_languages`, `input_formats`, `output_formats`, `supports_streaming`, `supports_voice_cloning`, `max_context_seconds`.
- Execution Matrix: `execution_combinations` listing valid `(backend, device, precision, quantization, min_vram_mb, recommended_vram_mb, min_ram_mb, recommended_ram_mb, cold_start_ms)` entries across `cuda`, `cpu`, `onnx_cpu`, `onnx_cuda`, `onnx_dml`, `mps`, `rocm`.

## Drop-In Manifest & Custom Adapter Extension

1. Drop a `.json` or `.yaml` manifest into `<models_dir>/manifests/` or `<data_dir>/models/manifests/` implementing `adapter_sdk.validate_custom_manifest_payload`.
2. Custom Python adapters subclass `ExampleCustomCapabilityAdapter` / `validate_custom_adapter_spec` and require explicit policy opt-in (`allow_custom_adapter_exec`) before executing arbitrary Python hooks.
3. No edits to domain orchestrators (`asr.py`, `tts.py`, `pipeline_engine.py`) or the Electron frontend are needed for new manifest-driven models.
