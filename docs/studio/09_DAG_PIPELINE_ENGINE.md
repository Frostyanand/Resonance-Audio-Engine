# Portable DAG Pipeline Engine

Implemented in `modules/audio-engine/backend/studio/pipeline_engine.py`.

## Pipeline Specification & Stage Contracts

- Pipelines are versioned JSON/YAML documents (`PipelineSpec`) defining `pipeline_id`, `name`, `version`, `retry_policy`, and an acyclic list of `stages` with `stage_id`, `stage_type`, `depends_on`, `model_id`, `execution_node`, and `parameters`.
- **13 Typed `StageContracts`:** `extract_audio`, `vad`, `enhance`, `asr`, `diarize`, `stem_separate`, `translate`, `tts`, `sfx_generate`, `music_generate`, `dub_mix`, `audiobook_render`, `master`.

## 10 Prebuilt Customizable Templates

Seeded automatically in SQLite (`studio_pipelines`):
1. `tpl_audio_transcription` (VAD -> ASR)
2. `tpl_transcription_diarization` (ASR + Diarize parallel -> Merge)
3. `tpl_enhance_transcription` (GTCRN Enhance -> ASR)
4. `tpl_audio_separation` (HTDemucs 4-stem split)
5. `tpl_video_dubbing` (Extract Audio -> Diarize -> Translate -> Dub Mix)
6. `tpl_audiobook_generation` (Chapterized long-form M4B render)
7. `tpl_realtime_conversation` (VAD -> ASR -> TTS response)
8. `tpl_music_mastering` (Music Generate -> Master LUFS/TP)
9. `tpl_speech_translation` (ASR -> Glossary Translate -> TTS)
10. `tpl_voice_processing` (Denoise -> Master)

## Persistence, Checkpointing & Portability

- Every run writes stage-by-stage state, timing, intermediate outputs, and structured logs to SQLite (`studio_pipeline_runs`), enabling resumption from the last clean checkpoint (`POST /api/v1/pipelines/runs/{run_id}/resume`) without re-running completed stages.
- Export (`GET /api/v1/pipelines/{id}/export?format=yaml|json`) and Import (`POST /api/v1/pipelines/import`) preserve logical structure even when executed on a machine with different installed models.
