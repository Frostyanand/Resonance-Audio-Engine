# Speech Pipelines: ASR, TTS, VAD, Voice Cloning & Real-Time Conversation

## Automatic Speech Recognition (`asr.py`, `asr_workers.py`, `vad.py`)

- **Silero VAD v5 (`studio/silero-vad-v5`):** Segments active speech cleanly before ASR and realtime turns.
- **ASR Backends:**
  - `studio/qwen3-asr-0.6b-int8` (`CPU`): Strong Indian English accuracy (`0.1834` WER on NPTEL corpus).
  - `studio/faster-whisper-small` (`CUDA`): Fast low-VRAM streaming/batch ASR (`361 MB` VRAM, `0.3089x` RTF).
  - `studio/faster-whisper-large-v3-turbo` (`CUDA`): Noise-resilient ASR (`1,131 MB` VRAM, `0.2216x` RTF).

## Text-to-Speech & Voice Cloning (`tts.py`, `tts_workers.py`, `voice_profiles.py`)

- **Preset Engines:** `studio/kokoro-int8-en` (`CPU`) and `studio/indic-tiny-tts-english` (`CPU`, fast Indian English).
- **Neural Cloning Engines:** `k2-fsa/OmniVoice` (`CUDA`, `2,335 MB` VRAM, `0.7111` speaker similarity, non-commercial `CC-BY-NC-4.0`) and `studio/moss-tts-nano-100m` (`CUDA`, partial English pacing limitation documented).
- **Consent & Scope Guardrails:** Voice profiles require `consent_acknowledged=true`, explicit permitted scopes (blocking restricted telephony cloning by default), and verifiable full deletion removing SQLite records + reference audio + cached speaker embeddings.

## Real-Time Streaming Voice Pipeline (`realtime_voice.py`)

- Implements Silero VAD windowing, NLMS acoustic echo suppression, partial (`partial_transcript`), segment finalization (`segment_final`), EOS tail flushing + `final_transcript`, clause-chunked TTS, and `<40 ms` barge-in preemption over `/api/v1/ws/conversation/{session_id}` alongside per-turn `stage_latencies_ms` telemetry.
