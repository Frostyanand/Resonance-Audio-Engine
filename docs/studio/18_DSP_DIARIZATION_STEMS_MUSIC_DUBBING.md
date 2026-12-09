# DSP, Diarization, Stem Separation, Music, Dubbing & Audiobooks

## Speech Enhancement & Mastering (`dsp.py`)

- **Raw Neural Denoising (`profile="denoise_raw"`):** Runs `studio/gtcrn-denoise` directly at `1.0` wet without downstream compression/EQ, yielding measured **+10.35 dB SNR / +10.26 dB SI-SNR gain** at 5 dB input noise (`+8.75 dB` SNR gain at 10 dB input noise).
- **Mastering Profiles (`conversation`, `narration`, `meeting`, `dubbing`, `music`):** Apply Pedalboard HPF/EQ, gentle compression, and EBU R128 loudness normalization + true peak limiting while keeping raw denoised intermediates cleanly separated (`raw_denoised_artifact_uri`). Conversational speech is never routed through music mastering chains.

## Speaker Diarization (`diarization.py`)

- Supports both `sherpa_pyannote_neural` (`pyannote-segmentation-3.0 + WeSpeaker ResNet34 LM`) and `acoustic_cluster` (MFCC/spectral clustering) with configurable similarity/duration thresholds, stereo channel handling, overlap tagging, `speaker_unknown` confidence margin, chronological label remapping, and human speaker renaming.
- **Measured Behavior:** Achieves `DER < 0.25` and exact speaker count (`3` and `4` speakers) on VAD-aligned NPTEL multi-speaker mixes, while raw 3s-unaligned close-gap (`0.25s`) stress clips can over-split speakers (`5` clusters, `0.0` missed speech). Clearly configurable and benchmarked with Hungarian-matched `evaluate_diarization`.

## Stems, Music, SFX, Dubbing & Audiobooks

- **Stem Separation:** `demucs/htdemucs` on CUDA separating `vocals`, `drums`, `bass`, and `other`.
- **Music & SFX:** `studio/ace-step-1.5-turbo` (isolated `.venv-acestep`, INT8 weights + CPU/DiT offload for 6 GB GPUs) + procedural Foley SFX synthesis.
- **Dubbing & Audiobooks (`dubbing.py`):** Full video extraction -> diarized ASR -> glossary translation -> voice casting -> time-fitted TTS -> ducked background bed -> `.mp4` remux + `.srt`/`.vtt` subtitles, and chapterized `.m4b` audiobook exports.
