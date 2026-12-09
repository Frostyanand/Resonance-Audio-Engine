# CLI Reference (`studio.cli` / `audio-studio`)

Invoke directly via:
```powershell
cd modules\audio-engine\backend
..\.venv\Scripts\python.exe -m studio.cli --json <command>
```

## Available Command Groups

1. `hardware` — Probe live CPU, RAM pressure, GPU VRAM, backends, disk, and policy tier.
2. `capabilities` — List supported capabilities & active model selections; `swap --capability <cap> --model-id <id>`.
3. `profiles` — `profiles list`, `profiles select --profile <name>`.
4. `models` — `list`, `recommend --priority balanced`, `install --model-id ...`, `load`, `unload`, `uninstall`.
5. `jobs` — Submit, inspect, wait, or cancel persistent SQLite-backed jobs.
6. `transcribe` — Run ASR + Silero VAD with optional hotwords and SRT/VTT/JSON/MD exports.
7. `tts` — Generate speech with preset/cloned voices, emotion, and delivery plans.
8. `voices` — Register consented cloning profiles and enforce consent scopes.
9. `enhance` / `stems` — Run GTCRN denoiser, Pedalboard DSP profiles, QC checks, or HTDemucs stem separation.
10. `diarize` — Multi-speaker diarization with speaker rename and meeting summaries.
11. `music` / `sfx` — Generate stereo music via ACE-Step 1.5 Turbo or procedural sound effects.
12. `dub` / `longform` — Video dubbing (`.mp4`) and chapterized audiobook rendering (`.m4b`).
13. `devices` — `list`, `mic-test`, `playback-test`, `loopback-test`, `acoustic-test` (speaker-to-mic ASR roundtrip).
14. `pipelines` — `list`, `plan --id <id>`, `run --id <id> --input-json '{...}'`.
15. `brain` — `contract`, `invoke --capability <cap> --input-json '{...}'`.
16. `nodes` — `list`, `register --id <id> --url <http://...>`, `revoke --id <id>`.
