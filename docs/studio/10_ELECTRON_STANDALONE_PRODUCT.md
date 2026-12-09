# Electron Standalone Product (`/audio-studio`)

Location: `modules/audio-engine/electron/src/renderer/src/features/audio-studio/`.

## Standalone Architecture & Proxy Routing Fixes

- **Unified `/api/v1/*` Proxy Routing:** All Studio API clients (`studio-api.ts`) target `/api/v1/...` so Electron `app://` (`protocol.ts`) and Vite dev (`electron.vite.config.ts`, `vite.web.config.ts`, `web-api-routing.ts`) preserve `/api/v1/...` cleanly without stripping `v1` into 404 `/v1/...`.
- **WebSocket Support:** Extended `ipc.ts`, `backend.ts`, `remote-backend.ts`, `preload/index.d.ts`, `websocket.ts`, and Vite proxies to allow authenticated `/api/v1/ws/conversation/{session_id}` sockets.
- **Core-Offline Tolerance:** Dashboard, Hardware, and Job views gracefully degrade to `Standalone Mode` badges without erroring when Jarvis Core (`127.0.0.1:11440`) is stopped.

## 9 Integrated Workspace Sections

Matching VoiceStudio's Tailwind + Base UI design system (`Card`, `Badge`, `Tabs`, `Button`, `@xyflow/react`):
1. **Dashboard:** Hardware profile summary, active capability defaults with unload actions, memory pressure warnings, running jobs/DAG stats, and `<audio controls>` playback for generated artifacts.
2. **Model Library:** Filterable model catalogue, explainable hardware recommendation analyzer (`balanced`/`speed`/`quality`/`low_memory`), one-click Install, Set Active Default, Unload, and safe Remove.
3. **Hardware & Runtime:** Live CPU/ISA, RAM pressure, GPU/VRAM, available runtime backends, worker PIDs, Core/Standalone lease telemetry, and interactive Microphone / Speaker / WASAPI Loopback / Acoustic Speaker-to-Mic ASR diagnostics.
4. **Pipeline Studio:** Visual `@xyflow/react` DAG canvas, 10 template selector, stage builder (`+Enhance`, `+ASR`, `+TTS`), per-stage model override selectors, pre-run Execution Plan inspector, custom pipeline save, execution, and failed-run resume.
5. **Workspace:** File upload (`artifact://` URI), TTS synthesis, ASR transcription, Meeting diarization, raw GTCRN vs mastering DSP (`denoise_raw`, `conversation`, `narration`, `meeting`, `dubbing`, `music`, `raw`), HTDemucs stems, music queue, SFX, video dubbing, multi-chapter `.m4b` audiobooks, and live WebSocket conversation session controls.
6. **Job Manager:** Full queue status, progress percentages, error traces, job cancellation, and inline audio playback + download links.
7. **Audio Tools:** Standalone QC metrics, live ASR/TTS benchmark runner, and consented voice profile cloning management.
8. **Node Manager:** Distributed node inventory displaying online/offline health, GPU VRAM, and endpoint status.
9. **Settings:** Configuration profile selector (`Balanced`, `Fastest Response`, `High Quality`, `Low Resource`, `GPU Intensive`, `CPU Only`), per-capability device/model swapper, and online SQLite WAL backup trigger.
