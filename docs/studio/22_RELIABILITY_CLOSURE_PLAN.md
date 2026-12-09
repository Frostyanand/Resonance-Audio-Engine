# Reliability and Quality Closure Plan (Post-Certification Follow-up)

**Branch:** `post-cert-platform`  
**Pre-Closure Evidence Snapshots Preserved:**
- Immutable baseline: `workspaces/audio-engine/reports/final-certification/`
- Pre-closure benchmark snapshot: `workspaces/audio-engine/reports/post-certification/PRE_CLOSURE_BENCHMARKS.json`
- Pre-closure 30-min soak snapshot: `workspaces/audio-engine/reports/post-certification/PRE_CLOSURE_SOAK_30MIN_REPORT.json`

---

## 1. Established Pre-Closure State

- **Git Tree:** Branch `post-cert-platform` cleanly holds Phases 1–9 uncommitted work (preserving every deliverable).
- **Regression Baseline:**
  - `tests/audio_studio/` (`77` tests sequential): `76 passed, 1 failed` (`test_phase2_core_allocator.py::test_hardware_probe_and_toolchain_endpoints` observed `usable_ram_budget_mb = 2804 < 4096` after preceding heavy model suites; passes standalone in `1.41s`).
  - Upstream suites (`7` files): `243 passed, 1 xfailed, 0 failed`.
  - Electron (`CI=true`): `596/596` files (`5,017 passed | 34 skipped`) + `92/92` shared (`1,323 passed`), `tsc` & `vite build` green.
  - 30-Min Soak (`PRE_CLOSURE_SOAK_30MIN_REPORT.json`): `391` cycles in `1,808.25s`; `0` leaked Core leases, `0` orphaned workers, `-2,085.82 MB` RSS delta; `7` errors during concurrent Electron CI build (`5` insufficient-RAM denials at `504–705 MB` free RAM + `2` P0 self-collisions `priority=90` vs own `priority=95`); monotonic OS handle growth `+796` (`1,021 -> 1,817`).
  - Benchmarks (`PRE_CLOSURE_BENCHMARKS.json`): GTCRN raw `+10.35 dB` (`5 dB`) & `+8.75 dB` (`10 dB`) SNR gain; `sherpa_pyannote_neural` vs `acoustic_cluster` returned identical `5` speakers / `DER = 1.8422` on 3x3s `0.25s`-gap mix.

---

## 2. Root Causes & Remediation Plan

### P0-1: Monotonic Windows OS Handle Growth (`+796` handles / `391` cycles)
- **Root Cause Hypothesis to Profile:** Sustained cycle loop allocates `ConversationSession` objects retained unboundedly in `RealtimeConversationManager._sessions`, uncollected subprocess/Win32 process handles, HTTPX connection pools / worker sockets, ONNX/Sherpa detector instances per turn/session, and SQLite/temp file handles.
- **Fix & Validation:**
  1. Write `scripts/diagnose_handle_leak.py` instrumenting Win32 handle count, thread count, `gc` tracked objects, open files, sockets, and SQLite state across `start_session`, `run_turn_from_audio`, `stop`, `dsp.process_audio`, `workers.shutdown_all`, and `gc.collect()`.
  2. Fix every verified handle retention source (evict/prune stopped `ConversationSession`s & close VAD detectors, reuse or deterministically close HTTPX clients/worker process handles & pipes, clean up temp audio artifacts, run `reaper` cleanly without stopping daemon permanently on `shutdown_all` if reused or recreate cleanly).
  3. Run two repeated soak passes (`5-min` + `30-min`) demonstrating bounded, stabilized OS handle counts at equivalent lifecycle points, and write `workspaces/audio-engine/reports/post-certification/HANDLE_LIFECYCLE_REPORT.json`.

### P0-2: Core P0 Resource Lease Self-Collision (`priority=95` vs `priority=90`)
- **Verified Root Cause:** `JarvisCore.cs:1542` rejects any lease request with `priority < l.Priority` when memory is tight (`needRamEvict`) if an active lease has `ProtectedP0=True`. `ConversationSession.start()` holds a `P0` lease (`priority=95, protected_p0=True`), but child ASR (`asr.py`) and TTS (`tts.py`) calls via `WorkerSupervisor.ensure_worker` acquire worker leases at default `priority=90`, colliding with their own parent conversation session!
- **Fix & Validation:**
  1. Propagate optional `lease_priority` & `lease_protected_p0` (via `ConversationSession` / `TelephonyService` context) into `AudioTranscriber.transcribe_file`, `SpeechSynthesizer.synthesize`, `WorkerSupervisor.infer`, and `WorkerSupervisor.ensure_worker` so internal child operations inherit the parent P0 session's priority (`95`/`100`) instead of `90`, and ensure `ConversationSession.stop()` completes Core release before returning.
  2. Never weaken `JarvisCore.cs` P0 protections: external requests (`priority <= 90`) MUST still receive `409 busy_with_p0`.
  3. Add 9 deterministic tests covering back-to-back turns, overlapping turns, mid-turn cancellation, barge-in, worker crash recovery during P0, session completion/release, RAM exhaustion, competing lower-priority requests, and external P0 preemption protection.

### P0-3: Full 77-Test Reproducibility (`usable_ram_budget_mb = 2804 < 4096`)
- **Verified Root Cause:** Preceding heavy neural suites (`Demucs`, `ACE-Step`, `OmniVoice`, `MOSS-TTS-Nano`, `GTCRN`, `WeSpeaker`) leave in-process cached singletons (`_cached_denoiser`, Demucs PyTorch models, WeSpeaker/Silero ONNX sessions) + uncollected CUDA/Python memory across `reset_studio_runtime()` boundaries.
- **Fix & Validation:**
  1. Clear in-process model caches cleanly inside `reset_studio_runtime()` (plus `gc.collect()` and `torch.cuda.empty_cache()` when `torch.cuda.is_available()`), and ensure heavyweight tests release workers/tensors in `finally:`.
  2. Distinguish environmental memory insufficiency from test-induced RAM retention without weakening `assert hw["usable_ram_budget_mb"] >= 4096`.
  3. Re-run the full 77-test `tests/audio_studio` suite cleanly on idle hardware targeting `77 passed, 0 failed`.

### P1-1: Diarization Over-Splitting & Silent Backend Fallback
- **Verified Root Cause (`diarization.py:1133`):** `diarization_backend="sherpa_pyannote_neural"` bypassed `neural_wespeaker`, failed inside `_detect_turns_neural`, and silently fell back to `_detect_turns_acoustic`, yielding identical `5` speakers / `DER = 1.8422` as `acoustic_cluster`. Additionally, short `0.25s` gaps + sliding sub-windows without adjacent-turn cosine merging over-split speakers.
- **Fix & Validation:**
  1. Route explicit neural requests cleanly without silently substituting acoustic results unless `allow_fallback=True` (report actual backend used clearly!), tune VAD/segment merging, minimum cluster duration, normalized L2 embedding cosine similarity, and adjacent same-speaker merge hysteresis (no hardcoded speaker counts!).
  2. Add speaker-count confidence & uncertainty intervals (`speaker_count_confidence`, `uncertain_segments`).
  3. Build an 8-scenario annotated benchmark suite (long turns, `0.25s` close gaps, short utterances, 4 speakers, overlapping speech, similar voices, noisy/clean, Indian English) comparing neural vs acoustic independently, reporting DER, JER, speaker-count error, miss rate, false alarm, overlap precision, and overlap recall.

### P1-2: Expanded Speech Enhancement Evaluation (`GTCRN`)
- **Plan:** Build a paired multi-speaker (Indian English male & female, multiple recordings), multi-noise (`white`, `pink`, `fan`, `keyboard_typing`, `babble_speech`), multi-SNR (`0 dB`, `5 dB`, `10 dB`, `15 dB`) evaluation comparing (1) unprocessed noisy input, (2) raw GTCRN (`denoise_raw`), (3) GTCRN + HPF/EQ, and (4) full mastered (`conversation`/`narration`), reporting SNR gain, SI-SNR gain, spectral convergence, clipping, duration preservation, and STOI/PESQ availability (never inventing unavailable metrics).

### P1-3: Benchmark-Aware Hardware Recommendations
- **Plan:** Upgrade `backend/studio/recommender.py` to incorporate measured benchmark metrics (WER, RTF, VRAM, cold start) alongside hardware capacity across `lowest_resource`, `fastest_inference`, `best_quality`, `balanced`, `highest_supported_quality`, `cpu_only`, and `gpu_optimized`, labeling untested models honestly as `compatibility-based` vs `benchmark-based`, so 12 GB / 24 GB / Multi-GPU machines appropriately exploit higher-quality models (`faster-whisper-large-v3-turbo`, `k2-fsa/OmniVoice`, `ace-step-1.5-turbo`) when beneficial.

### P1-4: Distributed Security Boundary Clarification & Failure Tests
- **Plan:** Document clearly in docs & report that HMAC-SHA256 provides integrity/replay protection (not confidentiality/encryption), require TLS/SSH tunnel/VPN on untrusted LAN/WAN networks, add tests for interrupted chunked artifact transfer cleanup, duplicate idempotent requests, worker crash failover, and node revocation, and clearly distinguish same-host multi-process validation from physical multi-machine LAN/WAN (still partial until multi-host run).

---

## 3. Target Closure Acceptance Criteria

1. Bounded OS handles across two repeated soak runs -> `HANDLE_LIFECYCLE_REPORT.json`.
2. Zero P0 lease self-collisions across 9 deterministic conversation/Core tests.
3. Full `tests/audio_studio/` suite passing deterministically (`0` failed, no weakened assertions).
4. Measurably improved close-gap diarization (or honestly classified `PARTIAL` with complete DER/JER breakdown).
5. Representative multi-condition GTCRN enhancement evaluation.
6. Benchmark-aware 6-tier hardware recommendation matrix.
7. Distributed failure tests + honest security/network-scope classification.
8. Upstream backend suites (`243+` passed, `0` failed) & Electron (`CI=true bun run test`, `typecheck`, `locale:check`, `build`) green after final edits.
9. Updated `POST_CERT_BENCHMARKS.json`, `SOAK_30MIN_REPORT.json`, `HANDLE_LIFECYCLE_REPORT.json`, `FINAL_ENGINEERING_REPORT.md`, and `RELIABILITY_CLOSURE_REPORT.md`.
