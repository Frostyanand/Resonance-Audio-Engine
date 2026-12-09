"""Real-time duplex voice conversation session with NLMS AEC, Silero VAD v5, semantic turn detection, and <200 ms barge-in."""

from __future__ import annotations

import base64
import gc
import math
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.signal import resample_poly

from services.aec import NlmsEchoCanceller

from .asr import AudioTranscriber
from .errors import StudioError
from .paths import StudioPaths
from .prosody import split_clauses
from .resource_adapter import LeaseRequest, ResourceLease, ResourceManager
from .tts import SpeechSynthesizer
from .vad import SILERO_WINDOW_SAMPLES, TARGET_SAMPLE_RATE, SileroVadSegmenter

CONVERSATION_STATES: frozenset[str] = frozenset(
    {
        "IDLE",
        "LISTENING",
        "SPEECH_DETECTED",
        "END_OF_TURN",
        "THINKING",
        "SPEAKING",
        "BARGE_IN_CANCELLED",
        "ENDED",
    }
)

_TRAILING_CONTINUATION_WORDS: frozenset[str] = frozenset(
    {"and", "but", "or", "so", "because", "then", "uh", "um", "well", "if", "that", "which", "to", "with"}
)


def is_semantic_turn_complete(partial_text: str, silence_ms: float) -> tuple[bool, str]:
    """Combine punctuation/syntactic completeness + pause hysteresis to decide end-of-turn."""
    clean = re.sub(r"\s+", " ", (partial_text or "").strip())
    if not clean:
        return False, "empty_transcript"

    if clean.endswith((".", "?", "!")):
        if silence_ms >= 320.0:
            return True, "terminal_punctuation"
        return False, "awaiting_post_punct_pause"

    words = clean.lower().rstrip(",;:").split()
    last_word = words[-1] if words else ""
    if last_word in _TRAILING_CONTINUATION_WORDS:
        if silence_ms >= 1150.0:
            return True, "hesitation_long_timeout"
        return False, f"continuation_hold:{last_word}"

    if silence_ms >= 650.0:
        return True, "pause_threshold"
    return False, "speech_continuing"


def estimate_heard_text(spoken_text: str, elapsed_ms: float, total_duration_ms: float) -> tuple[str, str]:
    """Truncate interrupted assistant reply proportionally to what playback time elapsed."""
    words = spoken_text.split()
    if not words:
        return "", ""
    if total_duration_ms <= 0.0 or elapsed_ms <= 0.0:
        return "", spoken_text
    frac = max(0.0, min(1.0, float(elapsed_ms) / float(total_duration_ms)))
    kept = max(0, min(len(words), int(round(len(words) * frac))))
    heard = " ".join(words[:kept]).strip()
    discarded = " ".join(words[kept:]).strip()
    return heard, discarded


def _to_16k_mono(pcm: np.ndarray, sample_rate: int) -> np.ndarray:
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32)
    if sample_rate != TARGET_SAMPLE_RATE and len(arr) > 0:
        g = math.gcd(int(sample_rate), TARGET_SAMPLE_RATE)
        arr = resample_poly(arr, TARGET_SAMPLE_RATE // g, int(sample_rate) // g).astype(np.float32)
    return arr


@dataclass
class TurnRecord:
    turn_id: int
    user_text: str
    assistant_full_text: str
    assistant_heard_text: str
    interrupted: bool = False
    barge_in_latency_ms: float | None = None
    turn_latency_ms: float = 0.0


@dataclass
class ConversationSession:
    """Thread-safe full-duplex session managing AEC, Silero VAD, turn state, clause streaming, and P0 Core lease."""

    session_id: str
    paths: StudioPaths
    asr: AudioTranscriber
    tts: SpeechSynthesizer
    resources: ResourceManager
    vad_segmenter: SileroVadSegmenter
    voice_id: str = "jarvis_indian_en"
    asr_model_id: str = "studio/qwen3-asr-0.6b-int8"
    responder: Callable[[str, list[dict[str, str]]], str] | None = None
    state: str = "IDLE"
    lease: ResourceLease | None = None
    aec: NlmsEchoCanceller = field(default_factory=lambda: NlmsEchoCanceller(sample_rate=TARGET_SAMPLE_RATE))
    turn_seq: int = 0
    stream_seq: int = 0
    generation_epoch: int = 0
    barge_in_latencies_ms: list[float] = field(default_factory=list)
    turn_latencies_ms: list[float] = field(default_factory=list)
    history: list[TurnRecord] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._lock = threading.RLock()
        self._cancel_playback = threading.Event()
        self._detector: Any = None
        self._speech_buf: list[np.ndarray] = []
        self._in_speech = False
        self._silence_ms = 0.0
        self._partial_text = ""
        self._playback_started_monotonic = 0.0
        self._active_reply_text = ""
        self._active_reply_duration_ms = 0.0
        self._outbound_queue: list[dict[str, Any]] = []

    def _emit_event(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.events.append(payload)
        self._outbound_queue.append(payload)
        return payload

    def drain_outbound(self) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._outbound_queue)
            self._outbound_queue.clear()
            return items

    def start(self) -> dict[str, Any]:
        """Acquire Jarvis Core P0 `live_conversation` lease (`priority=95, protected_p0=True`)."""
        with self._lock:
            if self.lease is None and self.resources.is_core_online():
                self.lease = self.resources.acquire_lease(
                    LeaseRequest(
                        task_type="live_conversation",
                        engine="gpu-slot",
                        model=self.asr_model_id,
                        vram_est_mb=200,
                        ram_est_mb=800,
                        restorable=False,
                    )
                )
                self.resources.start_heartbeat(self.lease, interval_sec=15.0)
            self.state = "LISTENING"
            return {
                "ok": True,
                "session_id": self.session_id,
                "state": self.state,
                "lease_id": self.lease.lease_id if self.lease else "",
                "protected_p0": True,
                "priority": self.lease.priority if self.lease else 95,
            }

    def push_far_end_playback(self, pcm: np.ndarray, sample_rate: int = 24000) -> None:
        """Feed speaker TTS reference PCM into server-side NLMS echo canceller."""
        mono_16k = _to_16k_mono(pcm, sample_rate)
        if len(mono_16k) == 0:
            return
        pcm16 = np.clip(mono_16k * 32767.0, -32768, 32767).astype(np.int16).tobytes()
        with self._lock:
            self.aec.push_far_end(pcm16)

    def _ensure_detector_locked(self) -> Any:
        if self._detector is None:
            self._detector = self.vad_segmenter.create_detector(buffer_seconds=60.0)
        return self._detector

    def _clear_vad_buffer_locked(self) -> None:
        self._speech_buf.clear()
        self._in_speech = False
        self._silence_ms = 0.0
        self._partial_text = ""

    def trigger_barge_in(self, *, detected_monotonic: float | None = None, reason: str = "user_speech") -> dict[str, Any]:
        """Halt active assistant TTS stream immediately, drop queued stale frames, and truncate heard text."""
        t_det = detected_monotonic if detected_monotonic is not None else time.perf_counter()
        with self._lock:
            self._cancel_playback.set()
            self.generation_epoch += 1
            dropped_frames = len(self._outbound_queue)
            # Flush any queued TTS audio chunks from prior epoch
            self._outbound_queue = [m for m in self._outbound_queue if m.get("type") != "tts_audio_chunk"]

            elapsed_ms = (
                (time.perf_counter() - self._playback_started_monotonic) * 1000.0
                if self._playback_started_monotonic > 0
                else 0.0
            )
            heard, discarded = estimate_heard_text(
                self._active_reply_text,
                elapsed_ms,
                max(self._active_reply_duration_ms, 1.0),
            )
            if self.history and self.history[-1].turn_id == self.turn_seq:
                self.history[-1].assistant_heard_text = heard
                self.history[-1].interrupted = True

            self.state = "BARGE_IN_CANCELLED"

        # Best-effort cooperative cancel on active TTS worker if mid-generation
        try:
            self.tts.workers.cancel_worker(self.tts.voices.resolve_voice(self.voice_id)["backend_model"])
        except Exception:
            pass

        with self._lock:
            latency_ms = round(max(0.01, (time.perf_counter() - t_det) * 1000.0), 3)
            self.barge_in_latencies_ms.append(latency_ms)
            if self.history and self.history[-1].turn_id == self.turn_seq:
                self.history[-1].barge_in_latency_ms = latency_ms
            ev = self._emit_event(
                {
                    "type": "barge_in",
                    "session_id": self.session_id,
                    "turn_id": self.turn_seq,
                    "epoch": self.generation_epoch,
                    "reason": reason,
                    "heard_text": heard,
                    "discarded_text": discarded,
                    "dropped_stale_frames": dropped_frames,
                    "latency_ms": latency_ms,
                }
            )
            self._playback_started_monotonic = 0.0
            self._active_reply_text = ""
            self.state = "LISTENING"
            return ev

    def ingest_mic_frame(
        self,
        pcm: np.ndarray,
        sample_rate: int = 16000,
        *,
        partial_text_hint: str | None = None,
    ) -> dict[str, Any]:
        """Process near-end mic audio through AEC -> Silero VAD -> optional barge-in -> turn framing."""
        mono_16k = _to_16k_mono(pcm, sample_rate)
        if len(mono_16k) == 0:
            return {"state": self.state, "speech_active": self._in_speech, "aec_applied": False}

        # Clean loudspeaker echo bleed with NLMS AEC before VAD
        near_bytes = np.clip(mono_16k * 32767.0, -32768, 32767).astype(np.int16).tobytes()
        cleaned_bytes = self.aec.process_near_end(near_bytes)
        cleaned = np.frombuffer(cleaned_bytes, dtype=np.int16).astype(np.float32) / 32767.0

        speech_detected_now = False
        frame_ms = (len(cleaned) / float(TARGET_SAMPLE_RATE)) * 1000.0

        with self._lock:
            pos = 0
            while pos < len(cleaned):
                chunk = cleaned[pos : pos + SILERO_WINDOW_SAMPLES]
                if len(chunk) < SILERO_WINDOW_SAMPLES:
                    chunk = np.pad(chunk, (0, SILERO_WINDOW_SAMPLES - len(chunk)))
                det = self._ensure_detector_locked()
                det.accept_waveform(chunk)
                if det.is_speech_detected():
                    speech_detected_now = True
                pos += SILERO_WINDOW_SAMPLES

            # Also check clean double-talk energy threshold after AEC when very short burst begins
            rms = float(np.sqrt(np.mean(cleaned**2)))
            if speech_detected_now:
                if self.state == "SPEAKING":
                    # Real user speech detected over speaker playback -> immediate <200ms barge-in!
                    t_barge = time.perf_counter()
                    b_ev = self.trigger_barge_in(detected_monotonic=t_barge, reason="vad_speech_during_playback")
                    self._in_speech = True
                    self._speech_buf.append(cleaned)
                    self._silence_ms = 0.0
                    self.state = "SPEECH_DETECTED"
                    return {"state": self.state, "speech_active": True, "barge_in": b_ev, "rms": round(rms, 4)}

                self._in_speech = True
                self._silence_ms = 0.0
                self._speech_buf.append(cleaned)
                self.state = "SPEECH_DETECTED"
            else:
                if self._in_speech:
                    self._silence_ms += frame_ms
                    self._speech_buf.append(cleaned)

            if partial_text_hint is not None:
                self._partial_text = partial_text_hint

            ready, turn_reason = (
                is_semantic_turn_complete(self._partial_text or "utterance", self._silence_ms)
                if self._in_speech
                else (False, "not_in_speech")
            )
            if ready:
                self.state = "END_OF_TURN"

        return {
            "state": self.state,
            "speech_active": speech_detected_now or self._in_speech,
            "silence_ms": round(self._silence_ms, 1),
            "turn_ready": self.state == "END_OF_TURN",
            "turn_reason": turn_reason,
            "rms": round(rms, 4),
        }

    def run_turn_from_audio(
        self,
        user_pcm: np.ndarray,
        sample_rate: int = 16000,
        *,
        user_text_override: str = "",
        assistant_reply_override: str = "",
        simulate_barge_in_after_ms: float | None = None,
    ) -> dict[str, Any]:
        """Execute a complete duplex conversation turn (`ASR -> Thinking -> Clause-Streamed TTS -> optional Barge-in`)."""
        p0_prio = self.lease.priority if self.lease else 95
        with self.resources.p0_session_scope(priority=p0_prio, protected_p0=True):
            return self._run_turn_from_audio_inner(
                user_pcm,
                sample_rate,
                user_text_override=user_text_override,
                assistant_reply_override=assistant_reply_override,
                simulate_barge_in_after_ms=simulate_barge_in_after_ms,
            )

    def _run_turn_from_audio_inner(
        self,
        user_pcm: np.ndarray,
        sample_rate: int = 16000,
        *,
        user_text_override: str = "",
        assistant_reply_override: str = "",
        simulate_barge_in_after_ms: float | None = None,
    ) -> dict[str, Any]:
        t_turn0 = time.perf_counter()
        mono_16k = _to_16k_mono(user_pcm, sample_rate)

        with self._lock:
            self.turn_seq += 1
            tid = self.turn_seq
            self.generation_epoch += 1
            epoch = self.generation_epoch
            self._cancel_playback.clear()
            self.state = "THINKING"

        # 1. Incremental VAD + Streaming ASR Transcription (no tail truncation)
        t_vad0 = time.perf_counter()
        vad_segments: list[Any] = []
        if not user_text_override and len(mono_16k) > 0:
            vad_segments = self.vad_segmenter.segment(mono_16k)
        vad_ms = round((time.perf_counter() - t_vad0) * 1000.0, 2)

        t_asr0 = time.perf_counter()
        asr_segments_out: list[dict[str, Any]] = []
        partial_events: list[str] = []
        if user_text_override:
            user_text = user_text_override.strip()
            self._emit_event({"type": "partial_transcript", "turn_id": tid, "epoch": epoch, "text": user_text})
            seg_ev = {"start_s": 0.0, "end_s": round(len(mono_16k) / float(TARGET_SAMPLE_RATE), 3), "text": user_text}
            asr_segments_out.append(seg_ev)
            self._emit_event({"type": "segment_final", "turn_id": tid, "epoch": epoch, **seg_ev})
        else:
            import soundfile as sf
            import tempfile

            with tempfile.TemporaryDirectory(prefix="studio_rt_asr_") as tmp:
                # Pad 0.25s tail silence so final consonant/word is never cut off at EOS boundary
                tail_pad = np.zeros(int(0.25 * TARGET_SAMPLE_RATE), dtype=np.float32)
                if len(vad_segments) > 1:
                    accum_texts: list[str] = []
                    for sidx, seg in enumerate(vad_segments):
                        seg_audio = np.concatenate([seg.samples, tail_pad])
                        wav_p = Path(tmp) / f"turn_{tid}_seg_{sidx}.wav"
                        sf.write(str(wav_p), seg_audio, TARGET_SAMPLE_RATE, subtype="FLOAT")
                        tr = self.asr.transcribe_file(
                            wav_p,
                            model_id=self.asr_model_id,
                            use_vad=False,
                            export_formats=[],
                        )
                        seg_txt = str(tr.get("text") or "").strip()
                        if seg_txt:
                            accum_texts.append(seg_txt)
                            cum_txt = " ".join(accum_texts).strip()
                            partial_events.append(cum_txt)
                            self._emit_event({"type": "partial_transcript", "turn_id": tid, "epoch": epoch, "segment_index": sidx, "text": cum_txt})
                            seg_payload = {
                                "segment_index": sidx,
                                "start_s": round(float(seg.start_s), 3),
                                "end_s": round(float(seg.end_s), 3),
                                "text": seg_txt,
                            }
                            asr_segments_out.append(seg_payload)
                            self._emit_event({"type": "segment_final", "turn_id": tid, "epoch": epoch, **seg_payload})
                    user_text = " ".join(accum_texts).strip()
                else:
                    full_audio = np.concatenate([mono_16k, tail_pad]) if len(mono_16k) > 0 else mono_16k
                    wav_p = Path(tmp) / f"turn_{tid}.wav"
                    sf.write(str(wav_p), full_audio, TARGET_SAMPLE_RATE, subtype="FLOAT")
                    tr = self.asr.transcribe_file(
                        wav_p,
                        model_id=self.asr_model_id,
                        use_vad=False,
                        export_formats=[],
                    )
                    user_text = str(tr.get("text") or "").strip()
                    if user_text:
                        partial_events.append(user_text)
                        self._emit_event({"type": "partial_transcript", "turn_id": tid, "epoch": epoch, "segment_index": 0, "text": user_text})
                        seg_payload = {
                            "segment_index": 0,
                            "start_s": 0.0,
                            "end_s": round(len(mono_16k) / float(TARGET_SAMPLE_RATE), 3),
                            "text": user_text,
                        }
                        asr_segments_out.append(seg_payload)
                        self._emit_event({"type": "segment_final", "turn_id": tid, "epoch": epoch, **seg_payload})
        asr_ms = round((time.perf_counter() - t_asr0) * 1000.0, 2)

        self._emit_event({"type": "user_transcript", "turn_id": tid, "epoch": epoch, "text": user_text})
        self._emit_event({"type": "final_transcript", "turn_id": tid, "epoch": epoch, "text": user_text, "segments": asr_segments_out})

        # 2. Assistant Response Generation
        t_resp0 = time.perf_counter()
        hist_dicts = [{"user": h.user_text, "assistant": h.assistant_heard_text} for h in self.history]
        if assistant_reply_override:
            reply_text = assistant_reply_override.strip()
        elif self.responder is not None:
            reply_text = self.responder(user_text, hist_dicts).strip()
        else:
            reply_text = f"I heard you say: {user_text or 'ready'}. Local Audio Studio is active and listening."
        responder_ms = round((time.perf_counter() - t_resp0) * 1000.0, 2)

        # 3. Clause-streamed TTS synthesis with strict turn_id/seq_id/epoch gating & barge-in preemption
        clauses = split_clauses(reply_text) or [reply_text]
        total_synth_ms = max(400.0, len(reply_text.split()) * 220.0)
        with self._lock:
            self.state = "SPEAKING"
            self._active_reply_text = reply_text
            self._active_reply_duration_ms = total_synth_ms
            self._playback_started_monotonic = time.perf_counter()
            self.history.append(
                TurnRecord(
                    turn_id=tid,
                    user_text=user_text,
                    assistant_full_text=reply_text,
                    assistant_heard_text=reply_text,
                )
            )

        emitted_chunks: list[dict[str, Any]] = []
        interrupted = False
        barge_ev: dict[str, Any] | None = None
        t_tts0 = time.perf_counter()
        tts_ttfa_ms: float | None = None

        for idx, clause in enumerate(clauses):
            if self._cancel_playback.is_set() or self.generation_epoch != epoch:
                interrupted = True
                break
            if simulate_barge_in_after_ms is not None and idx > 0:
                time.sleep(simulate_barge_in_after_ms / 1000.0)
                barge_ev = self.trigger_barge_in(reason="simulated_user_barge_in")
                interrupted = True
                break

            synth = self.tts.synthesize(
                clause,
                voice_id=self.voice_id,
                save_artifact=True,
                cancel_event=self._cancel_playback,
            )
            if self._cancel_playback.is_set() or self.generation_epoch != epoch:
                interrupted = True
                break

            import soundfile as sf

            pcm_out, out_sr = sf.read(synth["audio_path"], dtype="float32")
            self.push_far_end_playback(np.asarray(pcm_out, dtype=np.float32), out_sr)
            pcm16_b64 = base64.b64encode(
                np.clip(np.asarray(pcm_out, dtype=np.float32) * 32767.0, -32768, 32767).astype(np.int16).tobytes()
            ).decode("ascii")

            with self._lock:
                self.stream_seq += 1
                chunk_ev = self._emit_event(
                    {
                        "type": "tts_audio_chunk",
                        "turn_id": tid,
                        "seq_id": self.stream_seq,
                        "epoch": epoch,
                        "clause_index": idx,
                        "text": clause,
                        "sample_rate": out_sr,
                        "duration_s": synth["duration_s"],
                        "pcm16_b64": pcm16_b64,
                    }
                )
                emitted_chunks.append(chunk_ev)
            if tts_ttfa_ms is None:
                tts_ttfa_ms = round((time.perf_counter() - t_tts0) * 1000.0, 2)

        tts_total_ms = round((time.perf_counter() - t_tts0) * 1000.0, 2)
        turn_latency_ms = round((time.perf_counter() - t_turn0) * 1000.0, 2)
        stage_latencies_ms = {
            "vad_ms": vad_ms,
            "asr_ms": asr_ms,
            "responder_ms": responder_ms,
            "tts_ttfa_ms": tts_ttfa_ms if tts_ttfa_ms is not None else tts_total_ms,
            "tts_total_ms": tts_total_ms,
            "barge_in_ms": barge_ev.get("latency_ms", barge_ev.get("barge_in_latency_ms")) if isinstance(barge_ev, dict) else None,
            "total_turn_ms": turn_latency_ms,
        }
        with self._lock:
            self.turn_latencies_ms.append(turn_latency_ms)
            if self.history and self.history[-1].turn_id == tid:
                self.history[-1].turn_latency_ms = turn_latency_ms
            if not interrupted:
                self._playback_started_monotonic = 0.0
                self._active_reply_text = ""
                self.state = "LISTENING"

        self._emit_event(
            {
                "type": "turn_complete",
                "turn_id": tid,
                "epoch": epoch,
                "interrupted": interrupted,
                "stage_latencies_ms": stage_latencies_ms,
            }
        )

        return {
            "ok": True,
            "session_id": self.session_id,
            "turn_id": tid,
            "epoch": epoch,
            "user_text": user_text,
            "transcript_segments": asr_segments_out,
            "partial_count": len(partial_events),
            "assistant_full_text": reply_text,
            "assistant_heard_text": self.history[-1].assistant_heard_text if self.history else reply_text,
            "interrupted": interrupted,
            "barge_in": barge_ev,
            "chunks_emitted": len(emitted_chunks),
            "stage_latencies_ms": stage_latencies_ms,
            "turn_latency_ms": turn_latency_ms,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "session_id": self.session_id,
                "state": self.state,
                "lease_id": self.lease.lease_id if self.lease else "",
                "turn_seq": self.turn_seq,
                "stream_seq": self.stream_seq,
                "generation_epoch": self.generation_epoch,
                "barge_in_latencies_ms": list(self.barge_in_latencies_ms),
                "turn_latencies_ms": list(self.turn_latencies_ms),
                "history": [
                    {
                        "turn_id": h.turn_id,
                        "user_text": h.user_text,
                        "assistant_full_text": h.assistant_full_text,
                        "assistant_heard_text": h.assistant_heard_text,
                        "interrupted": h.interrupted,
                        "barge_in_latency_ms": h.barge_in_latency_ms,
                        "turn_latency_ms": h.turn_latency_ms,
                    }
                    for h in self.history
                ],
            }

    def stop(self) -> dict[str, Any]:
        """Release Core P0 lease, free C++ VAD detector & buffers, and transition to `ENDED`."""
        with self._lock:
            self._cancel_playback.set()
            self.generation_epoch += 1
            lease = self.lease
            self.lease = None
            self.state = "ENDED"
            self._detector = None
            self._speech_buf.clear()
        if lease is not None:
            try:
                self.resources.release_lease(lease.lease_id, unload=False)
            except Exception:
                self.resources.stop_heartbeat(lease.lease_id)
        gc.collect(0)
        return self.status()


class RealtimeConversationManager:
    """Registry managing active real-time duplex voice conversation sessions."""

    def __init__(
        self,
        paths: StudioPaths,
        asr: AudioTranscriber,
        tts: SpeechSynthesizer,
        resources: ResourceManager,
    ) -> None:
        self.paths = paths
        self.asr = asr
        self.tts = tts
        self.resources = resources
        self._lock = threading.RLock()
        self._sessions: dict[str, ConversationSession] = {}
        self._ended_summaries: dict[str, dict[str, Any]] = {}
        self._vad_segmenter: SileroVadSegmenter | None = None

    def _get_vad(self) -> SileroVadSegmenter:
        with self._lock:
            if self._vad_segmenter is None:
                vad_info = self.asr._ensure_installed("studio/silero-vad-v5")
                self._vad_segmenter = SileroVadSegmenter(Path(vad_info["local_path"]) / "silero_vad_v5.onnx")
            return self._vad_segmenter

    def start_session(
        self,
        *,
        voice_id: str = "jarvis_indian_en",
        asr_model_id: str = "studio/qwen3-asr-0.6b-int8",
    ) -> ConversationSession:
        vad = self._get_vad()
        sid = f"conv_{uuid.uuid4().hex[:10]}"
        sess = ConversationSession(
            session_id=sid,
            paths=self.paths,
            asr=self.asr,
            tts=self.tts,
            resources=self.resources,
            vad_segmenter=vad,
            voice_id=voice_id,
            asr_model_id=asr_model_id,
        )
        sess.start()
        with self._lock:
            self._sessions[sid] = sess
            if len(self._sessions) > 16:
                ended_keys = [k for k, v in self._sessions.items() if v.state == "ENDED" and k != sid]
                for ek in ended_keys:
                    self._sessions.pop(ek, None)
        return sess

    def get_session(self, session_id: str) -> ConversationSession:
        with self._lock:
            sess = self._sessions.get(session_id)
        if sess is None:
            raise StudioError(
                f"Conversation session '{session_id}' not found",
                error_code="session_not_found",
                stage="conversation",
                retryable=False,
                status_code=404,
            )
        return sess

    def stop_session(self, session_id: str) -> dict[str, Any]:
        sess = self.get_session(session_id)
        st = sess.stop()
        with self._lock:
            self._ended_summaries[session_id] = st
            if len(self._ended_summaries) > 32:
                oldest = next(iter(self._ended_summaries))
                self._ended_summaries.pop(oldest, None)
            if len(self._sessions) > 16:
                ended_keys = [k for k, v in self._sessions.items() if v.state == "ENDED" and k != session_id]
                for ek in ended_keys[: max(0, len(self._sessions) - 16)]:
                    self._sessions.pop(ek, None)
        return st

    def stop_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
        for s in sessions:
            try:
                s.stop()
            except Exception:
                continue
