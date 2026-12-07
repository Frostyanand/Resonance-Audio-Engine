from __future__ import annotations

import base64
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx
import numpy as np
import soundfile as sf

from .asr import AsrManager, resample_to_16k
from .config import EnginePaths, load_active_profile
from .core_client import CoreClientError, JarvisCoreClient
from .playback import AudioPlaybackQueue
from .storage import AudioStorage
from .tts import TtsManager, split_clauses
from .vad import SileroVadEndpoint


@dataclass
class LiveSession:
    session_id: str
    mode: str
    profile_name: str
    voice_id: str
    token: str
    lease_id: str
    master_mode: str
    master_model: str
    dry_run_audio: bool
    vad: SileroVadEndpoint
    playback: AudioPlaybackQueue
    session_dir: Path
    history: list[dict[str, str]] = field(default_factory=list)
    active_assistant_turn_id: str = ""
    active_assistant_full_text: str = ""
    closed: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


class SessionManager:
    """Manages P0 live conversation sessions, VAD -> ASR -> Master -> TTS + barge-in."""

    def __init__(
        self,
        paths: EnginePaths,
        storage: AudioStorage,
        core: JarvisCoreClient,
        asr: AsrManager,
        tts: TtsManager,
    ) -> None:
        self.paths = paths
        self.storage = storage
        self.core = core
        self.asr = asr
        self.tts = tts
        self._lock = threading.Lock()
        self._sessions: dict[str, LiveSession] = {}

    def start_session(
        self,
        *,
        mode: str = "voice_command",
        voice_id: str = "",
        master_mode: str = "external",
        master_model: str = "qwen3.5:9b",
        dry_run_audio: bool = False,
        min_silence_duration: float = 0.45,
        warm_models: bool = True,
    ) -> LiveSession:
        prof = load_active_profile(self.paths)
        prof_name = prof.get("selected_profile", "laptop_6gb")
        lv = prof.get("live_voice") or {}

        # Acquire P0 protected slot from Jarvis Core (gracefully skips if core offline only in dry-run unit tests)
        lease_id = ""
        if self.core.health() or not dry_run_audio:
            try:
                lease = self.core.acquire(
                    module="audio-live-p0",
                    engine="gpu-slot",
                    model=lv.get("asr_model", "qwen3-asr-0.6b-int8"),
                    domain="audio",
                    vram_est_mb=int(lv.get("vram_est_mb", 0)),
                    ram_est_mb=1800,
                    priority=int(lv.get("priority", 95)),
                    protected_p0=True,
                    exclusive=False,
                    ttl_sec=900,
                )
                lease_id = lease.get("lease_id", "")
            except CoreClientError:
                raise
            except Exception:
                if not dry_run_audio:
                    raise

        vad_path = self.paths.models_audio_root / "vad" / "silero-vad-v5" / "silero_vad_v5.onnx"
        vad = SileroVadEndpoint(vad_path, min_silence_duration=min_silence_duration)
        if warm_models:
            self.asr.warmup(lv.get("asr_model"))
            self.tts.warmup(lv.get("tts_model"))

        sid = f"sess_{uuid.uuid4().hex[:12]}"
        tok = secrets.token_urlsafe(24)
        sdir = self.paths.sessions_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)
        resolved_voice = self.tts.voices.resolve_voice(voice_id or None, context="conversation")["voice_id"]

        sess = LiveSession(
            session_id=sid,
            mode=mode,
            profile_name=prof_name,
            voice_id=resolved_voice,
            token=tok,
            lease_id=lease_id,
            master_mode=master_mode,
            master_model=master_model,
            dry_run_audio=dry_run_audio,
            vad=vad,
            playback=AudioPlaybackQueue(dry_run=dry_run_audio),
            session_dir=sdir,
        )
        self.storage.create_session(
            session_id=sid,
            mode=mode,
            profile=prof_name,
            voice_id=resolved_voice,
            token=tok,
            lease_id=lease_id,
            metadata={"master_mode": master_mode, "master_model": master_model},
        )
        with self._lock:
            self._sessions[sid] = sess
        return sess

    def get_session(self, session_id: str) -> LiveSession | None:
        with self._lock:
            return self._sessions.get(session_id)

    def stop_session(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            sess = self._sessions.pop(session_id, None)
        if not sess:
            db_sess = self.storage.get_session(session_id)
            if db_sess and db_sess["status"] != "stopped":
                self.storage.update_session_status(session_id, "stopped")
            return {"ok": True, "session_id": session_id, "already_stopped": True}

        sess.closed = True
        summary = sess.playback.interrupt()
        if sess.lease_id:
            self.core.release(lease_id=sess.lease_id, unload=True)
        self.storage.update_session_status(session_id, "stopped", lease_id="")
        return {
            "ok": True,
            "session_id": session_id,
            "interrupted_on_stop": bool(summary.flushed_segments > 0 or summary.played_ms > 0),
            "turns_count": len(self.storage.get_session_turns(session_id)),
        }

    def interrupt_session_playback(self, session_id: str) -> dict[str, Any]:
        sess = self.get_session(session_id)
        if not sess:
            raise KeyError(f"Unknown active session: {session_id}")
        summary = sess.playback.interrupt()
        with sess.lock:
            if sess.active_assistant_turn_id and summary.heard_text:
                self.storage.add_turn(
                    turn_id=sess.active_assistant_turn_id,
                    session_id=sess.session_id,
                    role="assistant",
                    raw_text=sess.active_assistant_full_text,
                    normalized_text=summary.heard_text,
                    heard_text=summary.heard_text,
                    interrupted=True,
                    tts_model=self.tts.default_model_id(),
                )
                # Truncate in-memory LLM history to what user actually heard!
                for msg in reversed(sess.history):
                    if msg["role"] == "assistant":
                        msg["content"] = f"{summary.heard_text} [interrupted by user]"
                        break
            sess.active_assistant_turn_id = ""
            sess.active_assistant_full_text = ""

        return {
            "ok": True,
            "session_id": session_id,
            "playback_id": summary.interrupted_playback_id,
            "flushed_segments": summary.flushed_segments,
            "heard_text": summary.heard_text,
            "unheard_text": summary.unheard_text,
            "played_ms": summary.played_ms,
            "stop_latency_ms": summary.stop_latency_ms,
        }

    def _finalize_user_segment(self, sess: LiveSession, segment_16k: np.ndarray, hotwords: str = "") -> dict[str, Any]:
        turn_id = f"turn_{uuid.uuid4().hex[:10]}"
        wav_path = sess.session_dir / f"{turn_id}.wav"
        sf.write(str(wav_path), segment_16k, 16000)
        art = self.storage.register_artifact(
            wav_path,
            kind="user_turn_audio",
            sample_rate=16000,
            channels=1,
            duration_s=round(len(segment_16k) / 16000.0, 3),
            metadata={"session_id": sess.session_id, "turn_id": turn_id},
        )
        asr_res = self.asr.transcribe_array(segment_16k, 16000, hotwords=hotwords)
        self.storage.add_turn(
            turn_id=turn_id,
            session_id=sess.session_id,
            role="user",
            raw_text=asr_res.text,
            normalized_text=asr_res.text,
            audio_uri=art["uri"],
            asr_model=asr_res.model_id,
            metrics={"latency_ms": asr_res.latency_ms, "duration_s": asr_res.duration_s},
        )
        with sess.lock:
            sess.history.append({"role": "user", "content": asr_res.text})

        return {
            "session_id": sess.session_id,
            "turn_id": turn_id,
            "input_mode": sess.mode,
            "language": asr_res.language,
            "transcript": asr_res.text,
            "transcript_status": "final",
            "asr_model": asr_res.model_id,
            "asr_latency_ms": asr_res.latency_ms,
            "audio_artifact_uri": art["uri"],
            "uncertain_spans": [],
            "detected_entities": [],
        }

    def speak_in_session(
        self,
        sess: LiveSession,
        text: str,
        *,
        emit_audio_chunk: Callable[[bytes, int, str], None] | None = None,
        speed: float = 1.0,
        emotion: str = "auto",
        intensity: float = 0.35,
    ) -> dict[str, Any]:
        turn_id = f"turn_{uuid.uuid4().hex[:10]}"
        with sess.lock:
            sess.active_assistant_turn_id = turn_id
            sess.active_assistant_full_text = text
            sess.history.append({"role": "assistant", "content": text})

        total_dur = 0.0
        first_chunk_ms = None
        t_start = time.perf_counter()
        playback_id = f"play_{uuid.uuid4().hex[:10]}"
        clauses_spoken = 0
        was_interrupted = False

        for clause, tts_audio in self.tts.synthesize_stream_clauses(
            text, voice_id=sess.voice_id, speed=speed, emotion=emotion, intensity=intensity
        ):
            if sess.closed:
                was_interrupted = True
                break
            with sess.lock:
                if sess.active_assistant_turn_id != turn_id:
                    was_interrupted = True
                    break
            if first_chunk_ms is None:
                first_chunk_ms = round((time.perf_counter() - t_start) * 1000, 1)
            sess.playback.enqueue(tts_audio.samples, tts_audio.sample_rate, text=clause, playback_id=playback_id)
            total_dur += tts_audio.duration_s
            clauses_spoken += 1
            if emit_audio_chunk is not None:
                pcm16 = (np.clip(tts_audio.samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                emit_audio_chunk(pcm16, tts_audio.sample_rate, clause)

        self.storage.add_turn(
            turn_id=turn_id,
            session_id=sess.session_id,
            role="assistant",
            raw_text=text,
            normalized_text=text,
            heard_text="" if was_interrupted else text,
            interrupted=was_interrupted,
            tts_model=self.tts.default_model_id(),
            metrics={"ttfa_ms": first_chunk_ms, "duration_s": round(total_dur, 3), "clauses": clauses_spoken},
        )
        return {
            "turn_id": turn_id,
            "playback_id": playback_id,
            "ttfa_ms": first_chunk_ms,
            "duration_s": round(total_dur, 3),
            "clauses": clauses_spoken,
            "interrupted": was_interrupted,
        }

    def query_local_master(self, sess: LiveSession, user_text: str) -> str:
        """Call local Ollama Master LLM via Jarvis Core when master_mode == 'ollama'."""
        lease = self.core.acquire(
            module="audio-master-chat",
            engine="ollama",
            model=sess.master_model,
            domain="agentic-coding",
            num_ctx=8192,
            priority=85,
            ttl_sec=600,
        )
        ep = lease["endpoint_url"]
        with sess.lock:
            msgs = [{"role": "system", "content": "You are Jarvis. Answer concisely and naturally for spoken audio output."}] + list(sess.history[-10:])
        try:
            with httpx.Client(trust_env=False, timeout=90.0) as c:
                r = c.post(
                    f"{ep}/api/chat",
                    json={"model": sess.master_model, "messages": msgs, "think": False, "stream": False},
                )
                r.raise_for_status()
                data = r.json()
            return ((data.get("message") or {}).get("content") or "").strip()
        finally:
            self.core.release(lease_id=lease["lease_id"], unload=False)

    def process_audio_chunk(
        self,
        session_id: str,
        pcm_bytes: bytes,
        *,
        sample_rate: int = 16000,
        hotwords: str = "",
    ) -> dict[str, Any]:
        sess = self.get_session(session_id)
        if not sess:
            raise KeyError(f"Unknown active session: {session_id}")

        samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        pcm_16k = resample_to_16k(samples, sample_rate)
        events = sess.vad.feed(pcm_16k)

        interrupt_info = None
        transcript_events: list[dict[str, Any]] = []

        for ev in events:
            if ev.speech_started and sess.playback.is_playing():
                interrupt_info = self.interrupt_session_playback(session_id)
            if ev.segment_audio is not None and len(ev.segment_audio) > 0:
                turn_evt = self._finalize_user_segment(sess, ev.segment_audio, hotwords=hotwords)
                transcript_events.append(turn_evt)

        return {
            "ok": True,
            "barge_in": interrupt_info,
            "final_turns": transcript_events,
        }

    def flush_audio_end(self, session_id: str, *, hotwords: str = "") -> dict[str, Any]:
        sess = self.get_session(session_id)
        if not sess:
            raise KeyError(f"Unknown active session: {session_id}")
        rem = sess.vad.flush()
        final_turns = []
        if rem is not None and len(rem) >= 1600:
            final_turns.append(self._finalize_user_segment(sess, rem, hotwords=hotwords))
        return {"ok": True, "final_turns": final_turns}
