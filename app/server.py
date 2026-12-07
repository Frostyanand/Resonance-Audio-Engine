from __future__ import annotations

import base64
import json
import os
import threading
import time
from typing import Any

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from .asr import AsrManager
from .call_manager import CallSessionManager
from .config import EnginePaths, get_audio_server_port, get_paths, load_active_profile
from .core_client import CoreClientError, JarvisCoreClient
from .jobs import JobManager
from .meetings import MeetingTranscriber
from .music import MusicGenerator
from .playback import AudioPlaybackQueue
from .prosody import parse_delivery_plan
from .session import SessionManager
from .storage import AudioStorage
from .tts import TtsManager
from .voices import VoiceRegistry


class SessionStartReq(BaseModel):
    mode: str = "voice_command"
    voice_id: str = ""
    master_mode: str = "external"
    master_model: str = "qwen3.5:9b"
    dry_run_audio: bool = False
    min_silence_duration: float = 0.45
    warm_models: bool = True


class TranscribeReq(BaseModel):
    audio_uri: str = ""
    file_path: str = ""
    model: str | None = None
    hotwords: str = ""
    language: str = "en"
    async_job: bool = False


class SpeakReq(BaseModel):
    text: str = ""
    model: str | None = None
    voice_id: str = ""
    speed: float = 1.0
    lang: str = "en-us"
    emotion: str = "auto"
    intensity: float = 0.35
    pause_ms: int | None = None
    delivery_plan: dict[str, Any] | None = None
    context: str = "conversation"
    allow_fallback: bool = True
    play_now: bool = False
    session_id: str = ""
    dry_run_audio: bool = False


class VoiceProfileRegisterReq(BaseModel):
    display_name: str
    owner: str
    permission_source: str
    consent_scope: str = "personal_output"
    explicit_consent: bool = False
    reference_audio: str
    reference_transcript: str = ""
    language: str = "en-US"
    backend_model: str = ""
    retention_policy: str = "user_managed"
    voice_id: str = ""
    fallback_voice_id: str = "jarvis_warm_en"


class CallPrepareReq(BaseModel):
    brief: dict[str, Any]
    provider: str = "loopback_sim"
    use_llm: bool = False
    llm_model: str = "qwen3.5:9b"


class CallStartReq(BaseModel):
    approved: bool = False
    approval_token: str = ""
    warm_models: bool = True


class MeetingTranscribeReq(BaseModel):
    audio_uri: str = ""
    file_path: str = ""
    language: str = "en"
    channel_mode: str = "auto"
    asr_model: str | None = None
    exclusive_gpu: bool | None = None


class MeetingSpeakerMapReq(BaseModel):
    speaker_map: dict[str, str]
    note: str = ""


class MusicGenerateReq(BaseModel):
    brief: dict[str, Any]
    allow_fallback: bool = True
    require_core_lease: bool | None = None


class PlayReq(BaseModel):
    audio_uri: str
    dry_run_audio: bool = False


class StopPlaybackReq(BaseModel):
    session_id: str = ""


class AudioRuntimeContainer:
    def __init__(self, paths: EnginePaths | None = None) -> None:
        self.paths = paths or get_paths()
        self.storage = AudioStorage(self.paths)
        self.core = JarvisCoreClient(self.paths)
        self.voices = VoiceRegistry(self.paths, self.storage)
        self.asr = AsrManager(self.paths, self.storage)
        self.tts = TtsManager(self.paths, self.storage, voices=self.voices, core=self.core)
        self.sessions = SessionManager(self.paths, self.storage, self.core, self.asr, self.tts)
        self.calls = CallSessionManager(self.paths, self.storage, self.core, self.asr, self.tts)
        self.jobs = JobManager(self.storage)
        self.meetings = MeetingTranscriber(self.paths, self.storage, self.core, self.asr, self.jobs)
        self.music = MusicGenerator(self.paths, self.storage, self.core, self.jobs)
        self.standalone_playback = AudioPlaybackQueue(dry_run=False)
        self.started_at = time.time()


def create_app(container: AudioRuntimeContainer | None = None) -> FastAPI:
    rt = container or AudioRuntimeContainer()
    app = FastAPI(title="Jarvis Audio Intelligence Engine", version="0.1.0")
    app.state.rt = rt

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "uptime_sec": round(time.time() - rt.started_at, 1),
            "core_online": bool(rt.core.health()),
            "profile": load_active_profile(rt.paths).get("selected_profile"),
        }

    @app.get("/v1/capabilities")
    def capabilities() -> dict[str, Any]:
        prof = load_active_profile(rt.paths)
        hw = rt.core.hardware() if rt.core.health() else prof.get("host_hardware_snapshot", {})
        return {
            "ok": True,
            "selected_profile": prof.get("selected_profile"),
            "profile_label": prof.get("profile_label"),
            "live_voice": prof.get("live_voice"),
            "models": prof.get("models"),
            "voices": rt.tts.list_voices(),
            "core_online": bool(rt.core.health()),
            "hardware": hw,
            "media_ws_port": get_audio_server_port(),
        }

    @app.post("/v1/sessions/start")
    def session_start(req: SessionStartReq) -> dict[str, Any]:
        try:
            sess = rt.sessions.start_session(
                mode=req.mode,
                voice_id=req.voice_id,
                master_mode=req.master_mode,
                master_model=req.master_model,
                dry_run_audio=req.dry_run_audio,
                min_silence_duration=req.min_silence_duration,
                warm_models=req.warm_models,
            )
            port = get_audio_server_port()
            return {
                "ok": True,
                "session_id": sess.session_id,
                "profile": sess.profile_name,
                "voice_id": sess.voice_id,
                "lease_id": sess.lease_id,
                "ws_url": f"ws://127.0.0.1:{port}/ws/sessions/{sess.session_id}?token={sess.token}",
                "token": sess.token,
            }
        except CoreClientError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "error": str(exc)})

    @app.post("/v1/sessions/{session_id}/stop")
    def session_stop(session_id: str) -> dict[str, Any]:
        return rt.sessions.stop_session(session_id)

    @app.get("/v1/sessions/{session_id}")
    def session_info(session_id: str) -> dict[str, Any]:
        db_sess = rt.storage.get_session(session_id)
        if not db_sess:
            raise HTTPException(status_code=404, detail="Session not found")
        turns = rt.storage.get_session_turns(session_id)
        return {"ok": True, "session": db_sess, "turns": turns}

    @app.post("/v1/transcribe")
    def transcribe(req: TranscribeReq) -> dict[str, Any]:
        target = (req.audio_uri or req.file_path or "").strip()
        if not target:
            raise HTTPException(status_code=400, detail="Either audio_uri or file_path must be provided")
        try:
            wav_path = rt.storage.resolve_uri_to_path(target)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

        if req.async_job:
            prof = load_active_profile(rt.paths)

            def _job(job_id: str, cancel_ev: threading.Event) -> dict[str, Any]:
                res = rt.asr.transcribe_file(wav_path, model_id=req.model, hotwords=req.hotwords, language=req.language)
                return {
                    "text": res.text,
                    "language": res.language,
                    "model_id": res.model_id,
                    "latency_ms": res.latency_ms,
                    "duration_s": res.duration_s,
                    "cache_hit": res.cache_hit,
                }

            job = rt.jobs.submit(
                task_type="transcribe",
                resource_profile=prof.get("selected_profile", "laptop_6gb"),
                input_data={"audio_uri": req.audio_uri, "model": req.model},
                fn=_job,
            )
            return {"ok": True, "async": True, "job": job}

        res = rt.asr.transcribe_file(wav_path, model_id=req.model, hotwords=req.hotwords, language=req.language)
        return {
            "ok": True,
            "text": res.text,
            "language": res.language,
            "model_id": res.model_id,
            "latency_ms": res.latency_ms,
            "duration_s": res.duration_s,
            "cache_hit": res.cache_hit,
        }

    @app.get("/v1/voices")
    def list_voices(include_deleted: bool = False) -> dict[str, Any]:
        return {
            "ok": True,
            "profiles": rt.voices.list_profiles(include_deleted=include_deleted),
            "speakers": rt.tts.list_voices(),
        }

    @app.post("/v1/voices/register")
    def register_voice(req: VoiceProfileRegisterReq) -> dict[str, Any]:
        try:
            profile = rt.voices.register_cloned_profile(
                display_name=req.display_name,
                owner=req.owner,
                permission_source=req.permission_source,
                consent_scope=req.consent_scope,
                explicit_consent=req.explicit_consent,
                reference_audio=req.reference_audio,
                reference_transcript=req.reference_transcript,
                language=req.language,
                backend_model=req.backend_model,
                retention_policy=req.retention_policy,
                voice_id=req.voice_id,
                fallback_voice_id=req.fallback_voice_id,
            )
            return {"ok": True, "profile": profile}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except (FileNotFoundError, KeyError) as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/v1/voices/{voice_id}")
    def delete_voice(voice_id: str, purge_files: bool = True) -> dict[str, Any]:
        try:
            return rt.voices.delete_voice_profile(voice_id, purge_files=purge_files)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/v1/speak")
    def speak(req: SpeakReq) -> dict[str, Any]:
        if req.session_id:
            sess = rt.sessions.get_session(req.session_id)
            if not sess:
                raise HTTPException(status_code=404, detail="Session not found")
            if req.play_now:
                play_res = rt.sessions.speak_in_session(
                    sess, req.text, speed=req.speed, emotion=req.emotion, intensity=req.intensity
                )
                return {"ok": True, "mode": "session_stream", **play_res}

        try:
            if req.delivery_plan is not None:
                plan = parse_delivery_plan(req.delivery_plan, default_voice_id=req.voice_id)
                tts_audio = rt.tts.synthesize_delivery_plan(
                    plan,
                    model_id=req.model,
                    context=req.context,
                    allow_fallback=req.allow_fallback,
                )
                spoken_text = plan.full_text()
            else:
                if not (req.text or "").strip():
                    raise ValueError("Either text or delivery_plan must be provided")
                tts_audio = rt.tts.synthesize_to_artifact(
                    req.text,
                    model_id=req.model,
                    voice_id=req.voice_id,
                    speed=req.speed,
                    lang=req.lang,
                    emotion=req.emotion,
                    intensity=req.intensity,
                    pause_after_ms=req.pause_ms,
                    context=req.context,
                    allow_fallback=req.allow_fallback,
                )
                spoken_text = req.text
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

        playback_id = ""
        if req.play_now:
            q = AudioPlaybackQueue(dry_run=req.dry_run_audio) if req.dry_run_audio else rt.standalone_playback
            playback_id = q.enqueue(tts_audio.samples, tts_audio.sample_rate, text=spoken_text)
            if req.dry_run_audio:
                q.wait_until_done(timeout_sec=10.0)
        return {
            "ok": True,
            "artifact_uri": tts_audio.artifact_uri,
            "model_id": tts_audio.model_id,
            "adapter_used": tts_audio.adapter_used or tts_audio.model_id,
            "fallback_reason": tts_audio.fallback_reason,
            "voice_id": tts_audio.voice_id,
            "duration_s": tts_audio.duration_s,
            "sample_rate": tts_audio.sample_rate,
            "latency_ms": tts_audio.latency_ms,
            "cache_hit": tts_audio.cache_hit,
            "playback_id": playback_id,
            "delivery_report": tts_audio.delivery_report,
        }

    @app.post("/v1/play")
    def play_audio(req: PlayReq) -> dict[str, Any]:
        try:
            fpath = rt.storage.resolve_uri_to_path(req.audio_uri)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        samples, sr = sf.read(str(fpath), dtype="float32")
        if samples.ndim > 1:
            samples = np.mean(samples, axis=1)
        q = AudioPlaybackQueue(dry_run=req.dry_run_audio) if req.dry_run_audio else rt.standalone_playback
        pid = q.enqueue(samples, sr, text="")
        if req.dry_run_audio:
            q.wait_until_done(timeout_sec=10.0)
        return {"ok": True, "playback_id": pid, "audio_uri": req.audio_uri, "duration_s": round(len(samples) / float(sr), 3)}

    @app.post("/v1/playback/stop")
    def stop_playback(req: StopPlaybackReq) -> dict[str, Any]:
        if req.session_id:
            try:
                return rt.sessions.interrupt_session_playback(req.session_id)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc))
        summary = rt.standalone_playback.interrupt()
        return {
            "ok": True,
            "playback_id": summary.interrupted_playback_id,
            "flushed_segments": summary.flushed_segments,
            "stop_latency_ms": summary.stop_latency_ms,
        }

    @app.get("/v1/jobs/{job_id}")
    def job_status(job_id: str) -> dict[str, Any]:
        job = rt.jobs.status(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"ok": True, "job": job}

    @app.post("/v1/jobs/{job_id}/cancel")
    def job_cancel(job_id: str) -> dict[str, Any]:
        return {"ok": True, "job": rt.jobs.cancel(job_id)}

    @app.post("/v1/meetings/transcribe")
    def meeting_transcribe(req: MeetingTranscribeReq) -> dict[str, Any]:
        target = (req.audio_uri or req.file_path or "").strip()
        if not target:
            raise HTTPException(status_code=400, detail="Either audio_uri or file_path must be provided")
        try:
            job = rt.meetings.submit_meeting_job(
                audio_uri_or_path=target,
                language=req.language,
                channel_mode=req.channel_mode,
                asr_model=req.asr_model,
                exclusive_gpu=req.exclusive_gpu,
            )
            return {"ok": True, "job": job}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/v1/meetings/{job_id}/transcript")
    def meeting_transcript(job_id: str) -> dict[str, Any]:
        try:
            return {"ok": True, "transcript": rt.meetings.get_transcript(job_id)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/v1/meetings/{job_id}/speakers")
    def meeting_speakers(job_id: str, req: MeetingSpeakerMapReq) -> dict[str, Any]:
        try:
            return {"ok": True, "transcript": rt.meetings.update_speaker_map(job_id, req.speaker_map, note=req.note)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/v1/music/generate")
    def music_generate(req: MusicGenerateReq) -> dict[str, Any]:
        try:
            job = rt.music.submit_music_job(
                req.brief,
                allow_fallback=req.allow_fallback,
                require_core_lease=req.require_core_lease,
            )
            return {"ok": True, "job": job}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.websocket("/ws/sessions/{session_id}")
    async def ws_session(websocket: WebSocket, session_id: str, token: str = "") -> None:
        sess = rt.sessions.get_session(session_id)
        if not sess or not token or token != sess.token:
            await websocket.close(code=4401)
            return

        await websocket.accept()
        await websocket.send_json({"type": "session.ready", "session_id": session_id, "profile": sess.profile_name, "voice_id": sess.voice_id})

        try:
            while True:
                raw_msg = await websocket.receive_text()
                msg = json.loads(raw_msg)
                mtype = msg.get("type", "")

                if mtype == "audio.input.chunk":
                    b64 = msg.get("payload_b64", "")
                    if len(b64) > 512 * 1024:
                        await websocket.send_json({"type": "session.error", "error": "Frame exceeds 512KB limit"})
                        continue
                    pcm = base64.b64decode(b64)
                    sr = int(msg.get("sample_rate", 16000))
                    res = rt.sessions.process_audio_chunk(session_id, pcm, sample_rate=sr, hotwords=msg.get("hotwords", ""))
                    if res["barge_in"]:
                        await websocket.send_json({"type": "playback.stopped", **res["barge_in"]})
                    for turn in res["final_turns"]:
                        await websocket.send_json({"type": "transcript.final", **turn})
                        if sess.master_mode == "ollama" and turn.get("transcript"):
                            reply = rt.sessions.query_local_master(sess, turn["transcript"])
                            await websocket.send_json({"type": "assistant.response.started", "text": reply})
                            chunks_out: list[tuple[bytes, int, str]] = []
                            sp = rt.sessions.speak_in_session(
                                sess,
                                reply,
                                emit_audio_chunk=lambda b, r, cl: chunks_out.append((b, r, cl)),
                            )
                            for b, r, cl in chunks_out:
                                await websocket.send_json(
                                    {
                                        "type": "assistant.audio.chunk",
                                        "sample_rate": r,
                                        "clause": cl,
                                        "payload_b64": base64.b64encode(b).decode("ascii"),
                                    }
                                )
                            await websocket.send_json({"type": "assistant.response.completed", **sp})

                elif mtype == "audio.input.end":
                    res = rt.sessions.flush_audio_end(session_id, hotwords=msg.get("hotwords", ""))
                    for turn in res["final_turns"]:
                        await websocket.send_json({"type": "transcript.final", **turn})
                        if sess.master_mode == "ollama" and turn.get("transcript"):
                            reply = rt.sessions.query_local_master(sess, turn["transcript"])
                            await websocket.send_json({"type": "assistant.response.started", "text": reply})
                            chunks_out = []
                            sp = rt.sessions.speak_in_session(
                                sess,
                                reply,
                                emit_audio_chunk=lambda b, r, cl: chunks_out.append((b, r, cl)),
                            )
                            for b, r, cl in chunks_out:
                                await websocket.send_json(
                                    {
                                        "type": "assistant.audio.chunk",
                                        "sample_rate": r,
                                        "clause": cl,
                                        "payload_b64": base64.b64encode(b).decode("ascii"),
                                    }
                                )
                            await websocket.send_json({"type": "assistant.response.completed", **sp})

                elif mtype == "playback.interrupt":
                    intr = rt.sessions.interrupt_session_playback(session_id)
                    await websocket.send_json({"type": "playback.stopped", **intr})

                elif mtype == "session.close":
                    st = rt.sessions.stop_session(session_id)
                    await websocket.send_json({"type": "session.closed", **st})
                    await websocket.close()
                    break

        except WebSocketDisconnect:
            pass
        except Exception as exc:
            try:
                await websocket.send_json({"type": "session.error", "error": str(exc)})
            except Exception:
                pass

    @app.post("/v1/calls/prepare")
    def call_prepare(req: CallPrepareReq) -> dict[str, Any]:
        try:
            return rt.calls.prepare_call(
                req.brief, provider=req.provider, use_llm=req.use_llm, llm_model=req.llm_model
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/v1/calls/{call_id}/start")
    def call_start(call_id: str, req: CallStartReq) -> dict[str, Any]:
        try:
            return rt.calls.start_call(
                call_id, approved=req.approved, approval_token=req.approval_token, warm_models=req.warm_models
            )
        except CoreClientError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "error": str(exc)})
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/v1/calls/{call_id}")
    def call_status(call_id: str) -> dict[str, Any]:
        try:
            return rt.calls.get_status(call_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/v1/calls/{call_id}/hangup")
    def call_hangup(call_id: str) -> dict[str, Any]:
        try:
            return rt.calls.hangup_and_finalise(call_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/v1/calls/{call_id}/result")
    def call_result(call_id: str) -> dict[str, Any]:
        db = rt.storage.get_call_record(call_id)
        if not db:
            raise HTTPException(status_code=404, detail=f"Unknown call: {call_id}")
        if db.get("result") is not None:
            return db["result"]
        return rt.calls.hangup_and_finalise(call_id)

    @app.websocket("/ws/calls/{call_id}/media")
    async def ws_call_media(websocket: WebSocket, call_id: str, token: str = "") -> None:
        call = rt.calls.get_live_call(call_id)
        if not call or not token or token != call.media_token:
            await websocket.close(code=4401)
            return

        await websocket.accept()
        stream_sid = f"str_{call_id}"

        async def _send_agent_turn(turn_data: dict[str, Any]) -> None:
            for b64 in turn_data.get("media_frames_b64") or []:
                await websocket.send_json({"event": "media", "streamSid": stream_sid, "media": {"payload": b64}})
            await websocket.send_json(
                {
                    "event": "mark",
                    "streamSid": stream_sid,
                    "mark": {"name": f"turn_{turn_data.get('state', 'ACTIVE')}"},
                    "agent_meta": {
                        "state": turn_data.get("state"),
                        "action": turn_data.get("action", "respond"),
                        "utterance": turn_data.get("utterance", ""),
                        "caller_text": turn_data.get("caller_text", ""),
                        "injection_detected": turn_data.get("injection_detected", False),
                        "recipient_opted_out": turn_data.get("recipient_opted_out", False),
                    },
                }
            )

        try:
            while True:
                raw_msg = await websocket.receive_text()
                msg = json.loads(raw_msg)
                ev = (msg.get("event") or msg.get("type") or "").strip().lower()

                if ev == "connected":
                    continue
                elif ev == "start":
                    stream_sid = msg.get("streamSid") or stream_sid
                    fmt = ((msg.get("start") or {}).get("mediaFormat") or {})
                    enc = str(fmt.get("encoding") or "mulaw")
                    sr = int(fmt.get("sampleRate") or 8000)
                    disc = rt.calls.on_media_start(call_id, encoding=enc, sample_rate=sr)
                    await _send_agent_turn(disc)
                elif ev == "media":
                    payload_b64 = ((msg.get("media") or {}).get("payload") or "")
                    if not payload_b64:
                        continue
                    res = rt.calls.on_media_chunk(call_id, base64.b64decode(payload_b64))
                    if res.get("barge_in"):
                        await websocket.send_json({"event": "clear", "streamSid": stream_sid})
                    for t in res.get("turns") or []:
                        await _send_agent_turn(t)
                        if t.get("should_close"):
                            final_res = rt.calls.hangup_and_finalise(call_id)
                            await websocket.send_json({"event": "stop", "streamSid": stream_sid, "result": final_res})
                            await websocket.close()
                            return
                elif ev == "end_turn":
                    res = rt.calls.on_media_end_turn(call_id)
                    for t in res.get("turns") or []:
                        await _send_agent_turn(t)
                        if t.get("should_close"):
                            final_res = rt.calls.hangup_and_finalise(call_id)
                            await websocket.send_json({"event": "stop", "streamSid": stream_sid, "result": final_res})
                            await websocket.close()
                            return
                elif ev == "stop":
                    final_res = rt.calls.hangup_and_finalise(call_id)
                    await websocket.send_json({"event": "call.finalised", "streamSid": stream_sid, "result": final_res})
                    await websocket.close()
                    return
        except WebSocketDisconnect:
            rt.calls.hangup_and_finalise(call_id)
        except Exception as exc:
            try:
                await websocket.send_json({"event": "error", "error": str(exc)})
            except Exception:
                pass
            rt.calls.hangup_and_finalise(call_id)

    return app


def main() -> int:
    port = get_audio_server_port()
    paths = get_paths()
    pid_file = paths.workspace_root / "audio_server.pid"
    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    try:
        uvicorn.run(create_app(AudioRuntimeContainer(paths)), host="127.0.0.1", port=port, log_level="warning")
    finally:
        try:
            pid_file.unlink(missing_ok=True)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
