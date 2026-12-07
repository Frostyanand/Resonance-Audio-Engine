from __future__ import annotations

import base64
import json
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .asr import AsrManager
from .call_agent import BoundedCallDialogueAgent
from .call_contract import CallBrief, CallState, TERMINAL_CALL_STATES, assert_valid_transition, validate_call_brief
from .config import EnginePaths, get_audio_server_port, load_active_profile
from .core_client import CoreClientError, JarvisCoreClient
from .exotel_adapter import ExotelTelephonyAdapter
from .storage import AudioStorage, utc_now
from .telephony_codec import decode_telephony_frame, encode_telephony_frame
from .tts import TtsManager
from .vad import SileroVadEndpoint


@dataclass
class LiveCallSession:
    call_id: str
    provider: str
    provider_call_sid: str
    brief: CallBrief
    state: CallState
    approval_token: str
    media_token: str
    lease_id: str
    vad: SileroVadEndpoint
    encoding: str = "mulaw"
    sample_rate: int = 8000
    use_llm: bool = False
    llm_model: str = "qwen3.5:9b"
    disclosure_delivered: bool = False
    recording_permitted: bool = False
    recipient_opted_out: bool = False
    escalation_reason: str = ""
    goals_idx: int = 0
    agent_speaking: bool = False
    should_close_after_reply: bool = False
    pending_terminal_state: CallState = CallState.COMPLETED
    transcript: list[dict[str, Any]] = field(default_factory=list)
    notes: list[dict[str, Any]] = field(default_factory=list)
    recorded_chunks_16k: list[np.ndarray] = field(default_factory=list)
    created_utc: str = ""
    lock: threading.Lock = field(default_factory=threading.Lock)


class CallSessionManager:
    """Manages outbound call contracts, strict FSM lifecycle, P0 locks, media streams, and final reports."""

    def __init__(
        self,
        paths: EnginePaths,
        storage: AudioStorage,
        core: JarvisCoreClient,
        asr: AsrManager,
        tts: TtsManager,
        adapter: ExotelTelephonyAdapter | None = None,
    ) -> None:
        self.paths = paths
        self.storage = storage
        self.core = core
        self.asr = asr
        self.tts = tts
        self.adapter = adapter or ExotelTelephonyAdapter()
        self.agent = BoundedCallDialogueAgent(core=core)
        self._lock = threading.Lock()
        self._calls: dict[str, LiveCallSession] = {}
        self.calls_dir = self.paths.workspace_root / "calls"
        self.calls_dir.mkdir(parents=True, exist_ok=True)

    def _persist(self, call: LiveCallSession, *, result: dict[str, Any] | None = None, recording_uri: str = "", error: str = "") -> dict[str, Any]:
        return self.storage.upsert_call_record(
            {
                "call_id": call.call_id,
                "provider": call.provider,
                "provider_call_sid": call.provider_call_sid,
                "state": call.state.value,
                "recipient_phone": call.brief.recipient.phone_e164,
                "recipient_name": call.brief.recipient.display_name,
                "voice_id": call.brief.voice_id,
                "recording_policy": call.brief.recording_policy,
                "recording_permitted": call.recording_permitted,
                "disclosure_delivered": call.disclosure_delivered,
                "recipient_opted_out": call.recipient_opted_out,
                "escalation_reason": call.escalation_reason,
                "approval_token": call.approval_token,
                "media_token": call.media_token,
                "lease_id": call.lease_id,
                "brief": call.brief.to_dict(),
                "transcript": call.transcript,
                "notes": call.notes,
                "result": result,
                "recording_uri": recording_uri,
                "error": error,
                "created_utc": call.created_utc,
            }
        )

    def _transition(self, call: LiveCallSession, dst: CallState) -> None:
        assert_valid_transition(call.state, dst)
        call.state = dst

    def prepare_call(
        self,
        raw_brief: dict[str, Any],
        *,
        provider: str = "loopback_sim",
        use_llm: bool = False,
        llm_model: str = "qwen3.5:9b",
    ) -> dict[str, Any]:
        brief = validate_call_brief(raw_brief)

        # Policy gate 1: Enforce phone_call voice restriction (never cloned voices!)
        self.tts.voices.resolve_voice(brief.voice_id, context="phone_call")

        # Policy gate 2: DND / Recipient opt-out check
        opted_out = self.storage.get_opt_out(brief.recipient.phone_e164)
        if opted_out:
            raise PermissionError(
                f"Recipient {brief.recipient.phone_e164} opted out on {opted_out['created_utc']} ({opted_out['reason']}). Dialing prohibited."
            )

        # Policy gate 3: Provider preflight
        pf = self.adapter.preflight(provider)
        if not pf["ok"]:
            raise ValueError(pf["error"])

        cid = brief.call_request_id or f"call_{uuid.uuid4().hex[:12]}"
        brief.call_request_id = cid
        approval_tok = f"appr_{secrets.token_urlsafe(16)}"
        media_tok = secrets.token_urlsafe(24)

        vad_path = self.paths.models_audio_root / "vad" / "silero-vad-v5" / "silero_vad_v5.onnx"
        vad = SileroVadEndpoint(vad_path, min_silence_duration=0.45, min_speech_duration=0.20)

        sess = LiveCallSession(
            call_id=cid,
            provider=(provider or "loopback_sim").strip().lower(),
            provider_call_sid="",
            brief=brief,
            state=CallState.DRAFTED,
            approval_token=approval_tok,
            media_token=media_tok,
            lease_id="",
            vad=vad,
            use_llm=use_llm,
            llm_model=llm_model,
            created_utc=utc_now(),
        )
        self._transition(sess, CallState.AWAITING_APPROVAL)
        with self._lock:
            self._calls[cid] = sess
        self._persist(sess)

        return {
            "ok": True,
            "call_id": cid,
            "state": sess.state.value,
            "provider": sess.provider,
            "caller_id": pf.get("caller_id", ""),
            "recipient_phone": brief.recipient.phone_e164,
            "recipient_name": brief.recipient.display_name,
            "purpose": brief.purpose,
            "voice_id": brief.voice_id,
            "recording_policy": brief.recording_policy,
            "max_duration_seconds": brief.max_duration_seconds,
            "approval_required": True,
            "approval_token": approval_tok,
        }

    def start_call(self, call_id: str, *, approved: bool, approval_token: str = "", warm_models: bool = True) -> dict[str, Any]:
        sess = self.get_live_call(call_id)
        if not sess:
            raise KeyError(f"Unknown call: {call_id}")

        with sess.lock:
            if sess.state != CallState.AWAITING_APPROVAL:
                raise ValueError(f"Call {call_id} is in state {sess.state.value}, expected AWAITING_APPROVAL")
            if not approved or approval_token != sess.approval_token:
                raise PermissionError("Explicit user approval and valid approval_token are required before dialing")

            self._transition(sess, CallState.PREFLIGHT)

            # Re-verify opt-out right before dial
            if self.storage.get_opt_out(sess.brief.recipient.phone_e164):
                self._transition(sess, CallState.CANCELLED)
                self._persist(sess, error="recipient_opted_out")
                raise PermissionError("Recipient opted out before dialing")

            # Acquire P0 protected lease so heavy jobs cannot evict an active call
            lease_id = ""
            if self.core.health() or sess.provider == "exotel":
                try:
                    prof = load_active_profile(self.paths)
                    lv = prof.get("live_voice") or {}
                    lease = self.core.acquire(
                        module="audio-phone-call-p0",
                        engine="gpu-slot",
                        model=lv.get("asr_model", "qwen3-asr-0.6b-int8"),
                        domain="audio",
                        vram_est_mb=int(lv.get("vram_est_mb", 0)),
                        ram_est_mb=1800,
                        priority=98,
                        protected_p0=True,
                        exclusive=False,
                        ttl_sec=max(300, sess.brief.max_duration_seconds + 120),
                    )
                    lease_id = lease.get("lease_id", "")
                except CoreClientError:
                    self._transition(sess, CallState.FAILED)
                    self._persist(sess, error="core_p0_lease_failed")
                    raise
            sess.lease_id = lease_id

            if warm_models:
                self.asr.warmup()
                self.tts.warmup()

            self._transition(sess, CallState.DIALING)
            port = get_audio_server_port()
            media_path = f"/ws/calls/{call_id}/media?token={sess.media_token}"
            dial_res = self.adapter.initiate_outbound_call(
                provider_mode=sess.provider,
                call_id=call_id,
                to_e164=sess.brief.recipient.phone_e164,
                media_ws_path=media_path,
                max_duration_seconds=sess.brief.max_duration_seconds,
            )
            sess.provider_call_sid = dial_res["provider_call_sid"]
            self._persist(sess)

            return {
                "ok": True,
                "call_id": call_id,
                "state": sess.state.value,
                "provider": sess.provider,
                "provider_call_sid": sess.provider_call_sid,
                "lease_id": lease_id,
                "media_ws_url": f"ws://127.0.0.1:{port}{media_path}",
                "media_ws_path": media_path,
                "media_token": sess.media_token,
            }

    def get_live_call(self, call_id: str) -> LiveCallSession | None:
        with self._lock:
            return self._calls.get(call_id)

    def get_status(self, call_id: str) -> dict[str, Any]:
        sess = self.get_live_call(call_id)
        if sess:
            with sess.lock:
                return {
                    "ok": True,
                    "call_id": sess.call_id,
                    "state": sess.state.value,
                    "provider": sess.provider,
                    "provider_call_sid": sess.provider_call_sid,
                    "recipient_phone": sess.brief.recipient.phone_e164,
                    "disclosure_delivered": sess.disclosure_delivered,
                    "recording_permitted": sess.recording_permitted,
                    "recipient_opted_out": sess.recipient_opted_out,
                    "escalation_reason": sess.escalation_reason,
                    "turns_count": len(sess.transcript),
                    "notes_count": len(sess.notes),
                }
        db = self.storage.get_call_record(call_id)
        if not db:
            raise KeyError(f"Unknown call: {call_id}")
        return {
            "ok": True,
            "call_id": db["call_id"],
            "state": db["state"],
            "provider": db["provider"],
            "provider_call_sid": db["provider_call_sid"],
            "recipient_phone": db["recipient_phone"],
            "disclosure_delivered": db["disclosure_delivered"],
            "recording_permitted": db["recording_permitted"],
            "recipient_opted_out": db["recipient_opted_out"],
            "escalation_reason": db["escalation_reason"],
            "turns_count": len(db["transcript"]),
            "notes_count": len(db["notes"]),
        }

    def _synthesize_telephony_chunks(self, sess: LiveCallSession, text: str) -> list[str]:
        """Synthesize agent utterance cleanly in phone_call context and encode as base64 telephony frames."""
        tts_out = self.tts.synthesize_array(
            text,
            voice_id=sess.brief.voice_id,
            context="phone_call",
            lang=sess.brief.locale,
        )
        raw_bytes = encode_telephony_frame(
            tts_out.samples,
            tts_out.sample_rate,
            encoding=sess.encoding,
            dst_sr=sess.sample_rate,
        )
        # Split into 20ms Exotel-friendly frames (160 bytes mulaw or 320 bytes pcm16 at 8 kHz)
        step = 160 if sess.encoding in {"mulaw", "ulaw", "pcmu"} else 320
        frames_b64: list[str] = []
        for i in range(0, len(raw_bytes), step):
            frames_b64.append(base64.b64encode(raw_bytes[i : i + step]).decode("ascii"))
        return frames_b64

    def on_media_start(self, call_id: str, *, encoding: str = "mulaw", sample_rate: int = 8000) -> dict[str, Any]:
        sess = self.get_live_call(call_id)
        if not sess:
            raise KeyError(f"Unknown call: {call_id}")

        with sess.lock:
            sess.encoding = (encoding or "mulaw").strip().lower()
            sess.sample_rate = int(sample_rate or 8000)
            if sess.state == CallState.DIALING:
                self._transition(sess, CallState.ANSWERED)
            if sess.state == CallState.ANSWERED:
                self._transition(sess, CallState.DISCLOSURE)

            # Build mandatory opening AI + recording disclosure turn
            disc_text = sess.brief.opening_disclosure.strip()
            if sess.brief.recording_policy == "record_only_after_required_disclosure_and_consent":
                disc_text = f"{disc_text} This call may be recorded for notes — is that alright with you?"
            elif sess.brief.recording_policy == "record_after_disclosure_notice":
                disc_text = f"{disc_text} Please note this call is being recorded."
                sess.recording_permitted = True

            sess.disclosure_delivered = True
            sess.agent_speaking = True
            sess.transcript.append(
                {
                    "turn": len(sess.transcript) + 1,
                    "speaker": "agent",
                    "stage": "DISCLOSURE",
                    "text": disc_text,
                    "timestamp_utc": utc_now(),
                }
            )
            media_frames = self._synthesize_telephony_chunks(sess, disc_text)
            self._persist(sess)
            return {
                "state": sess.state.value,
                "utterance": disc_text,
                "media_frames_b64": media_frames,
            }

    def _process_recipient_segment(self, sess: LiveCallSession, seg_16k: np.ndarray) -> dict[str, Any]:
        asr_res = self.asr.transcribe_array(seg_16k, 16000)
        caller_text = asr_res.text.strip()
        in_disc = sess.state == CallState.DISCLOSURE

        sess.transcript.append(
            {
                "turn": len(sess.transcript) + 1,
                "speaker": "recipient",
                "stage": sess.state.value,
                "text": caller_text,
                "timestamp_utc": utc_now(),
            }
        )

        hist = [{"role": "recipient" if t["speaker"] == "recipient" else "agent", "content": t["text"]} for t in sess.transcript]
        decision = self.agent.decide_next_turn(
            sess.brief,
            caller_text,
            in_disclosure=in_disc,
            goals_idx=sess.goals_idx,
            history=hist,
            use_llm=sess.use_llm,
            llm_model=sess.llm_model,
        )

        if in_disc and sess.brief.recording_policy == "record_only_after_required_disclosure_and_consent":
            if decision.recording_consent_granted is True:
                sess.recording_permitted = True
            elif decision.recording_consent_granted is False:
                sess.recording_permitted = False
                sess.recorded_chunks_16k.clear()

        if decision.note:
            sess.notes.append({"stage": sess.state.value, "note": decision.note, "timestamp_utc": utc_now()})

        if decision.recipient_opted_out:
            sess.recipient_opted_out = True
            self.storage.add_opt_out(
                sess.brief.recipient.phone_e164,
                reason="recipient_opted_out_on_call",
                source_call_id=sess.call_id,
            )

        if decision.action == "escalate":
            sess.escalation_reason = decision.escalation_reason or "out_of_brief_scope"
            self._transition(sess, CallState.ESCALATION)
            sess.should_close_after_reply = True
            sess.pending_terminal_state = CallState.NEEDS_HUMAN_REVIEW
        elif decision.action == "end_call":
            if sess.state == CallState.DISCLOSURE:
                # Never enter ACTIVE without finishing disclosure path cleanly -> CLOSING
                self._transition(sess, CallState.CLOSING)
            else:
                self._transition(sess, CallState.CLOSING)
            sess.should_close_after_reply = True
            sess.pending_terminal_state = CallState.COMPLETED
        else:
            if sess.state == CallState.DISCLOSURE and not decision.ai_identity_confirmed:
                self._transition(sess, CallState.ACTIVE)
            elif sess.state == CallState.ACTIVE and decision.bounded_tool_calls:
                sess.goals_idx = min(sess.goals_idx + 1, len(sess.brief.goal))

        sess.agent_speaking = True
        sess.transcript.append(
            {
                "turn": len(sess.transcript) + 1,
                "speaker": "agent",
                "stage": sess.state.value,
                "text": decision.utterance,
                "timestamp_utc": utc_now(),
            }
        )
        media_frames = self._synthesize_telephony_chunks(sess, decision.utterance)
        self._persist(sess)

        return {
            "caller_text": caller_text,
            "action": decision.action,
            "state": sess.state.value,
            "utterance": decision.utterance,
            "media_frames_b64": media_frames,
            "should_close": sess.should_close_after_reply,
            "injection_detected": decision.injection_detected,
            "recipient_opted_out": decision.recipient_opted_out,
        }

    def on_media_chunk(self, call_id: str, payload_bytes: bytes) -> dict[str, Any]:
        sess = self.get_live_call(call_id)
        if not sess:
            raise KeyError(f"Unknown call: {call_id}")
        with sess.lock:
            pcm_16k = decode_telephony_frame(payload_bytes, encoding=sess.encoding, sample_rate=sess.sample_rate)
            if sess.recording_permitted and sess.disclosure_delivered and len(pcm_16k) > 0:
                sess.recorded_chunks_16k.append(pcm_16k.copy())

            events = sess.vad.feed(pcm_16k)
            barge_in = False
            turns_out: list[dict[str, Any]] = []
            for ev in events:
                if ev.speech_started and sess.agent_speaking:
                    sess.agent_speaking = False
                    barge_in = True
                if ev.segment_audio is not None and len(ev.segment_audio) >= 1600:
                    turns_out.append(self._process_recipient_segment(sess, ev.segment_audio))
            return {"barge_in": barge_in, "turns": turns_out}

    def on_media_end_turn(self, call_id: str) -> dict[str, Any]:
        sess = self.get_live_call(call_id)
        if not sess:
            raise KeyError(f"Unknown call: {call_id}")
        with sess.lock:
            rem = sess.vad.flush()
            turns_out: list[dict[str, Any]] = []
            if rem is not None and len(rem) >= 1600:
                turns_out.append(self._process_recipient_segment(sess, rem))
            return {"turns": turns_out}

    def hangup_and_finalise(self, call_id: str, *, terminal_state: CallState | None = None) -> dict[str, Any]:
        sess = self.get_live_call(call_id)
        if not sess:
            db = self.storage.get_call_record(call_id)
            if not db:
                raise KeyError(f"Unknown call: {call_id}")
            return db.get("result") or {"ok": True, "call_id": call_id, "state": db["state"]}

        with sess.lock:
            if sess.state not in TERMINAL_CALL_STATES:
                if sess.state != CallState.FINALISING:
                    if sess.state in {CallState.DRAFTED, CallState.AWAITING_APPROVAL, CallState.PREFLIGHT}:
                        self._transition(sess, CallState.CANCELLED)
                    elif sess.state == CallState.DIALING:
                        self._transition(sess, terminal_state or CallState.CANCELLED)
                    else:
                        if sess.state in {CallState.ANSWERED, CallState.DISCLOSURE, CallState.ACTIVE, CallState.ESCALATION}:
                            self._transition(sess, CallState.CLOSING)
                        self._transition(sess, CallState.FINALISING)

                self.adapter.hangup_remote_call(provider_mode=sess.provider, provider_call_sid=sess.provider_call_sid)

                if sess.state == CallState.FINALISING:
                    target = terminal_state or sess.pending_terminal_state or CallState.COMPLETED
                    self._transition(sess, target)

            recording_uri = ""
            if sess.recording_permitted and sess.recorded_chunks_16k:
                cdir = self.calls_dir / sess.call_id
                cdir.mkdir(parents=True, exist_ok=True)
                rec_wav = cdir / "call_recording.wav"
                all_rec = np.concatenate(sess.recorded_chunks_16k)
                sf.write(str(rec_wav), all_rec, 16000)
                rec_art = self.storage.register_artifact(
                    rec_wav,
                    kind="call_recording",
                    sample_rate=16000,
                    channels=1,
                    duration_s=round(len(all_rec) / 16000.0, 3),
                    metadata={"call_id": sess.call_id, "disclosure_delivered": sess.disclosure_delivered},
                )
                recording_uri = rec_art["uri"]

            cdir = self.calls_dir / sess.call_id
            cdir.mkdir(parents=True, exist_ok=True)
            tr_file = cdir / "transcript.json"
            tr_payload = {
                "call_id": sess.call_id,
                "provider": sess.provider,
                "provider_call_sid": sess.provider_call_sid,
                "state": sess.state.value,
                "purpose": sess.brief.purpose,
                "disclosure_delivered": sess.disclosure_delivered,
                "recording_policy": sess.brief.recording_policy,
                "recording_permitted": sess.recording_permitted,
                "recipient_opted_out": sess.recipient_opted_out,
                "escalation_reason": sess.escalation_reason,
                "notes": sess.notes,
                "transcript": sess.transcript,
            }
            tr_file.write_text(json.dumps(tr_payload, indent=2), encoding="utf-8")
            tr_art = self.storage.register_artifact(
                tr_file,
                kind="call_transcript_json",
                metadata={"call_id": sess.call_id, "state": sess.state.value},
            )

            if sess.lease_id:
                self.core.release(lease_id=sess.lease_id, unload=False)
                sess.lease_id = ""

            result_pkg = {
                "ok": True,
                "call_id": sess.call_id,
                "outcome": sess.state.value,
                "provider": sess.provider,
                "provider_call_sid": sess.provider_call_sid,
                "disclosure_delivered": sess.disclosure_delivered,
                "recording_permitted": sess.recording_permitted,
                "recipient_opted_out": sess.recipient_opted_out,
                "escalation_reason": sess.escalation_reason,
                "notes": sess.notes,
                "transcript_uri": tr_art["uri"],
                "recording_uri": recording_uri,
                "transcript": sess.transcript,
            }
            self._persist(sess, result=result_pkg, recording_uri=recording_uri)
            return result_pkg
