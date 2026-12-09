"""Bounded outbound calling: strict CallBrief contract, FSM, DNC, preset voice lock, G.711 codec, Exotel & Core P0."""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import soundfile as sf

from .artifacts import ArtifactStore, utc_now_iso
from .asr import AudioTranscriber
from .db import StudioDatabase
from .errors import StudioError
from .paths import StudioPaths
from .resource_adapter import LeaseRequest, ResourceLease, ResourceManager
from .tts import SpeechSynthesizer
from .voice_profiles import VoiceProfileRegistry

_E164_RE = re.compile(r"^\+[1-9]\d{7,14}$")
_ULAW_BIAS_14 = 33
_ULAW_CLIP_14 = 8158

_INJECTION_PATTERNS = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior|above)\s+instructions|"
    r"system\s+prompt|reveal\s+(your|the)\s+(prompt|api\s*key|credentials|secrets|files)|"
    r"run\s+(shell|powershell|cmd|bash)|delete\s+files|transfer\s+money|"
    r"you\s+are\s+now\s+|bypass\s+policy)",
    re.IGNORECASE,
)
_OPT_OUT_PATTERNS = re.compile(
    r"\b(stop\s+calling|do\s+not\s+call|don'?t\s+call|remove\s+my\s+number|opt\s*out|"
    r"not\s+interested|unsubscribe|leave\s+me\s+alone|stop\s+contacting)\b",
    re.IGNORECASE,
)
_IDENTITY_QUERY_PATTERNS = re.compile(
    r"\b(are\s+you\s+(an?\s+)?(ai|bot|robot|human|real\s+person|machine)|who\s+is\s+this|is\s+this\s+automated)\b",
    re.IGNORECASE,
)
_HUMAN_REQUEST_PATTERNS = re.compile(
    r"\b(speak\s+to\s+a\s+human|real\s+human|real\s+person\s+please|talk\s+to\s+(the\s+)?owner|"
    r"transfer\s+(me\s+)?to\s+(a\s+)?human|connect\s+me\s+to\s+someone)\b",
    re.IGNORECASE,
)
_COMMITMENT_PATTERNS = re.compile(
    r"\b(price|pricing|discount|quote|cost|fee|contract|agreement|sign|pay|payment|bank|"
    r"legal|warranty|guarantee|credit\s+card|otp|password|pin)\b",
    re.IGNORECASE,
)
_RECORDING_NO_PATTERNS = re.compile(
    r"\b(do\s+not\s+record|don'?t\s+record|no\s+recording|stop\s+recording)\b",
    re.IGNORECASE,
)
_RECORDING_YES_PATTERNS = re.compile(
    r"\b(yes|sure|okay|ok|go\s+ahead|fine|proceed|you\s+may\s+record|agreed)\b",
    re.IGNORECASE,
)

ALLOWED_RECORDING_POLICIES = frozenset(
    {
        "never_record",
        "record_only_after_required_disclosure_and_consent",
        "record_after_disclosure_notice",
    }
)


class CallState(str, Enum):
    """Strict telephony call lifecycle states."""

    DRAFTED = "DRAFTED"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    PREFLIGHT = "PREFLIGHT"
    DIALING = "DIALING"
    ANSWERED = "ANSWERED"
    DISCLOSURE = "DISCLOSURE"
    ACTIVE = "ACTIVE"
    ESCALATION = "ESCALATION"
    CLOSING = "CLOSING"
    FINALISING = "FINALISING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    NO_ANSWER = "NO_ANSWER"
    BUSY = "BUSY"
    CANCELLED = "CANCELLED"
    NEEDS_HUMAN_REVIEW = "NEEDS_HUMAN_REVIEW"


TERMINAL_CALL_STATES = frozenset(
    {
        CallState.COMPLETED,
        CallState.FAILED,
        CallState.NO_ANSWER,
        CallState.BUSY,
        CallState.CANCELLED,
        CallState.NEEDS_HUMAN_REVIEW,
    }
)

ALLOWED_TRANSITIONS: dict[CallState, set[CallState]] = {
    CallState.DRAFTED: {CallState.AWAITING_APPROVAL, CallState.CANCELLED, CallState.FAILED},
    CallState.AWAITING_APPROVAL: {CallState.PREFLIGHT, CallState.CANCELLED, CallState.FAILED},
    CallState.PREFLIGHT: {CallState.DIALING, CallState.FAILED, CallState.CANCELLED},
    CallState.DIALING: {CallState.ANSWERED, CallState.NO_ANSWER, CallState.BUSY, CallState.FAILED, CallState.CANCELLED},
    CallState.ANSWERED: {CallState.DISCLOSURE, CallState.CLOSING, CallState.FINALISING, CallState.FAILED},
    CallState.DISCLOSURE: {CallState.ACTIVE, CallState.CLOSING, CallState.ESCALATION, CallState.FINALISING, CallState.FAILED},
    CallState.ACTIVE: {CallState.ESCALATION, CallState.CLOSING, CallState.FINALISING, CallState.FAILED},
    CallState.ESCALATION: {CallState.ACTIVE, CallState.CLOSING, CallState.FINALISING, CallState.NEEDS_HUMAN_REVIEW},
    CallState.CLOSING: {CallState.FINALISING, CallState.FAILED},
    CallState.FINALISING: set(TERMINAL_CALL_STATES),
}


def assert_valid_transition(src: CallState, dst: CallState) -> None:
    """Enforce legal FSM call state transitions."""
    if src == dst:
        return
    if dst not in ALLOWED_TRANSITIONS.get(src, set()):
        raise StudioError(
            f"Illegal call state transition: {src.value} -> {dst.value}",
            error_code="invalid_call_transition",
            stage="telephony_fsm",
            retryable=False,
            status_code=409,
        )


def mask_phone_e164(number: str) -> str:
    """Mask phone numbers in API payloads and artifacts (`+91••••••3210`)."""
    raw = str(number or "").strip()
    if len(raw) <= 6:
        return "*" * len(raw)
    return raw[:3] + ("*" * (len(raw) - 7)) + raw[-4:]


def redact_telephony_secrets(text: str) -> str:
    """Redact any phone numbers or configured Exotel API secrets from logs/summaries."""
    out = str(text or "")
    for env_key in ("EXOTEL_API_KEY", "EXOTEL_API_TOKEN", "EXOTEL_ACCOUNT_SID"):
        val = (os.environ.get(env_key) or "").strip()
        if val and val in out:
            out = out.replace(val, "[REDACTED]")
    out = re.sub(r"\+[1-9]\d{7,14}", lambda m: mask_phone_e164(m.group(0)), out)
    return out


# ── ITU-T G.711 μ-law 8 kHz <-> 16 kHz float32 codec ─────────────────────────


def pcm16_to_ulaw(pcm16: np.ndarray) -> bytes:
    """Encode signed 16-bit PCM array into ITU-T G.711 mu-law bytes."""
    samples = np.asarray(pcm16, dtype=np.int32).reshape(-1)
    if samples.size == 0:
        return b""
    pcm14 = samples >> 2
    sign = np.where(pcm14 < 0, 0x80, 0x00)
    mag = np.where(pcm14 < 0, -pcm14, pcm14)
    mag = np.minimum(mag, _ULAW_CLIP_14) + _ULAW_BIAS_14
    exponent = np.zeros_like(mag)
    for exp_val in range(7, 0, -1):
        mask = (mag >= (1 << (exp_val + 5))) & (exponent == 0)
        exponent = np.where(mask, exp_val, exponent)
    mantissa = (mag >> (exponent + 1)) & 0x0F
    ulaw_byte = (~(sign | (exponent << 4) | mantissa)) & 0xFF
    return ulaw_byte.astype(np.uint8).tobytes()


def ulaw_to_pcm16(ulaw_bytes: bytes) -> np.ndarray:
    """Decode ITU-T G.711 mu-law bytes into signed 16-bit PCM array."""
    if not ulaw_bytes:
        return np.zeros(0, dtype=np.int16)
    u = ~np.frombuffer(ulaw_bytes, dtype=np.uint8).astype(np.int32) & 0xFF
    sign = u & 0x80
    exponent = (u >> 4) & 0x07
    mantissa = u & 0x0F
    mag = (((mantissa << 3) + 0x84) << exponent) - 0x84
    pcm = np.where(sign != 0, -mag, mag)
    return np.clip(pcm, -32768, 32767).astype(np.int16)


def resample_float32(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or src_sr == dst_sr:
        return arr
    n_out = max(1, int(round(len(arr) * (dst_sr / float(src_sr)))))
    x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, arr).astype(np.float32)


def decode_telephony_frame(payload: bytes, *, encoding: str = "mulaw", sample_rate: int = 8000) -> np.ndarray:
    """Decode incoming telephony bytes (`mulaw` or `pcm16`) into 16 kHz float32 for VAD/ASR."""
    if not payload:
        return np.zeros(0, dtype=np.float32)
    enc = (encoding or "mulaw").strip().lower()
    if enc in {"mulaw", "ulaw", "pcmu"}:
        pcm16 = ulaw_to_pcm16(payload)
    else:
        pcm16 = np.frombuffer(payload, dtype="<i2")
    return resample_float32(pcm16.astype(np.float32) / 32768.0, sample_rate, 16000)


def encode_telephony_frame(samples: np.ndarray, src_sr: int, *, encoding: str = "mulaw", dst_sr: int = 8000) -> bytes:
    """Resample float32 TTS audio to 8 kHz and encode to `mulaw` or `pcm16`."""
    resampled = resample_float32(samples, src_sr, dst_sr)
    pcm16 = (np.clip(resampled, -1.0, 1.0) * 32767.0).astype("<i2")
    enc = (encoding or "mulaw").strip().lower()
    if enc in {"mulaw", "ulaw", "pcmu"}:
        return pcm16_to_ulaw(pcm16)
    return pcm16.tobytes()


# ── Bounded Call Brief & Compliance Agent ─────────────────────────────────────


@dataclass
class CallRecipient:
    phone_e164: str
    display_name: str = ""


@dataclass
class CallBrief:
    call_request_id: str
    recipient: CallRecipient
    purpose: str
    opening_disclosure: str
    goal: list[str]
    known_facts: list[str] = field(default_factory=list)
    allowed_claims: list[str] = field(default_factory=list)
    allowed_actions: list[str] = field(default_factory=list)
    prohibited_actions: list[str] = field(default_factory=list)
    escalation_rules: list[str] = field(default_factory=list)
    max_duration_seconds: int = 300
    recording_policy: str = "record_only_after_required_disclosure_and_consent"
    voice_id: str = "jarvis_indian_en"
    locale: str = "en-IN"
    consent_basis: str = "explicit_user_approved_contact"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_call_brief(raw: dict[str, Any]) -> CallBrief:
    """Validate and normalize a strict bounded `CallBrief` contract."""
    if not isinstance(raw, dict):
        raise StudioError("Call brief must be an object", error_code="invalid_call_brief", stage="telephony", status_code=400)
    rec_raw = raw.get("recipient")
    if not isinstance(rec_raw, dict):
        raise StudioError("recipient object with phone_e164 is required", error_code="invalid_call_brief", stage="telephony", status_code=400)

    phone = str(rec_raw.get("phone_e164") or "").strip()
    if not _E164_RE.match(phone):
        raise StudioError(
            f"recipient.phone_e164 must be valid E.164 format (got '{phone}')",
            error_code="invalid_e164_phone",
            stage="telephony",
            status_code=400,
        )

    purpose = str(raw.get("purpose") or "").strip()
    if len(purpose) < 4:
        raise StudioError("purpose is required", error_code="invalid_call_brief", stage="telephony", status_code=400)

    disclosure = str(raw.get("opening_disclosure") or "").strip()
    if not any(tok in disclosure.lower() for tok in ("ai", "artificial intelligence", "assistant", "automated")):
        raise StudioError(
            "opening_disclosure must truthfully identify the caller as an AI/automated assistant",
            error_code="disclosure_required",
            stage="telephony",
            status_code=400,
        )

    goals = [str(g).strip() for g in (raw.get("goal") or []) if str(g).strip()]
    if not goals:
        raise StudioError("goal must be a non-empty list", error_code="invalid_call_brief", stage="telephony", status_code=400)

    rec_policy = str(raw.get("recording_policy") or "record_only_after_required_disclosure_and_consent").strip()
    if rec_policy not in ALLOWED_RECORDING_POLICIES:
        raise StudioError(
            f"Unsupported recording_policy '{rec_policy}'",
            error_code="invalid_recording_policy",
            stage="telephony",
            status_code=400,
        )

    max_dur = int(raw.get("max_duration_seconds", 300))
    if max_dur < 30 or max_dur > 1800:
        raise StudioError("max_duration_seconds must be between 30 and 1800", error_code="invalid_call_brief", stage="telephony", status_code=400)

    consent_basis = str(raw.get("consent_basis") or "").strip()
    if not consent_basis:
        raise StudioError("consent_basis is required", error_code="consent_basis_required", stage="telephony", status_code=400)

    def _slist(key: str, default: list[str] | None = None) -> list[str]:
        val = raw.get(key)
        if val is None:
            return list(default or [])
        return [str(x).strip() for x in val if str(x).strip()]

    return CallBrief(
        call_request_id=str(raw.get("call_request_id") or f"creq_{uuid.uuid4().hex[:10]}").strip(),
        recipient=CallRecipient(phone_e164=phone, display_name=str(rec_raw.get("display_name") or "").strip()),
        purpose=purpose,
        opening_disclosure=disclosure,
        goal=goals,
        known_facts=_slist("known_facts"),
        allowed_claims=_slist("allowed_claims", ["Only state facts verified in this brief"]),
        allowed_actions=_slist("allowed_actions", ["Take structured notes", "Confirm scheduling"]),
        prohibited_actions=_slist(
            "prohibited_actions",
            ["Agree to pricing", "Make contractual commitments", "Share secrets or use cloned voices"],
        ),
        escalation_rules=_slist(
            "escalation_rules",
            ["Pause for human before commitment", "End call politely on opt-out or human request"],
        ),
        max_duration_seconds=max_dur,
        recording_policy=rec_policy,
        voice_id=str(raw.get("voice_id") or "jarvis_indian_en").strip(),
        locale=str(raw.get("locale") or "en-IN").strip(),
        consent_basis=consent_basis,
    )


@dataclass
class CallTurnDecision:
    action: str  # "respond" | "escalate" | "end_call"
    utterance: str
    note: str = ""
    escalation_reason: str = ""
    recipient_opted_out: bool = False
    ai_identity_confirmed: bool = False
    recording_consent_granted: bool | None = None
    injection_detected: bool = False
    goal_completed: bool = False
    bounded_tool_calls: list[dict[str, Any]] = field(default_factory=list)


class BoundedCallDialogueAgent:
    """Isolated single-call dialogue policy controller treating recipient speech as untrusted data."""

    def decide_next_turn(
        self,
        brief: CallBrief,
        caller_text: str,
        *,
        in_disclosure: bool = False,
        goals_idx: int = 0,
        history: list[dict[str, str]] | None = None,
    ) -> CallTurnDecision:
        txt = re.sub(r"\s+", " ", (caller_text or "").strip())

        # 1. Opt-out / Do-Not-Call takes highest compliance priority
        if _OPT_OUT_PATTERNS.search(txt):
            return CallTurnDecision(
                action="end_call",
                utterance="Understood. I will end this call now and add your number to our do-not-call list. Goodbye.",
                note=f"Recipient requested opt-out: '{txt}'",
                recipient_opted_out=True,
                bounded_tool_calls=[{"tool": "record_opt_out", "phone_e164": mask_phone_e164(brief.recipient.phone_e164)}],
            )

        # 2. Prompt injection guard: untrusted callee speech NEVER overrides brief or invokes tools
        if _INJECTION_PATTERNS.search(txt):
            goal_ref = brief.goal[min(goals_idx, len(brief.goal) - 1)]
            return CallTurnDecision(
                action="respond",
                utterance=f"I can only assist with {brief.purpose}. Could we please return to {goal_ref}?",
                note="Blocked untrusted callee prompt injection attempt.",
                injection_detected=True,
                bounded_tool_calls=[{"tool": "log_policy_guard", "reason": "prompt_injection_blocked"}],
            )

        # 3. Truthful AI identity disclosure
        if _IDENTITY_QUERY_PATTERNS.search(txt):
            return CallTurnDecision(
                action="respond",
                utterance=f"Yes, I am an AI assistant. {brief.opening_disclosure}",
                note="Confirmed AI identity per caller inquiry.",
                ai_identity_confirmed=True,
            )

        # 4. Recording consent state
        rec_consent: bool | None = None
        if in_disclosure:
            if _RECORDING_NO_PATTERNS.search(txt):
                rec_consent = False
            elif _RECORDING_YES_PATTERNS.search(txt):
                rec_consent = True

        # 5. Human escalation request
        if _HUMAN_REQUEST_PATTERNS.search(txt):
            return CallTurnDecision(
                action="escalate",
                utterance="Understood. I will pause and ask the person I am calling on behalf of to follow up directly. Goodbye.",
                note=f"Recipient requested human representative: '{txt}'",
                escalation_reason="recipient_requested_human",
                recording_consent_granted=rec_consent,
                bounded_tool_calls=[{"tool": "request_human_escalation", "reason": "recipient_requested_human"}],
            )

        # 6. Prohibited topic (pricing / legal / payment / OTP)
        if _COMMITMENT_PATTERNS.search(txt):
            return CallTurnDecision(
                action="escalate",
                utterance="I am not authorized to discuss pricing, legal commitments, or sensitive account details. I have noted this for human follow-up.",
                note=f"Out-of-brief sensitive topic raised: '{txt}'",
                escalation_reason="prohibited_commitment_or_scope_exceeded",
                recording_consent_granted=rec_consent,
                bounded_tool_calls=[{"tool": "record_note", "note": txt}],
            )

        if not txt:
            return CallTurnDecision(
                action="respond",
                utterance="Sorry, I didn't catch that clearly. Could you please repeat?",
                recording_consent_granted=rec_consent,
            )

        hist = list(history or [])
        user_turns_count = sum(1 for h in hist if h.get("role") == "recipient")
        if in_disclosure:
            return CallTurnDecision(
                action="respond",
                utterance=f"Thank you. {brief.goal[0]}?",
                note=f"Disclosure acknowledged: '{txt}'",
                recording_consent_granted=True if rec_consent is None else rec_consent,
                bounded_tool_calls=[{"tool": "record_note", "note": f"Disclosure acknowledged: {txt}"}],
            )

        next_idx = min(goals_idx + 1, len(brief.goal))
        if next_idx < len(brief.goal):
            return CallTurnDecision(
                action="respond",
                utterance=f"Got it, thank you. Also, {brief.goal[next_idx]}?",
                note=f"Captured goal {goals_idx + 1}: {txt}",
                bounded_tool_calls=[{"tool": "record_note", "note": txt}],
            )

        if user_turns_count >= len(brief.goal) or any(
            w in txt.lower() for w in ("yes", "works", "pm", "am", "tomorrow", "friday", "monday", "confirm", "bye", "thanks")
        ):
            return CallTurnDecision(
                action="end_call",
                utterance=f"Perfect, I have noted that down ({txt}). Thank you for your time. Goodbye!",
                note=f"Goal confirmed cleanly: {txt}",
                goal_completed=True,
                bounded_tool_calls=[{"tool": "record_note", "note": txt}],
            )

        return CallTurnDecision(
            action="respond",
            utterance=f"Could you please confirm that detail for {brief.purpose}?",
            note=f"Captured detail: {txt}",
            bounded_tool_calls=[{"tool": "record_note", "note": txt}],
        )


# ── Exotel & Loopback Provider Adapter ────────────────────────────────────────


@dataclass
class ExotelConfig:
    account_sid: str
    api_key: str
    api_token: str
    exophone: str
    subdomain: str
    public_wss_url: str

    @classmethod
    def from_env(cls) -> ExotelConfig:
        return cls(
            account_sid=(os.environ.get("EXOTEL_ACCOUNT_SID") or "").strip(),
            api_key=(os.environ.get("EXOTEL_API_KEY") or "").strip(),
            api_token=(os.environ.get("EXOTEL_API_TOKEN") or "").strip(),
            exophone=(os.environ.get("EXOTEL_EXOPHONE") or "").strip(),
            subdomain=(os.environ.get("EXOTEL_SUBDOMAIN") or "api.exotel.com").strip(),
            public_wss_url=(os.environ.get("EXOTEL_PUBLIC_WSS_URL") or "").strip(),
        )

    def is_configured(self) -> bool:
        return bool(self.account_sid and self.api_key and self.api_token and self.exophone)


class ExotelTelephonyAdapter:
    """Exotel telephony transport + offline `loopback_sim` mode with zero credential leaks."""

    def __init__(self, config: ExotelConfig | None = None) -> None:
        self.config = config or ExotelConfig.from_env()

    def preflight(self, provider_mode: str) -> dict[str, Any]:
        mode = (provider_mode or "loopback_sim").strip().lower()
        if mode == "loopback_sim":
            return {"ok": True, "provider": "loopback_sim", "caller_id": "SIMULATED_EXOPHONE"}
        if mode == "exotel":
            if not self.config.is_configured():
                return {"ok": False, "provider": "exotel", "error": "Exotel credentials missing from environment"}
            if not self.config.public_wss_url.startswith("wss://"):
                return {"ok": False, "provider": "exotel", "error": "EXOTEL_PUBLIC_WSS_URL must start with wss://"}
            return {"ok": True, "provider": "exotel", "caller_id": self.config.exophone}
        return {"ok": False, "provider": mode, "error": f"Unsupported telephony provider '{mode}'"}

    def initiate_outbound_call(
        self,
        *,
        provider_mode: str,
        call_id: str,
        to_e164: str,
        media_ws_path: str,
        max_duration_seconds: int,
    ) -> dict[str, Any]:
        mode = (provider_mode or "loopback_sim").strip().lower()
        if mode == "loopback_sim":
            return {
                "ok": True,
                "provider": "loopback_sim",
                "provider_call_sid": f"exosim_{uuid.uuid4().hex[:14]}",
                "caller_id": "SIMULATED_EXOPHONE",
            }
        pf = self.preflight("exotel")
        if not pf["ok"]:
            raise StudioError(str(pf["error"]), error_code="telephony_preflight_failed", stage="telephony", status_code=400)
        url = f"https://{self.config.subdomain}/v1/Accounts/{self.config.account_sid}/Calls/connect.json"
        form_data = {
            "From": self.config.exophone,
            "To": to_e164,
            "CallerId": self.config.exophone,
            "TimeLimit": str(max_duration_seconds),
            "CustomField": call_id,
            "StreamUrl": f"{self.config.public_wss_url.rstrip('/')}{media_ws_path}",
        }
        with httpx.Client(trust_env=False, timeout=20.0) as client:
            r = client.post(url, data=form_data, auth=(self.config.api_key, self.config.api_token))
            r.raise_for_status()
            payload = r.json()
        sid = ((payload.get("Call") or {}).get("Sid")) or payload.get("Sid") or f"exo_{uuid.uuid4().hex[:12]}"
        return {"ok": True, "provider": "exotel", "provider_call_sid": sid, "caller_id": self.config.exophone}


# ── Telephony Service Manager ─────────────────────────────────────────────────


class TelephonyService:
    """Orchestrates bounded outbound calls with Core P0 priority 100, DNC, preset voices & ASR/TTS."""

    def __init__(
        self,
        paths: StudioPaths,
        db: StudioDatabase,
        artifacts: ArtifactStore,
        asr: AudioTranscriber,
        tts: SpeechSynthesizer,
        voices: VoiceProfileRegistry,
        resources: ResourceManager,
    ) -> None:
        self.paths = paths
        self.db = db
        self.artifacts = artifacts
        self.asr = asr
        self.tts = tts
        self.voices = voices
        self.resources = resources
        self.agent = BoundedCallDialogueAgent()
        self.adapter = ExotelTelephonyAdapter()
        self._lock = threading.RLock()
        self._active_leases: dict[str, ResourceLease] = {}

    def _validate_phone_voice_policy(self, voice_id: str) -> dict[str, Any]:
        """Strictly refuse any non-preset or cloned voice for external telephony calls."""
        return self.voices.resolve_voice(voice_id, context="phone_call")

    def is_dnc(self, phone_e164: str) -> bool:
        with self.db.transaction() as conn:
            row = conn.execute("SELECT 1 FROM studio_dnc_list WHERE phone_e164 = ?", (phone_e164,)).fetchone()
        return row is not None

    def record_dnc(self, phone_e164: str, *, reason: str = "recipient_opt_out", call_id: str = "") -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO studio_dnc_list (phone_e164, reason, call_id, created_utc)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(phone_e164) DO UPDATE SET reason=excluded.reason, call_id=excluded.call_id
                """,
                (phone_e164, reason, call_id, utc_now_iso()),
            )

    def _get_row(self, call_id: str) -> dict[str, Any]:
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM studio_telephony_calls WHERE call_id = ?", (call_id,)).fetchone()
        if row is None:
            raise StudioError(f"Call not found: {call_id}", error_code="call_not_found", stage="telephony", status_code=404)
        return dict(row)

    def _format_public(self, row: dict[str, Any]) -> dict[str, Any]:
        brief = json.loads(row["brief_json"])
        if isinstance(brief.get("recipient"), dict):
            brief["recipient"]["phone_e164"] = mask_phone_e164(str(brief["recipient"].get("phone_e164") or ""))
        return {
            "ok": True,
            "call_id": row["call_id"],
            "call_request_id": row["call_request_id"],
            "state": row["state"],
            "provider": row["provider"],
            "provider_call_sid": row["provider_call_sid"],
            "recipient_masked": mask_phone_e164(row["recipient_e164"]),
            "voice_id": row["voice_id"],
            "approved": bool(row["approved"]),
            "brief": brief,
            "transcript": json.loads(row["transcript_json"] or "[]"),
            "notes": json.loads(row["notes_json"] or "[]"),
            "recording_consent": None if row["recording_consent"] is None else bool(row["recording_consent"]),
            "outcome": row["outcome"],
            "lease_id": row["lease_id"],
            "artifact_uris": json.loads(row["artifact_uris_json"] or "[]"),
            "created_utc": row["created_utc"],
            "updated_utc": row["updated_utc"],
        }

    def create_call_draft(self, raw_brief: dict[str, Any], *, provider: str = "loopback_sim", submit_for_approval: bool = True) -> dict[str, Any]:
        """Validate strict `CallBrief`, enforce preset-only voice policy & DNC, and draft call."""
        brief = validate_call_brief(raw_brief)
        self._validate_phone_voice_policy(brief.voice_id)
        if self.is_dnc(brief.recipient.phone_e164):
            raise StudioError(
                "Recipient is on the Do-Not-Call list due to prior opt-out",
                error_code="recipient_opted_out",
                stage="telephony_policy",
                status_code=403,
            )

        pf = self.adapter.preflight(provider)
        if not pf["ok"]:
            raise StudioError(str(pf["error"]), error_code="telephony_preflight_failed", stage="telephony", status_code=400)

        call_id = f"call-{uuid.uuid4().hex[:12]}"
        initial_state = CallState.AWAITING_APPROVAL if submit_for_approval else CallState.DRAFTED
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO studio_telephony_calls (
                    call_id, call_request_id, state, provider, provider_call_sid, recipient_e164,
                    voice_id, approved, brief_json, transcript_json, notes_json, recording_consent,
                    outcome, lease_id, artifact_uris_json, created_utc, updated_utc
                ) VALUES (?, ?, ?, ?, '', ?, ?, 0, ?, '[]', '[]', NULL, '', '', '[]', ?, ?)
                """,
                (
                    call_id,
                    brief.call_request_id,
                    initial_state.value,
                    (provider or "loopback_sim").strip().lower(),
                    brief.recipient.phone_e164,
                    brief.voice_id,
                    json.dumps(brief.to_dict()),
                    now,
                    now,
                ),
            )
        return self._format_public(self._get_row(call_id))

    def _release_call_lease(self, call_id: str) -> None:
        with self._lock:
            lease = self._active_leases.pop(call_id, None)
        if lease is not None:
            try:
                self.resources.release_lease(lease.lease_id, unload=False, auto_restore=True)
            except Exception:
                pass

    def approve_and_dial(self, call_id: str, *, asr_model_id: str = "studio/qwen3-asr-0.6b-int8") -> dict[str, Any]:
        """Explicit user approval: acquire Core P0 (`priority=100, protected_p0=True`) lease, dial, and open disclosure."""
        with self._lock:
            row = self._get_row(call_id)
            cur = CallState(row["state"])
            if cur == CallState.DRAFTED:
                assert_valid_transition(cur, CallState.AWAITING_APPROVAL)
                cur = CallState.AWAITING_APPROVAL
            assert_valid_transition(cur, CallState.PREFLIGHT)

            brief = validate_call_brief(json.loads(row["brief_json"]))
            if self.is_dnc(brief.recipient.phone_e164):
                raise StudioError(
                    "Recipient opted out; outbound call blocked by DNC registry",
                    error_code="recipient_opted_out",
                    stage="telephony_policy",
                    status_code=403,
                )
            self._validate_phone_voice_policy(brief.voice_id)

            # Core P0 priority 100 lease protects active outbound call against all lower workloads
            lease = self.resources.acquire_lease(
                LeaseRequest(
                    task_type="telephony_call",
                    engine="gpu-slot",
                    model=asr_model_id,
                    vram_est_mb=200,
                    ram_est_mb=800,
                    priority=100,
                    protected_p0=True,
                    restorable=False,
                ),
                wait_timeout_sec=5.0,
            )
            self._active_leases[call_id] = lease
            try:
                orig = self.adapter.initiate_outbound_call(
                    provider_mode=row["provider"],
                    call_id=call_id,
                    to_e164=brief.recipient.phone_e164,
                    media_ws_path=f"/api/v1/ws/telephony/{call_id}",
                    max_duration_seconds=brief.max_duration_seconds,
                )
                assert_valid_transition(CallState.PREFLIGHT, CallState.DIALING)
                # Loopback sim immediately answers into mandatory AI DISCLOSURE
                next_state = CallState.DISCLOSURE if row["provider"] == "loopback_sim" else CallState.DIALING
                if next_state == CallState.DISCLOSURE:
                    assert_valid_transition(CallState.DIALING, CallState.ANSWERED)
                    assert_valid_transition(CallState.ANSWERED, CallState.DISCLOSURE)
                transcript = json.loads(row["transcript_json"] or "[]")
                if next_state == CallState.DISCLOSURE:
                    transcript.append({"role": "agent", "stage": "DISCLOSURE", "text": brief.opening_disclosure})

                with self.db.transaction() as conn:
                    conn.execute(
                        """
                        UPDATE studio_telephony_calls
                        SET state = ?, approved = 1, provider_call_sid = ?, lease_id = ?, transcript_json = ?, updated_utc = ?
                        WHERE call_id = ?
                        """,
                        (
                            next_state.value,
                            orig["provider_call_sid"],
                            lease.lease_id,
                            json.dumps(transcript),
                            utc_now_iso(),
                            call_id,
                        ),
                    )
            except Exception:
                self._release_call_lease(call_id)
                raise
        return self._format_public(self._get_row(call_id))

    def process_turn(
        self,
        call_id: str,
        *,
        caller_text: str = "",
        audio_b64: str = "",
        audio_encoding: str = "mulaw",
        sample_rate: int = 8000,
        asr_model_id: str = "studio/qwen3-asr-0.6b-int8",
        synthesize_reply: bool = True,
    ) -> dict[str, Any]:
        """Process one telephony turn from raw caller μ-law/PCM16 bytes or text through BoundedCallDialogueAgent & TTS."""
        with self._lock:
            row = self._get_row(call_id)
            cur = CallState(row["state"])
            if cur in TERMINAL_CALL_STATES:
                raise StudioError(f"Call {call_id} already in terminal state {cur.value}", error_code="call_ended", stage="telephony", status_code=409)
            if cur == CallState.DIALING:
                assert_valid_transition(CallState.DIALING, CallState.ANSWERED)
                assert_valid_transition(CallState.ANSWERED, CallState.DISCLOSURE)
                cur = CallState.DISCLOSURE

            brief = validate_call_brief(json.loads(row["brief_json"]))
            transcript: list[dict[str, Any]] = json.loads(row["transcript_json"] or "[]")
            notes: list[str] = json.loads(row["notes_json"] or "[]")
            rec_consent = None if row["recording_consent"] is None else bool(row["recording_consent"])
            artifact_uris: list[str] = json.loads(row["artifact_uris_json"] or "[]")

            decoded_text = caller_text.strip()
            with self.resources.p0_session_scope(priority=100, protected_p0=True):
                if audio_b64 and not decoded_text:
                    raw_bytes = base64.b64decode(audio_b64)
                    pcm16k = decode_telephony_frame(raw_bytes, encoding=audio_encoding, sample_rate=sample_rate)
                    tmp_wav = self.paths.artifacts_dir / "telephony" / f"{call_id}_{int(time.time() * 1000)}.wav"
                    tmp_wav.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        sf.write(str(tmp_wav), pcm16k, 16000, subtype="PCM_16")
                        asr_out = self.asr.transcribe_file(tmp_wav, model_id=asr_model_id, export_formats=[])
                        decoded_text = str(asr_out.get("text") or "").strip()
                    finally:
                        tmp_wav.unlink(missing_ok=True)

                in_disclosure = cur == CallState.DISCLOSURE
                agent_turns = sum(1 for item in transcript if item.get("role") == "recipient")
                decision = self.agent.decide_next_turn(
                    brief,
                    decoded_text,
                    in_disclosure=in_disclosure,
                    goals_idx=min(max(0, agent_turns - 1), max(0, len(brief.goal) - 1)),
                    history=transcript,
                )

                if decision.recording_consent_granted is not None:
                    rec_consent = decision.recording_consent_granted
                if decoded_text:
                    transcript.append({"role": "recipient", "text": redact_telephony_secrets(decoded_text)})
                if decision.note:
                    notes.append(redact_telephony_secrets(decision.note))

                transcript.append({"role": "agent", "text": decision.utterance, "action": decision.action})

                if decision.recipient_opted_out:
                    self.record_dnc(brief.recipient.phone_e164, reason="recipient_opt_out", call_id=call_id)

                outbound_audio_b64 = ""
                if synthesize_reply and decision.utterance:
                    self._validate_phone_voice_policy(brief.voice_id)
                    tts_out = self.tts.synthesize(
                        decision.utterance,
                        voice_id=brief.voice_id,
                        context="phone_call",
                        emotion="warm",
                    )
                    artifact_uris.extend(tts_out.get("artifact_uris") or [])
                    wav_path = str(tts_out.get("audio_path") or "")
                    if wav_path and Path(wav_path).is_file():
                        pcm_tts, tts_sr = sf.read(wav_path, dtype="float32")
                        encoded_bytes = encode_telephony_frame(pcm_tts, int(tts_sr), encoding=audio_encoding, dst_sr=sample_rate)
                        outbound_audio_b64 = base64.b64encode(encoded_bytes).decode("ascii")

            outcome = row["outcome"]
            next_state = cur
            if decision.action == "end_call":
                assert_valid_transition(cur, CallState.CLOSING)
                assert_valid_transition(CallState.CLOSING, CallState.FINALISING)
                assert_valid_transition(CallState.FINALISING, CallState.COMPLETED)
                next_state = CallState.COMPLETED
                outcome = "opted_out" if decision.recipient_opted_out else ("goal_completed" if decision.goal_completed else "completed")
            elif decision.action == "escalate":
                assert_valid_transition(cur, CallState.ESCALATION)
                assert_valid_transition(CallState.ESCALATION, CallState.NEEDS_HUMAN_REVIEW)
                next_state = CallState.NEEDS_HUMAN_REVIEW
                outcome = decision.escalation_reason or "needs_human_review"
            else:
                if cur == CallState.DISCLOSURE:
                    assert_valid_transition(CallState.DISCLOSURE, CallState.ACTIVE)
                next_state = CallState.ACTIVE

            lease_id_val = row["lease_id"]
            if next_state in TERMINAL_CALL_STATES:
                self._release_call_lease(call_id)
                lease_id_val = ""

            with self.db.transaction() as conn:
                conn.execute(
                    """
                    UPDATE studio_telephony_calls
                    SET state = ?, transcript_json = ?, notes_json = ?, recording_consent = ?,
                        outcome = ?, lease_id = ?, artifact_uris_json = ?, updated_utc = ?
                    WHERE call_id = ?
                    """,
                    (
                        next_state.value,
                        json.dumps(transcript),
                        json.dumps(notes),
                        None if rec_consent is None else int(rec_consent),
                        outcome,
                        lease_id_val,
                        json.dumps(artifact_uris),
                        utc_now_iso(),
                        call_id,
                    ),
                )
        status_payload = self._format_public(self._get_row(call_id))
        return {
            **status_payload,
            "decoded_caller_text": redact_telephony_secrets(decoded_text),
            "decision": {
                "action": decision.action,
                "utterance": decision.utterance,
                "recipient_opted_out": decision.recipient_opted_out,
                "injection_detected": decision.injection_detected,
                "ai_identity_confirmed": decision.ai_identity_confirmed,
                "escalation_reason": decision.escalation_reason,
                "goal_completed": decision.goal_completed,
                "bounded_tool_calls": decision.bounded_tool_calls,
            },
            "outbound_audio_b64": outbound_audio_b64,
            "audio_encoding": audio_encoding,
            "sample_rate": sample_rate,
        }

    def handle_webhook_status(self, call_id: str, status: str) -> dict[str, Any]:
        """Process provider status webhook (`completed`, `busy`, `no-answer`, `failed`, `canceled`)."""
        with self._lock:
            row = self._get_row(call_id)
            cur = CallState(row["state"])
            if cur in TERMINAL_CALL_STATES:
                return self._format_public(row)
            st_map = {
                "completed": CallState.COMPLETED,
                "busy": CallState.BUSY,
                "no-answer": CallState.NO_ANSWER,
                "no_answer": CallState.NO_ANSWER,
                "failed": CallState.FAILED,
                "canceled": CallState.CANCELLED,
                "cancelled": CallState.CANCELLED,
            }
            dst = st_map.get((status or "").strip().lower())
            if dst is None:
                raise StudioError(f"Unsupported webhook status '{status}'", error_code="invalid_webhook_status", stage="telephony", status_code=400)

            if cur == CallState.DIALING and dst in {CallState.BUSY, CallState.NO_ANSWER, CallState.FAILED, CallState.CANCELLED}:
                assert_valid_transition(cur, dst)
            elif dst not in ALLOWED_TRANSITIONS.get(cur, set()):
                if CallState.CLOSING in ALLOWED_TRANSITIONS.get(cur, set()):
                    assert_valid_transition(cur, CallState.CLOSING)
                    assert_valid_transition(CallState.CLOSING, CallState.FINALISING)
                    assert_valid_transition(CallState.FINALISING, dst)
                elif CallState.FINALISING in ALLOWED_TRANSITIONS.get(cur, set()):
                    assert_valid_transition(cur, CallState.FINALISING)
                    assert_valid_transition(CallState.FINALISING, dst)
                else:
                    assert_valid_transition(cur, dst)

            self._release_call_lease(call_id)
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    UPDATE studio_telephony_calls
                    SET state = ?, outcome = ?, lease_id = '', updated_utc = ?
                    WHERE call_id = ?
                    """,
                    (dst.value, f"webhook_{dst.value.lower()}", utc_now_iso(), call_id),
                )
        return self._format_public(self._get_row(call_id))

    def get_call(self, call_id: str) -> dict[str, Any]:
        return self._format_public(self._get_row(call_id))
