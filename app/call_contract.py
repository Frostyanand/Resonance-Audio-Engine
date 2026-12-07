from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


_E164_RE = re.compile(r"^\+[1-9]\d{7,14}$")


class CallState(str, Enum):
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

ALLOWED_RECORDING_POLICIES = frozenset(
    {
        "never_record",
        "record_only_after_required_disclosure_and_consent",
        "record_after_disclosure_notice",
    }
)


class InvalidCallTransition(RuntimeError):
    pass


def assert_valid_transition(src: CallState, dst: CallState) -> None:
    if src == dst:
        return
    if dst not in ALLOWED_TRANSITIONS.get(src, set()):
        raise InvalidCallTransition(f"Illegal call state transition: {src.value} -> {dst.value}")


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
    """Validate and normalize a Call Brief Contract strictly before approval/dialing."""
    if not isinstance(raw, dict):
        raise ValueError("Call brief must be an object")

    rec_raw = raw.get("recipient")
    if not isinstance(rec_raw, dict):
        raise ValueError("recipient object with explicit phone_e164 is required")

    phone = str(rec_raw.get("phone_e164") or "").strip()
    if not _E164_RE.match(phone):
        raise ValueError(f"recipient.phone_e164 must be a verified E.164 number like +91XXXXXXXXXX (got '{phone}')")

    purpose = str(raw.get("purpose") or "").strip()
    if not purpose or len(purpose) < 4:
        raise ValueError("purpose is required")

    disclosure = str(raw.get("opening_disclosure") or "").strip()
    if not disclosure:
        raise ValueError("opening_disclosure identifying the AI assistant is mandatory")
    low_disc = disclosure.lower()
    if not any(tok in low_disc for tok in ("ai", "artificial intelligence", "assistant", "automated")):
        raise ValueError("opening_disclosure must truthfully identify the caller as an AI/automated assistant")

    goals = [str(g).strip() for g in (raw.get("goal") or []) if str(g).strip()]
    if not goals:
        raise ValueError("goal must be a non-empty list of explicit objectives")

    rec_policy = str(raw.get("recording_policy") or "record_only_after_required_disclosure_and_consent").strip()
    if rec_policy not in ALLOWED_RECORDING_POLICIES:
        raise ValueError(f"Unsupported recording_policy '{rec_policy}'. Allowed: {sorted(ALLOWED_RECORDING_POLICIES)}")

    try:
        max_dur = int(raw.get("max_duration_seconds", 300))
    except (TypeError, ValueError) as exc:
        raise ValueError("max_duration_seconds must be an integer") from exc
    if max_dur < 30 or max_dur > 1800:
        raise ValueError("max_duration_seconds must be between 30 and 1800 seconds")

    consent_basis = str(raw.get("consent_basis") or "").strip()
    if not consent_basis:
        raise ValueError("consent_basis describing verified basis/permission for contacting the recipient is required")

    def _str_list(key: str, default: list[str] | None = None) -> list[str]:
        val = raw.get(key)
        if val is None:
            return list(default or [])
        return [str(x).strip() for x in val if str(x).strip()]

    return CallBrief(
        call_request_id=str(raw.get("call_request_id") or "").strip(),
        recipient=CallRecipient(
            phone_e164=phone,
            display_name=str(rec_raw.get("display_name") or "").strip(),
        ),
        purpose=purpose,
        opening_disclosure=disclosure,
        goal=goals,
        known_facts=_str_list("known_facts"),
        allowed_claims=_str_list("allowed_claims", ["Only state verified information present in this brief"]),
        allowed_actions=_str_list("allowed_actions", ["Take structured notes", "Confirm scheduling preferences"]),
        prohibited_actions=_str_list(
            "prohibited_actions",
            ["Agree to pricing", "Make contractual commitments", "Share private information not in the brief"],
        ),
        escalation_rules=_str_list(
            "escalation_rules",
            ["Ask user before any commitment", "End call politely if recipient asks for human or refuses"],
        ),
        max_duration_seconds=max_dur,
        recording_policy=rec_policy,
        voice_id=str(raw.get("voice_id") or "jarvis_indian_en").strip(),
        locale=str(raw.get("locale") or "en-IN").strip(),
        consent_basis=consent_basis,
    )
