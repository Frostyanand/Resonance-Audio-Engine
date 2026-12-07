from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any


def split_clauses(text: str) -> list[str]:
    """Split text at natural sentence/clause boundaries for low-latency streaming."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?;:])\s+", cleaned)
    out: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(p) > 180 and "," in p:
            sub = re.split(r"(?<=,)\s+", p)
            out.extend([s.strip() for s in sub if s.strip()])
        else:
            out.append(p)
    return out


ALLOWED_EMOTIONS = frozenset({"neutral", "warm", "curious", "calm", "excited", "focused", "empathetic"})


def clamp_float(value: Any, lo: float, hi: float, default: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


def clamp_int(value: Any, lo: int, hi: int, default: int) -> int:
    try:
        v = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


def normalize_emotion(emotion: str | None) -> str:
    e = (emotion or "neutral").strip().lower()
    return e if e in ALLOWED_EMOTIONS else "neutral"


@dataclass
class DeliverySegment:
    text: str
    emotion: str = "neutral"
    intensity: float = 0.35
    rate: float = 1.0
    pause_after_ms: int = 180

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DeliveryPlan:
    voice_id: str = ""
    language: str = "en-US"
    segments: list[DeliverySegment] = field(default_factory=list)

    def full_text(self) -> str:
        return " ".join(seg.text.strip() for seg in self.segments if seg.text.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "voice_id": self.voice_id,
            "language": self.language,
            "segments": [s.to_dict() for s in self.segments],
        }


def _merge_short_clauses(clauses: list[str], min_chars: int = 24) -> list[str]:
    """Look-ahead merge tiny trailing/leading clauses so speech isn't choppy."""
    if len(clauses) <= 1 or min_chars <= 0:
        return clauses
    merged: list[str] = []
    buf = ""
    for cl in clauses:
        cl_s = cl.strip()
        if not cl_s:
            continue
        buf = f"{buf} {cl_s}".strip() if buf else cl_s
        if len(buf) >= min_chars or cl_s.endswith(("?", "!")):
            merged.append(buf)
            buf = ""
    if buf:
        if merged:
            merged[-1] = f"{merged[-1]} {buf}".strip()
        else:
            merged.append(buf)
    return merged


def _infer_punctuation_pause(clause: str, is_last: bool, base_pause_ms: int | None) -> int:
    if is_last:
        return 0 if base_pause_ms is None else clamp_int(base_pause_ms, 0, 3000, 0)
    if base_pause_ms is not None:
        return clamp_int(base_pause_ms, 0, 3000, 180)
    s = clause.rstrip()
    if s.endswith(("?", "!", "...")):
        return 260
    if s.endswith("."):
        return 200
    if s.endswith((";", ":")):
        return 150
    if s.endswith(","):
        return 90
    return 140


def build_delivery_plan(
    text: str,
    *,
    voice_id: str = "",
    language: str = "en-US",
    emotion: str = "auto",
    intensity: float = 0.35,
    rate: float = 1.0,
    pause_after_ms: int | None = None,
    min_clause_chars: int = 24,
) -> DeliveryPlan:
    """Build a provider-neutral DeliveryPlan while strictly preserving exact words."""
    norm = re.sub(r"\s+", " ", (text or "").strip())
    if not norm:
        raise ValueError("Delivery text cannot be empty")

    raw_clauses = split_clauses(norm)
    clauses = _merge_short_clauses(raw_clauses, min_chars=min_clause_chars)
    safe_rate = clamp_float(rate, 0.65, 1.45, 1.0)
    safe_intensity = clamp_float(intensity, 0.0, 1.0, 0.35)
    auto_mode = (emotion or "auto").strip().lower() == "auto"

    segments: list[DeliverySegment] = []
    for idx, cl in enumerate(clauses):
        is_last = idx == len(clauses) - 1
        if auto_mode:
            if cl.rstrip().endswith("?"):
                seg_emo = "curious"
            elif cl.rstrip().endswith("!"):
                seg_emo = "warm"
            else:
                seg_emo = "neutral"
        else:
            seg_emo = normalize_emotion(emotion)

        segments.append(
            DeliverySegment(
                text=cl,
                emotion=seg_emo,
                intensity=safe_intensity,
                rate=safe_rate,
                pause_after_ms=_infer_punctuation_pause(cl, is_last, pause_after_ms),
            )
        )
    return DeliveryPlan(voice_id=voice_id, language=language, segments=segments)


def parse_delivery_plan(data: dict[str, Any], *, default_voice_id: str = "") -> DeliveryPlan:
    """Validate and normalize an explicit caller-supplied delivery plan."""
    if not isinstance(data, dict):
        raise ValueError("delivery_plan must be a JSON object")
    raw_segs = data.get("segments")
    if not isinstance(raw_segs, list) or not raw_segs:
        raise ValueError("delivery_plan.segments must be a non-empty list")

    segments: list[DeliverySegment] = []
    for i, item in enumerate(raw_segs):
        if not isinstance(item, dict):
            raise ValueError(f"delivery_plan.segments[{i}] must be an object")
        txt = re.sub(r"\s+", " ", str(item.get("text") or "").strip())
        if not txt:
            raise ValueError(f"delivery_plan.segments[{i}].text cannot be empty")
        segments.append(
            DeliverySegment(
                text=txt,
                emotion=normalize_emotion(item.get("emotion")),
                intensity=clamp_float(item.get("intensity", 0.35), 0.0, 1.0, 0.35),
                rate=clamp_float(item.get("rate", 1.0), 0.65, 1.45, 1.0),
                pause_after_ms=clamp_int(item.get("pause_after_ms", 160), 0, 3000, 160),
            )
        )

    return DeliveryPlan(
        voice_id=str(data.get("voice_id") or default_voice_id or ""),
        language=str(data.get("language") or "en-US"),
        segments=segments,
    )


_EMOTION_TO_INSTRUCT = {
    "neutral": "Speak naturally and clearly.",
    "warm": "Speak in a warm, friendly, conversational tone.",
    "curious": "Speak with an engaged, slightly curious rising intonation.",
    "calm": "Speak slowly in a calm, reassuring voice.",
    "excited": "Speak with bright energy and enthusiasm.",
    "focused": "Speak with crisp, steady, focused clarity.",
    "empathetic": "Speak gently with supportive empathy.",
}

_EMOTION_SPEED_MOD = {
    "neutral": 1.0,
    "warm": 0.98,
    "curious": 1.01,
    "calm": 0.94,
    "excited": 1.05,
    "focused": 1.0,
    "empathetic": 0.95,
}


def map_segment_for_adapter(seg: DeliverySegment, model_id: str) -> dict[str, Any]:
    """Explicitly translate provider-neutral DeliverySegment to an adapter's actual controls."""
    base_rate = clamp_float(seg.rate, 0.65, 1.45, 1.0)
    intensity = clamp_float(seg.intensity, 0.0, 1.0, 0.35)
    emo = normalize_emotion(seg.emotion)

    if model_id in {"qwen3-tts-0.6b-custom", "qwen3-tts-1.7b-custom"}:
        instruct = _EMOTION_TO_INSTRUCT.get(emo, _EMOTION_TO_INSTRUCT["neutral"])
        if intensity >= 0.7 and emo != "neutral":
            instruct = f"{instruct[:-1]} with strong emphasis."
        elif intensity <= 0.25 and emo != "neutral":
            instruct = f"{instruct[:-1]} with subtle expression."
        return {
            "adapter": model_id,
            "supported": ["emotion_instruct", "pause_after_ms"],
            "ignored": ["rate_native_fallback_via_instruct"],
            "instruct": instruct,
            "speed": round(base_rate, 3),
            "pause_after_ms": seg.pause_after_ms,
        }

    if model_id in {"qwen3-tts-0.6b-base", "moss-tts-nano-100m"}:
        return {
            "adapter": model_id,
            "supported": ["zero_shot_clone", "pause_after_ms"],
            "ignored": ["emotion", "intensity", "rate"],
            "instruct": "",
            "speed": round(base_rate, 3),
            "pause_after_ms": seg.pause_after_ms,
        }

    # Kokoro ONNX & Indic Tiny ONNX: support speed/rate + pause_after_ms silence; modulate speed subtly for calm/excited
    mod = 1.0 + (_EMOTION_SPEED_MOD.get(emo, 1.0) - 1.0) * intensity
    eff_speed = round(clamp_float(base_rate * mod, 0.65, 1.45, 1.0), 3)
    return {
        "adapter": model_id,
        "supported": ["rate", "pause_after_ms"],
        "ignored": ["emotion_numeric_timbre", "intensity_neural_style"] if emo != "neutral" else [],
        "instruct": "",
        "speed": eff_speed,
        "pause_after_ms": seg.pause_after_ms,
    }
