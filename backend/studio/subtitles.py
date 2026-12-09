"""Canonical SRT, WebVTT, and Markdown formatters for transcripts and diarization."""

from __future__ import annotations

from typing import Any


def _fmt_srt_time(seconds: float) -> str:
    ms = max(0, int(round(float(seconds) * 1000)))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"


def _fmt_vtt_time(seconds: float) -> str:
    ms = max(0, int(round(float(seconds) * 1000)))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{milli:03d}"


def segments_to_srt(segments: list[dict[str, Any]], *, include_speaker: bool = True) -> str:
    """Format canonical transcript segments into valid SubRip (`.srt`) text."""
    lines: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        start = _fmt_srt_time(float(seg.get("start_s", 0.0)))
        end = _fmt_srt_time(float(seg.get("end_s", 0.0)))
        text = str(seg.get("text") or "").strip()
        speaker = str(seg.get("speaker") or "").strip()
        if include_speaker and speaker:
            text = f"[{speaker}] {text}" if text else f"[{speaker}]"
        lines.append(f"{idx}\n{start} --> {end}\n{text}\n")
    return "\n".join(lines).strip() + ("\n" if lines else "")


def segments_to_vtt(segments: list[dict[str, Any]], *, include_speaker: bool = True) -> str:
    """Format canonical transcript segments into valid WebVTT (`.vtt`) text."""
    lines: list[str] = ["WEBVTT", ""]
    for seg in segments:
        start = _fmt_vtt_time(float(seg.get("start_s", 0.0)))
        end = _fmt_vtt_time(float(seg.get("end_s", 0.0)))
        text = str(seg.get("text") or "").strip()
        speaker = str(seg.get("speaker") or "").strip()
        if include_speaker and speaker:
            text = f"<v {speaker}>{text}</v>" if text else f"<v {speaker}></v>"
        lines.append(f"{start} --> {end}\n{text}\n")
    return "\n".join(lines).strip() + "\n"


def transcript_to_markdown(transcript: dict[str, Any]) -> str:
    """Render transcript with metadata header and timestamped speaker turns in Markdown."""
    model_id = transcript.get("model_id", "unknown")
    language = transcript.get("language", "unknown")
    duration_s = transcript.get("duration_s", 0.0)
    lines: list[str] = [
        "# Audio Studio Transcript",
        "",
        f"- **Model:** `{model_id}`",
        f"- **Language:** `{language}`",
        f"- **Duration:** `{duration_s}s`",
        "",
        "## Segments",
        "",
    ]
    for seg in transcript.get("segments") or []:
        st = _fmt_vtt_time(float(seg.get("start_s", 0.0)))
        en = _fmt_vtt_time(float(seg.get("end_s", 0.0)))
        spk = str(seg.get("speaker") or "").strip()
        prefix = f"**{spk}** " if spk else ""
        lines.append(f"- `[{st} - {en}]` {prefix}{str(seg.get('text') or '').strip()}")
    lines.append("")
    return "\n".join(lines)
