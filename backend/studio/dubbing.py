"""Dubbing & chapterized longform narration pipeline backed by Core, diarization, TTS & DSP."""

from __future__ import annotations

import json
import math
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .artifacts import ArtifactStore
from .cache import StudioCacheManager
from .diarization import MeetingDiarizationService
from .dsp import StudioDspService, _time_stretch_ffmpeg
from .errors import StudioError
from .paths import StudioPaths
from .resource_adapter import CoreResourceAdapter, LeaseRequest
from .subtitles import segments_to_srt, segments_to_vtt
from .tts import SpeechSynthesizer
from .vad import _find_ffmpeg_exe
from .voice_profiles import VoiceProfileRegistry

_DEFAULT_CAST_ROTATION = (
    "jarvis_warm_en",
    "jarvis_calm_en",
    "jarvis_indian_en",
    "jarvis_british_en",
)
_VIDEO_EXTS = frozenset({".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"})
DSP_TARGET_SR = 24000


def _resample(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32)
    if src_sr == dst_sr or len(arr) == 0:
        return arr
    g = math.gcd(int(src_sr), int(dst_sr))
    return resample_poly(arr, int(dst_sr) // g, int(src_sr) // g).astype(np.float32)


def _apply_glossary(text: str, glossary: dict[str, str] | None) -> str:
    """Apply case-insensitive whole-word glossary substitutions cleanly without mangling substrings."""
    out = str(text or "")
    if not glossary:
        return out
    for src_term, dst_term in sorted(glossary.items(), key=lambda kv: -len(kv[0])):
        clean_src = str(src_term or "").strip()
        if not clean_src:
            continue
        pat = re.compile(rf"\b{re.escape(clean_src)}\b", re.IGNORECASE)
        out = pat.sub(str(dst_term), out)
    return out


def _fit_audio_to_slot(
    pcm: np.ndarray,
    sr: int,
    target_duration_s: float,
    *,
    tolerance_pct: float = 0.08,
    min_ratio: float = 0.72,
    max_ratio: float = 1.38,
) -> tuple[np.ndarray, float]:
    """Time-stretch speech via ffmpeg `atempo` when outside slot tolerance so dialogue aligns with timing cues."""
    if len(pcm) == 0 or target_duration_s <= 0.15:
        return pcm, 1.0
    cur_dur = len(pcm) / float(sr)
    if abs(cur_dur - target_duration_s) / target_duration_s <= tolerance_pct:
        return pcm, 1.0
    ratio = max(min_ratio, min(max_ratio, cur_dur / target_duration_s))
    if abs(ratio - 1.0) < 0.02:
        return pcm, 1.0
    stretched = _time_stretch_ffmpeg(pcm[None, :], sr, ratio)
    return stretched[0].astype(np.float32), round(ratio, 3)


def _duck_bed_and_mix(
    dialogue: np.ndarray,
    bed: np.ndarray | None,
    active_intervals: list[tuple[int, int]],
    sr: int,
    *,
    duck_gain: float = 0.35,
) -> np.ndarray:
    """Apply smooth attack/release ducking to background bed only where dialogue speaks, then sum."""
    if bed is None or len(bed) == 0:
        return np.clip(dialogue, -0.99, 0.99).astype(np.float32)

    n = max(len(dialogue), len(bed))
    dlg = np.pad(dialogue, (0, n - len(dialogue)))
    bg = np.pad(bed, (0, n - len(bed)))

    gain_env = np.ones(n, dtype=np.float32)
    ramp = max(1, int(0.06 * sr))  # 60 ms smooth transition avoids pumping
    for s0, s1 in active_intervals:
        lo = max(0, s0)
        hi = min(n, s1)
        if hi <= lo:
            continue
        gain_env[lo:hi] = np.minimum(gain_env[lo:hi], duck_gain)
        att_lo = max(0, lo - ramp)
        if lo > att_lo:
            att = np.linspace(1.0, duck_gain, lo - att_lo, dtype=np.float32)
            gain_env[att_lo:lo] = np.minimum(gain_env[att_lo:lo], att)
        rel_hi = min(n, hi + ramp)
        if rel_hi > hi:
            rel = np.linspace(duck_gain, 1.0, rel_hi - hi, dtype=np.float32)
            gain_env[hi:rel_hi] = np.minimum(gain_env[hi:rel_hi], rel)

    return np.clip(dlg + bg * gain_env, -0.99, 0.99).astype(np.float32)


class DubbingAndLongformService:
    """Orchestrates end-to-end media dubbing and chapterized longform narration."""

    def __init__(
        self,
        paths: StudioPaths,
        artifacts: ArtifactStore,
        cache: StudioCacheManager,
        diarization: MeetingDiarizationService,
        tts: SpeechSynthesizer,
        voices: VoiceProfileRegistry,
        dsp: StudioDspService,
        resources: CoreResourceAdapter,
    ) -> None:
        self.paths = paths
        self.artifacts = artifacts
        self.cache = cache
        self.diarization = diarization
        self.tts = tts
        self.voices = voices
        self.dsp = dsp
        self.resources = resources

    def _resolve_input(self, artifact_id: str, media_path: str) -> tuple[Path, str]:
        if artifact_id:
            art = self.artifacts.get_artifact(artifact_id)
            if art is None:
                raise StudioError(
                    f"Source artifact not found: {artifact_id}",
                    error_code="artifact_not_found",
                    stage="dubbing",
                    status_code=404,
                )
            return Path(art["file_path"]), artifact_id
        if media_path:
            p = Path(media_path).expanduser().resolve()
            if not p.is_file():
                raise StudioError(
                    f"Media file not found: {p}",
                    error_code="media_not_found",
                    stage="dubbing",
                    status_code=404,
                )
            return p, ""
        raise StudioError(
            "Provide either `artifact_id` or `media_path` for dubbing",
            error_code="invalid_request",
            stage="dubbing",
            status_code=400,
        )

    def _extract_audio_from_media(self, src_path: Path, work_dir: Path) -> tuple[Path, bool]:
        """Extract canonical WAV via ffmpeg if container is video or compressed; return `(wav_path, has_video)`."""
        is_video = src_path.suffix.lower() in _VIDEO_EXTS
        ffmpeg = _find_ffmpeg_exe()
        if not is_video:
            try:
                sf.info(str(src_path))
                return src_path, False
            except Exception:
                pass
        if not ffmpeg:
            raise StudioError(
                "ffmpeg binary required to extract or mux media container audio",
                error_code="ffmpeg_unavailable",
                stage="dubbing_extract",
                status_code=500,
            )
        ext_wav = work_dir / f"{src_path.stem}_extracted.wav"
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(src_path),
            "-vn",
            "-acodec",
            "pcm_f32le",
            "-ar",
            str(DSP_TARGET_SR),
            "-ac",
            "2",
            str(ext_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0 or not ext_wav.is_file():
            raise StudioError(
                f"Failed to extract audio from media: {proc.stderr.strip()}",
                error_code="media_extract_failed",
                stage="dubbing_extract",
                status_code=422,
            )
        return ext_wav, is_video

    def _mux_video_with_dubbed_audio(self, src_video: Path, dubbed_wav: Path, out_mp4: Path) -> Path:
        ffmpeg = _find_ffmpeg_exe()
        if not ffmpeg:
            raise StudioError("ffmpeg binary unavailable for video muxing", error_code="ffmpeg_unavailable", stage="dubbing_mux", status_code=500)
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(src_video),
            "-i",
            str(dubbed_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(out_mp4),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0 or not out_mp4.is_file():
            raise StudioError(
                f"Failed to mux dubbed audio with video: {proc.stderr.strip()}",
                error_code="video_mux_failed",
                stage="dubbing_mux",
                status_code=500,
            )
        return out_mp4

    def dub_media(
        self,
        *,
        artifact_id: str = "",
        media_path: str = "",
        target_language: str = "en",
        asr_model_id: str = "auto",
        num_speakers: int | None = None,
        voice_cast: dict[str, str] | None = None,
        glossary: dict[str, str] | None = None,
        translation_overrides: list[str] | None = None,
        background_bed_path: str = "",
        separate_bed: bool = False,
        duck_gain: float = 0.32,
        timing_fit: bool = True,
        job_id: str = "",
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Execute end-to-end media dubbing with speaker casting, timing fit, ducked bed mix & muxing."""
        t0 = time.perf_counter()
        src_path, src_art_id = self._resolve_input(artifact_id, media_path)
        dub_id = f"dub-{uuid.uuid4().hex[:12]}"
        out_dir = self.paths.artifacts_dir / "dubbing" / dub_id
        out_dir.mkdir(parents=True, exist_ok=True)

        req = LeaseRequest(
            task_type="dubbing",
            engine="gpu-slot",
            model="studio/dubbing-pipeline",
            vram_est_mb=0,
            ram_est_mb=256,
        )
        with self.resources.acquire_context(req, wait_timeout_sec=10.0, cancel_event=cancel_event):
            extracted_wav, has_video = self._extract_audio_from_media(src_path, out_dir)

            # 1. Optional source stem separation or explicit background bed loading
            bed_pcm: np.ndarray | None = None
            bed_source = "none"
            if background_bed_path:
                bp = Path(background_bed_path).expanduser().resolve()
                if not bp.is_file():
                    raise StudioError(f"Background bed not found: {bp}", error_code="bed_not_found", stage="dubbing", status_code=404)
                raw_bed, bed_sr = sf.read(str(bp), dtype="float32")
                bed_pcm = _resample(raw_bed, int(bed_sr), DSP_TARGET_SR)
                bed_source = "external_bed"
            elif separate_bed:
                sep = self.dsp.separate_stems(audio_path=str(extracted_wav), device="cpu", job_id=job_id, cancel_event=cancel_event)
                inst_path = sep["stems"].get("instrumental")
                if inst_path and Path(inst_path).is_file():
                    raw_bed, bed_sr = sf.read(inst_path, dtype="float32")
                    bed_pcm = _resample(raw_bed, int(bed_sr), DSP_TARGET_SR)
                    bed_source = "demucs_instrumental"

            # 2. Diarize + transcribe source audio
            diar = self.diarization.diarize(
                audio_path=str(extracted_wav),
                asr_model_id=asr_model_id,
                num_speakers=num_speakers,
                export_formats=["json"],
                job_id=job_id,
                cancel_event=cancel_event,
            )
            src_segs: list[dict[str, Any]] = list(diar.get("segments") or [])
            if not src_segs:
                raise StudioError("No audible speech detected to dub", error_code="no_speech_detected", stage="dubbing", status_code=422)

            src_info = sf.info(str(extracted_wav))
            total_dur_s = max(float(diar.get("duration_s", 0.0)), float(src_info.duration))
            total_samples = max(1, int(round(total_dur_s * DSP_TARGET_SR)))
            dialogue_track = np.zeros(total_samples, dtype=np.float32)

            cast_map = dict(voice_cast or {})
            speaker_order: dict[str, str] = {}
            for seg in src_segs:
                spk = str(seg.get("speaker") or "Speaker 1")
                if spk not in speaker_order:
                    assigned = cast_map.get(spk) or _DEFAULT_CAST_ROTATION[len(speaker_order) % len(_DEFAULT_CAST_ROTATION)]
                    self.voices.resolve_voice(assigned, context="dubbing")
                    speaker_order[spk] = assigned

            overrides = list(translation_overrides or [])
            dub_segments: list[dict[str, Any]] = []
            active_intervals: list[tuple[int, int]] = []
            cursor_samples = 0

            for idx, seg in enumerate(src_segs):
                if cancel_event is not None and cancel_event.is_set():
                    raise StudioError("Dubbing cancelled during segment synthesis", error_code="cancelled", stage="dubbing", status_code=499)

                orig_text = str(seg.get("text") or "").strip()
                target_text = overrides[idx].strip() if idx < len(overrides) and overrides[idx].strip() else orig_text
                target_text = _apply_glossary(target_text, glossary)
                if not target_text:
                    continue

                spk = str(seg.get("speaker") or "Speaker 1")
                cast_voice = speaker_order[spk]
                st_s = max(0.0, float(seg.get("start_s", 0.0)))
                en_s = max(st_s + 0.3, float(seg.get("end_s", st_s + 1.5)))
                slot_dur_s = en_s - st_s

                tts_res = self.tts.synthesize(
                    target_text,
                    voice_id=cast_voice,
                    language=target_language,
                    context="dubbing",
                    job_id=job_id,
                )
                wav_p = str(tts_res.get("audio_path") or "")
                clip_raw, clip_sr = sf.read(wav_p, dtype="float32")
                clip_24k = _resample(clip_raw, int(clip_sr), DSP_TARGET_SR)
                stretch_ratio = 1.0
                if timing_fit:
                    clip_24k, stretch_ratio = _fit_audio_to_slot(clip_24k, DSP_TARGET_SR, slot_dur_s)

                place_start = max(cursor_samples, int(round(st_s * DSP_TARGET_SR)))
                place_end = place_start + len(clip_24k)
                if place_end > len(dialogue_track):
                    dialogue_track = np.pad(dialogue_track, (0, place_end - len(dialogue_track)))
                dialogue_track[place_start:place_end] += clip_24k
                active_intervals.append((place_start, place_end))
                cursor_samples = place_end + int(0.04 * DSP_TARGET_SR)

                dub_segments.append(
                    {
                        "id": idx + 1,
                        "start_s": round(place_start / float(DSP_TARGET_SR), 3),
                        "end_s": round(place_end / float(DSP_TARGET_SR), 3),
                        "source_start_s": round(st_s, 3),
                        "source_end_s": round(en_s, 3),
                        "speaker": spk,
                        "voice_id": cast_voice,
                        "source_text": orig_text,
                        "text": target_text,
                        "stretch_ratio": stretch_ratio,
                    }
                )

            mixed = _duck_bed_and_mix(dialogue_track, bed_pcm, active_intervals, DSP_TARGET_SR, duck_gain=duck_gain)
            raw_mix_wav = out_dir / f"{src_path.stem}_dub_raw.wav"
            sf.write(str(raw_mix_wav), mixed, DSP_TARGET_SR, subtype="FLOAT")

            dsp_res = self.dsp.process_audio(audio_path=str(raw_mix_wav), profile="dubbing", job_id=job_id)
            master_wav = Path(dsp_res["output_path"])
            art_audio = self.artifacts.register_file(
                master_wav,
                kind="dubbed_audio",
                media_type="audio/wav",
                parent_ids=[src_art_id] if src_art_id else [],
                job_id=job_id,
                task="dub",
                parameters={"dub_id": dub_id, "target_language": target_language, "voice_cast": speaker_order, "bed_source": bed_source},
                synthetic=True,
            )
            uris = [art_audio["uri"]]
            exports: dict[str, str] = {"audio": art_audio["uri"]}

            muxed_video_path = ""
            if has_video:
                out_mp4 = out_dir / f"{src_path.stem}_dubbed.mp4"
                self._mux_video_with_dubbed_audio(src_path, master_wav, out_mp4)
                muxed_video_path = str(out_mp4)
                art_vid = self.artifacts.register_file(
                    out_mp4,
                    kind="dubbed_video",
                    media_type="video/mp4",
                    parent_ids=[art_audio["artifact_id"]],
                    job_id=job_id,
                    task="dub",
                    synthetic=True,
                )
                uris.append(art_vid["uri"])
                exports["video"] = art_vid["uri"]

            for fmt_key, ext, mime, content in (
                ("srt", ".srt", "application/x-subrip", segments_to_srt(dub_segments, include_speaker=True)),
                ("vtt", ".vtt", "text/vtt", segments_to_vtt(dub_segments, include_speaker=True)),
            ):
                sp = out_dir / f"{src_path.stem}_dubbed{ext}"
                sp.write_text(content, encoding="utf-8")
                s_art = self.artifacts.register_file(
                    sp,
                    kind=f"dubbed_{fmt_key}",
                    media_type=mime,
                    parent_ids=[art_audio["artifact_id"]],
                    job_id=job_id,
                    task="dub",
                )
                uris.append(s_art["uri"])
                exports[fmt_key] = s_art["uri"]

            return {
                "ok": True,
                "dub_id": dub_id,
                "source_path": str(src_path),
                "has_video": has_video,
                "target_language": target_language,
                "bed_source": bed_source,
                "voice_cast": speaker_order,
                "segments": dub_segments,
                "elapsed_s": round(max(1e-4, time.perf_counter() - t0), 3),
                "audio_path": str(master_wav),
                "video_path": muxed_video_path,
                "exports": exports,
                "artifact_uris": uris,
                "qc": dsp_res["output_qc"],
            }

    def render_longform(
        self,
        script_text: str,
        *,
        default_voice: str = "jarvis_warm_en",
        voice_map: dict[str, str] | None = None,
        chapter_pause_ms: int = 650,
        export_m4b: bool = False,
        job_id: str = "",
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Parse and render chapterized audiobook / longform narration cleanly via VoiceStudio's `parse_audiobook_script`."""
        from services.audiobook import parse_audiobook_script

        clean_script = (script_text or "").strip()
        if not clean_script:
            raise StudioError("Longform script cannot be empty", error_code="empty_script", stage="longform", status_code=400)

        plan = parse_audiobook_script(clean_script, default_voice=default_voice)
        if not plan.chapters:
            raise StudioError("No chapters parsed from script", error_code="no_chapters", stage="longform", status_code=400)

        vmap = dict(voice_map or {})
        render_id = f"book-{uuid.uuid4().hex[:12]}"
        out_dir = self.paths.artifacts_dir / "longform" / render_id
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        req = LeaseRequest(
            task_type="audiobook",
            engine="gpu-slot",
            model="studio/longform-narrator",
            vram_est_mb=0,
            ram_est_mb=256,
        )
        with self.resources.acquire_context(req, wait_timeout_sec=10.0, cancel_event=cancel_event):
            all_pcm: list[np.ndarray] = []
            chapters_meta: list[dict[str, Any]] = []
            subtitle_segs: list[dict[str, Any]] = []
            cursor_s = 0.0

            for ch_idx, chap in enumerate(plan.chapters):
                ch_start_s = cursor_s
                ch_chunks: list[np.ndarray] = []
                for span in chap.spans:
                    if cancel_event is not None and cancel_event.is_set():
                        raise StudioError("Cancelled longform narration", error_code="cancelled", stage="longform", status_code=499)
                    txt = (span.text or "").strip()
                    if not txt:
                        continue
                    vid = vmap.get(span.voice_id or "", span.voice_id or "") or default_voice
                    rate = float(span.speed) if span.speed else 1.0
                    tts_out = self.tts.synthesize(
                        txt,
                        voice_id=vid,
                        rate=rate,
                        emotion=span.emotion or "auto",
                        context="audiobook",
                        job_id=job_id,
                    )
                    pcm_span, span_sr = sf.read(str(tts_out["audio_path"]), dtype="float32")
                    pcm_24k = _resample(pcm_span, int(span_sr), DSP_TARGET_SR)
                    dur_s = len(pcm_24k) / float(DSP_TARGET_SR)
                    subtitle_segs.append(
                        {
                            "id": len(subtitle_segs) + 1,
                            "start_s": round(cursor_s, 3),
                            "end_s": round(cursor_s + dur_s, 3),
                            "speaker": f"{chap.title} ({vid})",
                            "text": txt,
                        }
                    )
                    ch_chunks.append(pcm_24k)
                    cursor_s += dur_s
                    if span.pause_ms_after > 0:
                        sil = np.zeros(int((span.pause_ms_after / 1000.0) * DSP_TARGET_SR), dtype=np.float32)
                        ch_chunks.append(sil)
                        cursor_s += len(sil) / float(DSP_TARGET_SR)

                if ch_idx < len(plan.chapters) - 1 and chapter_pause_ms > 0:
                    ch_gap = np.zeros(int((chapter_pause_ms / 1000.0) * DSP_TARGET_SR), dtype=np.float32)
                    ch_chunks.append(ch_gap)
                    cursor_s += len(ch_gap) / float(DSP_TARGET_SR)

                if ch_chunks:
                    ch_wav_data = np.concatenate(ch_chunks)
                    ch_wav_path = out_dir / f"chapter_{ch_idx + 1:02d}.wav"
                    sf.write(str(ch_wav_path), ch_wav_data, DSP_TARGET_SR, subtype="FLOAT")
                    all_pcm.append(ch_wav_data)
                    chapters_meta.append(
                        {
                            "chapter_index": ch_idx + 1,
                            "title": chap.title,
                            "start_s": round(ch_start_s, 3),
                            "end_s": round(cursor_s, 3),
                            "wav_path": str(ch_wav_path),
                        }
                    )

            combined = np.concatenate(all_pcm) if all_pcm else np.zeros(DSP_TARGET_SR // 4, dtype=np.float32)
            raw_book_wav = out_dir / "audiobook_raw.wav"
            sf.write(str(raw_book_wav), combined, DSP_TARGET_SR, subtype="FLOAT")
            dsp_res = self.dsp.process_audio(audio_path=str(raw_book_wav), profile="narration", job_id=job_id)
            master_wav = Path(dsp_res["output_path"])

            art_audio = self.artifacts.register_file(
                master_wav,
                kind="longform_audio",
                media_type="audio/wav",
                job_id=job_id,
                task="longform",
                parameters={"render_id": render_id, "chapter_count": len(chapters_meta)},
                synthetic=True,
            )
            uris = [art_audio["uri"]]
            exports: dict[str, str] = {"audio": art_audio["uri"]}

            m4b_path = ""
            if export_m4b:
                ffmpeg = _find_ffmpeg_exe()
                if ffmpeg:
                    meta_lines = [";FFMETADATA1", "title=Audio Studio Longform Narration"]
                    for ch in chapters_meta:
                        st_ms = int(round(ch["start_s"] * 1000))
                        en_ms = max(st_ms + 1, int(round(ch["end_s"] * 1000)))
                        meta_lines.extend(["[CHAPTER]", "TIMEBASE=1/1000", f"START={st_ms}", f"END={en_ms}", f"title={ch['title']}"])
                    ffmeta_file = out_dir / "chapters.ffmeta"
                    ffmeta_file.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")
                    out_m4b = out_dir / "audiobook.m4b"
                    cmd = [
                        ffmpeg,
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(master_wav),
                        "-i",
                        str(ffmeta_file),
                        "-map_metadata",
                        "1",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "160k",
                        "-f",
                        "mp4",
                        str(out_m4b),
                    ]
                    if subprocess.run(cmd, capture_output=True, text=True, timeout=180).returncode == 0 and out_m4b.is_file():
                        m4b_path = str(out_m4b)
                        art_m4b = self.artifacts.register_file(
                            out_m4b,
                            kind="longform_m4b",
                            media_type="audio/mp4",
                            parent_ids=[art_audio["artifact_id"]],
                            job_id=job_id,
                            task="longform",
                            synthetic=True,
                        )
                        uris.append(art_m4b["uri"])
                        exports["m4b"] = art_m4b["uri"]

            srt_file = out_dir / "audiobook.srt"
            srt_file.write_text(segments_to_srt(subtitle_segs, include_speaker=True), encoding="utf-8")
            srt_art = self.artifacts.register_file(
                srt_file, kind="longform_srt", media_type="application/x-subrip", parent_ids=[art_audio["artifact_id"]], job_id=job_id
            )
            uris.append(srt_art["uri"])
            exports["srt"] = srt_art["uri"]

            return {
                "ok": True,
                "render_id": render_id,
                "chapter_count": len(chapters_meta),
                "chapters": chapters_meta,
                "duration_s": round(cursor_s, 3),
                "elapsed_s": round(max(1e-4, time.perf_counter() - t0), 3),
                "audio_path": str(master_wav),
                "m4b_path": m4b_path,
                "exports": exports,
                "artifact_uris": uris,
                "qc": dsp_res["output_qc"],
            }
