"""Audio normalization (16 kHz mono float32) and Silero VAD v5 speech segmentation."""

from __future__ import annotations

import hashlib
import io
import math
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sherpa_onnx
import soundfile as sf
from scipy.signal import resample_poly

from .cache import StudioCacheManager, build_cache_key
from .errors import StudioError

TARGET_SAMPLE_RATE = 16000
SILERO_WINDOW_SAMPLES = 512  # 32 ms at 16 kHz


@dataclass(frozen=True)
class SpeechSegment:
    """Contiguous detected speech segment in 16 kHz mono float32 PCM."""

    index: int
    start_s: float
    end_s: float
    duration_s: float
    samples: np.ndarray


def _find_ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass
    import shutil

    found = shutil.which("ffmpeg")
    return found or ""


def load_normalized_audio_16k(
    audio_path: Path,
    *,
    cache: StudioCacheManager | None = None,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Decode any audio/video file to canonical 16 kHz mono float32 PCM (`[-1, 1]`)."""
    src = audio_path.resolve()
    if not src.is_file():
        raise StudioError(
            f"Audio file not found: {src}",
            error_code="audio_not_found",
            stage="audio_normalize",
            retryable=False,
            status_code=404,
        )

    stat = src.stat()
    cache_key = build_cache_key("norm16k", str(src), stat.st_size, stat.st_mtime_ns)
    if cache is not None:
        hit = cache.get("normalized_audio", cache_key)
        if hit is not None:
            pcm, sr = sf.read(str(hit.file_path), dtype="float32")
            if sr == TARGET_SAMPLE_RATE:
                return np.asarray(pcm, dtype=np.float32), TARGET_SAMPLE_RATE, {
                    "cache_hit": True,
                    "source": str(src),
                    "duration_s": round(len(pcm) / TARGET_SAMPLE_RATE, 3),
                }

    samples: np.ndarray
    sr: int
    try:
        raw_audio, sr = sf.read(str(src), dtype="float32")
        samples = np.asarray(raw_audio, dtype=np.float32)
        if samples.ndim > 1:
            samples = samples.mean(axis=1).astype(np.float32)
        if sr != TARGET_SAMPLE_RATE and len(samples) > 0:
            g = math.gcd(int(sr), TARGET_SAMPLE_RATE)
            up = TARGET_SAMPLE_RATE // g
            down = int(sr) // g
            samples = resample_poly(samples, up, down).astype(np.float32)
            sr = TARGET_SAMPLE_RATE
    except Exception:
        # Container unsupported by libsndfile (e.g. MP4/M4A/AAC/MKV): decode via ffmpeg
        ffmpeg_exe = _find_ffmpeg_exe()
        if not ffmpeg_exe:
            raise StudioError(
                f"Cannot decode '{src.name}': ffmpeg binary unavailable",
                error_code="ffmpeg_unavailable",
                stage="audio_normalize",
                retryable=False,
                status_code=500,
            )
        with tempfile.TemporaryDirectory(prefix="studio_norm_") as tmp:
            out_wav = Path(tmp) / "norm16k.wav"
            proc = subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-i",
                    str(src),
                    "-ac",
                    "1",
                    "-ar",
                    str(TARGET_SAMPLE_RATE),
                    "-c:a",
                    "pcm_f32le",
                    str(out_wav),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0 or not out_wav.is_file():
                raise StudioError(
                    f"ffmpeg failed decoding '{src.name}': {proc.stderr[-300:]}",
                    error_code="audio_decode_failed",
                    stage="audio_normalize",
                    retryable=False,
                    status_code=422,
                )
            raw_audio, sr = sf.read(str(out_wav), dtype="float32")
            samples = np.asarray(raw_audio, dtype=np.float32)
            if samples.ndim > 1:
                samples = samples.mean(axis=1).astype(np.float32)

    samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
    peak = float(np.max(np.abs(samples))) if len(samples) > 0 else 0.0
    if peak > 1.0:
        samples = (samples / peak).astype(np.float32)

    if cache is not None and len(samples) > 0:
        buf = io.BytesIO()
        sf.write(buf, samples, TARGET_SAMPLE_RATE, format="WAV", subtype="FLOAT")
        cache.put_bytes(
            "normalized_audio",
            cache_key,
            buf.getvalue(),
            ext=".wav",
            metadata={"source": str(src), "duration_s": round(len(samples) / TARGET_SAMPLE_RATE, 3)},
        )

    return samples, TARGET_SAMPLE_RATE, {
        "cache_hit": False,
        "source": str(src),
        "duration_s": round(len(samples) / TARGET_SAMPLE_RATE, 3),
    }


def wav_bytes_sha256(samples: np.ndarray) -> str:
    """Stable digest of normalized float32 sample array."""
    return hashlib.sha256(np.asarray(samples, dtype=np.float32).tobytes()).hexdigest()


class SileroVadSegmenter:
    """Silero VAD v5 ONNX wrapper supporting offline chunk segmentation and streaming frames."""

    def __init__(
        self,
        onnx_path: Path,
        *,
        threshold: float = 0.45,
        min_silence_duration: float = 0.35,
        min_speech_duration: float = 0.20,
        max_speech_duration: float = 28.0,
    ) -> None:
        if not onnx_path.is_file():
            raise StudioError(
                f"Silero VAD ONNX file missing at: {onnx_path}",
                error_code="vad_model_missing",
                stage="vad",
                retryable=False,
                status_code=500,
            )
        self.onnx_path = onnx_path
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(onnx_path)
        cfg.silero_vad.threshold = float(threshold)
        cfg.silero_vad.min_silence_duration = float(min_silence_duration)
        cfg.silero_vad.min_speech_duration = float(min_speech_duration)
        cfg.silero_vad.max_speech_duration = float(max_speech_duration)
        cfg.silero_vad.window_size = SILERO_WINDOW_SAMPLES
        cfg.sample_rate = TARGET_SAMPLE_RATE
        cfg.num_threads = 1
        cfg.provider = "cpu"
        self._cfg = cfg
        self._det_lock = threading.Lock()
        self._cached_detector: sherpa_onnx.VoiceActivityDetector | None = None

    def create_detector(self, buffer_seconds: float = 60.0) -> sherpa_onnx.VoiceActivityDetector:
        """Create an independent streaming `VoiceActivityDetector` instance."""
        return sherpa_onnx.VoiceActivityDetector(self._cfg, buffer_size_in_seconds=buffer_seconds)

    def clear_cache(self) -> None:
        """Release cached C++ VoiceActivityDetector instance and its OS handles."""
        with self._det_lock:
            self._cached_detector = None

    def segment(
        self,
        samples: np.ndarray,
        *,
        merge_gap_s: float = 0.4,
        max_chunk_s: float = 28.0,
        padding_s: float = 0.12,
    ) -> list[SpeechSegment]:
        """Detect speech segments on 16 kHz mono float32 waveform."""
        if len(samples) == 0:
            return []

        audio = np.asarray(samples, dtype=np.float32)
        needed_buf = max(60.0, len(audio) / TARGET_SAMPLE_RATE + 10.0)
        ephemeral = needed_buf > 60.0
        raw_spans: list[tuple[float, float]] = []
        if ephemeral:
            det = self.create_detector(buffer_seconds=needed_buf)
            try:
                n = len(audio)
                pos = 0
                while pos < n:
                    frame = audio[pos : pos + SILERO_WINDOW_SAMPLES]
                    if len(frame) < SILERO_WINDOW_SAMPLES:
                        frame = np.pad(frame, (0, SILERO_WINDOW_SAMPLES - len(frame)))
                    det.accept_waveform(frame)
                    pos += SILERO_WINDOW_SAMPLES
                det.flush()
                while not det.empty():
                    seg = det.front
                    start_s = max(0.0, float(seg.start) / float(TARGET_SAMPLE_RATE) - padding_s)
                    dur_s = float(len(seg.samples)) / float(TARGET_SAMPLE_RATE)
                    end_s = min(len(audio) / float(TARGET_SAMPLE_RATE), float(seg.start) / float(TARGET_SAMPLE_RATE) + dur_s + padding_s)
                    det.pop()
                    if end_s > start_s:
                        raw_spans.append((start_s, end_s))
            finally:
                del det
        else:
            with self._det_lock:
                if self._cached_detector is None:
                    self._cached_detector = self.create_detector(buffer_seconds=60.0)
                else:
                    self._cached_detector.reset()
                det = self._cached_detector
                n = len(audio)
                pos = 0
                while pos < n:
                    frame = audio[pos : pos + SILERO_WINDOW_SAMPLES]
                    if len(frame) < SILERO_WINDOW_SAMPLES:
                        frame = np.pad(frame, (0, SILERO_WINDOW_SAMPLES - len(frame)))
                    det.accept_waveform(frame)
                    pos += SILERO_WINDOW_SAMPLES
                det.flush()
                while not det.empty():
                    seg = det.front
                    start_s = max(0.0, float(seg.start) / float(TARGET_SAMPLE_RATE) - padding_s)
                    dur_s = float(len(seg.samples)) / float(TARGET_SAMPLE_RATE)
                    end_s = min(len(audio) / float(TARGET_SAMPLE_RATE), float(seg.start) / float(TARGET_SAMPLE_RATE) + dur_s + padding_s)
                    det.pop()
                    if end_s > start_s:
                        raw_spans.append((start_s, end_s))
                det.reset()

        if not raw_spans:
            return []

        # Merge nearby spans up to max_chunk_s
        merged: list[tuple[float, float]] = [raw_spans[0]]
        for st, en in raw_spans[1:]:
            prev_st, prev_en = merged[-1]
            if (st - prev_en) <= merge_gap_s and (en - prev_st) <= max_chunk_s:
                merged[-1] = (prev_st, max(prev_en, en))
            else:
                merged.append((st, en))

        segments: list[SpeechSegment] = []
        for idx, (st, en) in enumerate(merged):
            s_idx = max(0, int(round(st * TARGET_SAMPLE_RATE)))
            e_idx = min(len(audio), int(round(en * TARGET_SAMPLE_RATE)))
            chunk = audio[s_idx:e_idx]
            if len(chunk) > 0:
                segments.append(
                    SpeechSegment(
                        index=idx,
                        start_s=round(s_idx / TARGET_SAMPLE_RATE, 3),
                        end_s=round(e_idx / TARGET_SAMPLE_RATE, 3),
                        duration_s=round((e_idx - s_idx) / TARGET_SAMPLE_RATE, 3),
                        samples=chunk,
                    )
                )
        return segments
