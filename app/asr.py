from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sherpa_onnx
import soundfile as sf
from faster_whisper import WhisperModel

from .config import EnginePaths, load_active_profile
from .storage import AudioStorage, sha256_file


@dataclass
class AsrResult:
    text: str
    language: str
    model_id: str
    latency_ms: float
    duration_s: float
    cache_hit: bool


def resample_to_16k(samples: np.ndarray, orig_sr: int) -> np.ndarray:
    if samples.ndim > 1:
        samples = np.mean(samples, axis=1)
    samples = samples.astype(np.float32, copy=False)
    if orig_sr == 16000:
        return samples
    n_out = max(1, int(round(len(samples) * (16000.0 / float(orig_sr)))))
    x_old = np.linspace(0.0, 1.0, len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


class AsrManager:
    """Thread-safe warm ASR worker manager with hardware-profile defaults & caching."""

    def __init__(self, paths: EnginePaths, storage: AudioStorage) -> None:
        self.paths = paths
        self.storage = storage
        self._lock = threading.Lock()
        self._qwen_cache: dict[str, Any] = {}
        self._fw_cache: dict[str, WhisperModel] = {}

    def default_model_id(self) -> str:
        prof = load_active_profile(self.paths)
        return (prof.get("live_voice") or {}).get("asr_model", "qwen3-asr-0.6b-int8")

    def _get_qwen3(self, model_dir: Path, hotwords: str = "") -> Any:
        key = f"{model_dir}::{hotwords}"
        if key not in self._qwen_cache:
            # Keep only 1 hotwords config cached to avoid extra RAM
            if len(self._qwen_cache) >= 2:
                self._qwen_cache.clear()
            self._qwen_cache[key] = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
                conv_frontend=str(model_dir / "conv_frontend.onnx"),
                encoder=str(model_dir / "encoder.int8.onnx"),
                decoder=str(model_dir / "decoder.int8.onnx"),
                tokenizer=str(model_dir / "tokenizer"),
                num_threads=4,
                provider="cpu",
                hotwords=hotwords or "",
            )
        return self._qwen_cache[key]

    def _get_faster_whisper(self, model_dir: Path, device: str = "cpu") -> WhisperModel:
        key = f"{model_dir}::{device}"
        if key not in self._fw_cache:
            compute_type = "int8" if device == "cpu" else "float16"
            self._fw_cache[key] = WhisperModel(str(model_dir), device=device, compute_type=compute_type, cpu_threads=4)
        return self._fw_cache[key]

    def warmup(self, model_id: str | None = None) -> str:
        mid = model_id or self.default_model_id()
        prof = load_active_profile(self.paths)
        minfo = (prof.get("models") or {}).get(mid) or {}
        mdir = Path(minfo.get("path") or (self.paths.models_audio_root / "asr" / mid))
        with self._lock:
            if "qwen3-asr" in mid and mdir.is_dir():
                self._get_qwen3(mdir)
            elif "faster-whisper" in mid and mdir.is_dir():
                self._get_faster_whisper(mdir)
        return mid

    def transcribe_array(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        *,
        model_id: str | None = None,
        hotwords: str = "",
        language: str = "en",
    ) -> AsrResult:
        mid = model_id or self.default_model_id()
        pcm = resample_to_16k(samples, sample_rate)
        dur_s = round(len(pcm) / 16000.0, 3)

        prof = load_active_profile(self.paths)
        minfo = (prof.get("models") or {}).get(mid) or {}
        mdir = Path(minfo.get("path") or (self.paths.models_audio_root / "asr" / mid))
        if not mdir.is_dir():
            raise FileNotFoundError(f"ASR model directory not found: {mdir}")

        t0 = time.perf_counter()
        with self._lock:
            if "qwen3-asr" in mid:
                rec = self._get_qwen3(mdir, hotwords=hotwords)
                stream = rec.create_stream()
                stream.accept_waveform(16000, pcm)
                rec.decode_stream(stream)
                text = (stream.result.text or "").strip()
                detected_lang = getattr(stream.result, "lang", "") or language
            elif "faster-whisper" in mid:
                fw = self._get_faster_whisper(mdir, device="cpu")
                segs, info = fw.transcribe(
                    pcm,
                    beam_size=1,
                    language=language if language and language != "auto" else None,
                    initial_prompt=hotwords or None,
                    vad_filter=False,
                )
                text = " ".join(s.text.strip() for s in segs).strip()
                detected_lang = getattr(info, "language", language) or language
            else:
                raise ValueError(f"Unsupported ASR model: {mid}")

        lat_ms = round((time.perf_counter() - t0) * 1000, 1)
        return AsrResult(text=text, language=detected_lang, model_id=mid, latency_ms=lat_ms, duration_s=dur_s, cache_hit=False)

    def transcribe_file(
        self,
        wav_path: Path,
        *,
        model_id: str | None = None,
        hotwords: str = "",
        language: str = "en",
        use_cache: bool = True,
    ) -> AsrResult:
        mid = model_id or self.default_model_id()
        file_sha = sha256_file(wav_path)
        hw_sha = hashlib.sha256((hotwords or "").encode("utf-8")).hexdigest()[:12]
        cache_key = f"{file_sha}:{mid}:{language}:{hw_sha}"

        if use_cache:
            hit = self.storage.get_asr_cache(cache_key)
            if hit:
                info = sf.info(str(wav_path))
                return AsrResult(
                    text=hit["text"],
                    language=hit["language"] or language,
                    model_id=mid,
                    latency_ms=0.5,
                    duration_s=round(info.duration, 3),
                    cache_hit=True,
                )

        samples, sr = sf.read(str(wav_path), dtype="float32")
        res = self.transcribe_array(samples, sr, model_id=mid, hotwords=hotwords, language=language)
        if use_cache and res.text:
            self.storage.put_asr_cache(cache_key, mid, res.text, res.language, res.latency_ms)
        return res
