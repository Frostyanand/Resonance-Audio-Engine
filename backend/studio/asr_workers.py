"""Isolated worker adapters for ASR backends (Qwen3-ASR ONNX & Faster-Whisper CTranslate2)."""

from __future__ import annotations

import base64
import gc
import io
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def _decode_chunk_input(payload: dict[str, Any]) -> tuple[np.ndarray, int]:
    """Decode audio chunk either from `audio_path` or `wav_b64` inside isolated worker."""
    audio_path = str(payload.get("audio_path") or "").strip()
    if audio_path:
        samples, sr = sf.read(audio_path, dtype="float32")
    else:
        b64 = str(payload.get("wav_b64") or "").strip()
        if not b64:
            raise ValueError("Worker ASR infer requires 'audio_path' or 'wav_b64'")
        raw = base64.b64decode(b64)
        samples, sr = sf.read(io.BytesIO(raw), dtype="float32")
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32)
    return arr, int(sr)


class Qwen3AsrWorkerAdapter:
    """Isolated sherpa-onnx Qwen3-ASR 0.6B INT8 worker adapter."""

    def __init__(self) -> None:
        self._recognizer: Any = None
        self._model_dir: Path | None = None
        self._num_threads: int = 4
        self._device: str = "cpu"
        self._hotwords: str = ""

    def load(self, model_id: str, local_path: str, device: str, params: dict[str, Any]) -> dict[str, Any]:
        import sherpa_onnx

        t0 = time.perf_counter()
        mdir = Path(local_path)
        self._model_dir = mdir
        self._device = "cpu"
        self._num_threads = int(params.get("num_threads") or min(8, max(2, (os.cpu_count() or 4) // 2)))
        self._hotwords = str(params.get("hotwords") or "")

        conv = mdir / "conv_frontend.onnx"
        enc = mdir / "encoder.int8.onnx"
        dec = mdir / "decoder.int8.onnx"
        tok = mdir / "tokenizer"
        for req in (conv, enc, dec, tok):
            if not req.exists():
                raise FileNotFoundError(f"Missing Qwen3-ASR asset: {req}")

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(conv),
            encoder=str(enc),
            decoder=str(dec),
            tokenizer=str(tok),
            num_threads=self._num_threads,
            sample_rate=16000,
            feature_dim=128,
            decoding_method="greedy_search",
            provider="cpu",
            max_total_len=int(params.get("max_total_len", 512)),
            max_new_tokens=int(params.get("max_new_tokens", 192)),
            hotwords=self._hotwords,
        )
        load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {"loaded": True, "model_id": model_id, "device": self._device, "load_ms": load_ms}

    def unload(self) -> dict[str, Any]:
        self._recognizer = None
        gc.collect()
        return {"unloaded": True}

    def infer(self, payload: dict[str, Any], cancel_event: threading.Event) -> dict[str, Any]:
        if self._recognizer is None:
            raise RuntimeError("Qwen3-ASR worker is not loaded")
        if cancel_event.is_set():
            raise InterruptedError("ASR cancelled before decode")

        samples, sr = _decode_chunk_input(payload)
        t0 = time.perf_counter()
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sr, samples)
        self._recognizer.decode_stream(stream)
        if cancel_event.is_set():
            raise InterruptedError("ASR cancelled")

        infer_s = max(1e-4, time.perf_counter() - t0)
        res = stream.result
        text = str(getattr(res, "text", "") or "").strip()
        lang = str(getattr(res, "lang", "") or "en").strip() or "en"
        dur_s = len(samples) / float(sr) if sr > 0 else 0.0

        words: list[dict[str, Any]] = []
        raw_tokens = getattr(res, "tokens", None) or []
        raw_ts = getattr(res, "timestamps", None) or []
        if raw_tokens and raw_ts and len(raw_tokens) == len(raw_ts):
            for tok, ts in zip(raw_tokens, raw_ts):
                words.append(
                    {
                        "word": str(tok).strip(),
                        "start_s": round(float(ts), 3),
                        "end_s": round(float(ts) + 0.05, 3),
                        "probability": 1.0,
                    }
                )

        return {
            "text": text,
            "language": lang,
            "duration_s": round(dur_s, 3),
            "infer_ms": round(infer_s * 1000.0, 2),
            "rtf": round(infer_s / dur_s, 4) if dur_s > 0 else 0.0,
            "words": words,
            "segments": (
                [
                    {
                        "start_s": 0.0,
                        "end_s": round(dur_s, 3),
                        "text": text,
                        "confidence": 1.0,
                        "words": words,
                    }
                ]
                if text
                else []
            ),
            "device": self._device,
        }

    def cancel(self) -> None:
        return


class FasterWhisperWorkerAdapter:
    """Isolated CTranslate2 Faster-Whisper worker adapter with cuDNN8 preloading."""

    def __init__(self) -> None:
        self._model: Any = None
        self._device: str = "cpu"
        self._compute_type: str = "int8"

    def load(self, model_id: str, local_path: str, device: str, params: dict[str, Any]) -> dict[str, Any]:
        from core.cudnn8 import ctranslate2_cudnn_status, preload
        from faster_whisper import WhisperModel

        t0 = time.perf_counter()
        requested = (device or "auto").lower()
        target_dev = "cpu"
        compute_type = "int8"

        if requested in {"auto", "cuda"}:
            preload()
            cudnn_ok, _ = ctranslate2_cudnn_status()
            if cudnn_ok:
                try:
                    import torch

                    if torch.cuda.is_available():
                        target_dev = "cuda"
                        compute_type = str(params.get("compute_type") or "int8_float16")
                except Exception:
                    target_dev = "cpu"

        self._device = target_dev
        self._compute_type = compute_type
        self._model = WhisperModel(
            local_path,
            device=target_dev,
            compute_type=compute_type,
            cpu_threads=int(params.get("num_threads", 4)),
            local_files_only=True,
        )
        load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "loaded": True,
            "model_id": model_id,
            "device": self._device,
            "compute_type": self._compute_type,
            "load_ms": load_ms,
        }

    def unload(self) -> dict[str, Any]:
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception:
            pass
        return {"unloaded": True}

    def infer(self, payload: dict[str, Any], cancel_event: threading.Event) -> dict[str, Any]:
        if self._model is None:
            raise RuntimeError("Faster-Whisper worker is not loaded")
        if cancel_event.is_set():
            raise InterruptedError("ASR cancelled before decode")

        samples, sr = _decode_chunk_input(payload)
        if sr != 16000:
            raise ValueError(f"FasterWhisperWorkerAdapter expects 16 kHz input, got {sr}")

        t0 = time.perf_counter()
        lang_hint = str(payload.get("language") or "").strip() or None
        hotwords = str(payload.get("hotwords") or "").strip() or None
        initial_prompt = str(payload.get("initial_prompt") or "").strip() or None
        beam_size = int(payload.get("beam_size", 5))

        segs_iter, info = self._model.transcribe(
            samples,
            language=lang_hint,
            beam_size=beam_size,
            word_timestamps=bool(payload.get("word_timestamps", True)),
            vad_filter=False,
            hotwords=hotwords,
            initial_prompt=initial_prompt,
        )

        segments_out: list[dict[str, Any]] = []
        full_texts: list[str] = []
        all_words: list[dict[str, Any]] = []

        for seg in segs_iter:
            if cancel_event.is_set():
                raise InterruptedError("ASR cancelled during segment decoding")
            txt = str(seg.text or "").strip()
            seg_words: list[dict[str, Any]] = []
            for w in getattr(seg, "words", None) or []:
                wd = {
                    "word": str(w.word).strip(),
                    "start_s": round(float(w.start), 3),
                    "end_s": round(float(w.end), 3),
                    "probability": round(float(getattr(w, "probability", 1.0)), 4),
                }
                seg_words.append(wd)
                all_words.append(wd)
            if txt:
                full_texts.append(txt)
                conf = float(np.exp(getattr(seg, "avg_logprob", -0.2)))
                segments_out.append(
                    {
                        "start_s": round(float(seg.start), 3),
                        "end_s": round(float(seg.end), 3),
                        "text": txt,
                        "confidence": round(min(1.0, max(0.0, conf)), 4),
                        "words": seg_words,
                    }
                )

        infer_s = max(1e-4, time.perf_counter() - t0)
        dur_s = len(samples) / float(sr) if sr > 0 else 0.0
        return {
            "text": " ".join(full_texts).strip(),
            "language": str(getattr(info, "language", "en") or "en"),
            "language_probability": round(float(getattr(info, "language_probability", 1.0)), 4),
            "duration_s": round(dur_s, 3),
            "infer_ms": round(infer_s * 1000.0, 2),
            "rtf": round(infer_s / dur_s, 4) if dur_s > 0 else 0.0,
            "words": all_words,
            "segments": segments_out,
            "device": self._device,
        }

    def cancel(self) -> None:
        return
