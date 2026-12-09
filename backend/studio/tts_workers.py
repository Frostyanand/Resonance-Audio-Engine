"""Isolated worker adapters for TTS engines (Kokoro-82M INT8 ONNX, Indic Tiny TTS, OmniVoice, MOSS-TTS-Nano)."""

from __future__ import annotations

import base64
import gc
import importlib
import io
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def _encode_wav_b64(samples: np.ndarray, sample_rate: int) -> str:
    arr = np.asarray(samples, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, arr, int(sample_rate), format="WAV", subtype="FLOAT")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _patch_transformers_ignore_unexpected_keys() -> None:
    """Compat shim for Transformers >=5 when custom remote models declare `_keys_to_ignore_on_load_unexpected` as list."""
    import transformers.modeling_utils as tmu

    fn = getattr(tmu.PreTrainedModel, "_adjust_missing_and_unexpected_keys", None)
    if fn is None or getattr(fn, "_list_set_compat", False):
        return

    def _compat_adjust(self: Any, *args: Any, **kwargs: Any) -> Any:
        ign = getattr(self, "_keys_to_ignore_on_load_unexpected", None)
        if isinstance(ign, list):
            self._keys_to_ignore_on_load_unexpected = set(ign)
        return fn(self, *args, **kwargs)

    setattr(_compat_adjust, "_list_set_compat", True)
    tmu.PreTrainedModel._adjust_missing_and_unexpected_keys = _compat_adjust  # type: ignore[method-assign]


class KokoroWorkerAdapter:
    """Isolated Kokoro-82M INT8 ONNX worker (`0 MB VRAM`, sub-200ms warm RTF)."""

    def __init__(self) -> None:
        self._kokoro: Any = None
        self._device: str = "cpu"
        self._voices: set[str] = set()

    def load(self, model_id: str, local_path: str, device: str, params: dict[str, Any]) -> dict[str, Any]:
        from kokoro_onnx import Kokoro

        t0 = time.perf_counter()
        mdir = Path(local_path)
        onnx_path = mdir / "kokoro-v1.0.int8.onnx"
        voices_path = mdir / "voices-v1.0.bin"
        if not onnx_path.is_file() or not voices_path.is_file():
            raise FileNotFoundError(f"Missing Kokoro ONNX or voices bin inside {mdir}")

        self._kokoro = Kokoro(str(onnx_path), str(voices_path))
        try:
            self._voices = set(self._kokoro.get_voices())
        except Exception:
            self._voices = {"af_heart", "am_michael", "bf_emma", "bm_george"}
        self._device = "cpu"
        return {
            "loaded": True,
            "model_id": model_id,
            "device": self._device,
            "voices_count": len(self._voices),
            "load_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def unload(self) -> dict[str, Any]:
        self._kokoro = None
        gc.collect()
        return {"unloaded": True}

    def infer(self, payload: dict[str, Any], cancel_event: threading.Event) -> dict[str, Any]:
        if self._kokoro is None:
            raise RuntimeError("Kokoro worker is not loaded")
        if cancel_event.is_set():
            raise InterruptedError("TTS cancelled before synthesis")

        text = str(payload.get("text") or "").strip()
        if not text:
            raise ValueError("TTS text cannot be empty")
        voice = str(payload.get("speaker_name") or "af_heart").strip()
        if self._voices and voice not in self._voices:
            voice = "af_heart" if "af_heart" in self._voices else next(iter(self._voices))

        speed = max(0.5, min(2.0, float(payload.get("speed", 1.0))))
        raw_lang = str(payload.get("language") or "en-us").strip().lower()
        lang = "en-gb" if "gb" in raw_lang or raw_lang.startswith("b") else "en-us"

        t0 = time.perf_counter()
        samples, sr = self._kokoro.create(text, voice=voice, speed=speed, lang=lang)
        if cancel_event.is_set():
            raise InterruptedError("TTS cancelled after synthesis")

        infer_s = max(1e-4, time.perf_counter() - t0)
        arr = np.asarray(samples, dtype=np.float32)
        dur_s = len(arr) / float(sr) if sr > 0 else 0.0
        return {
            "wav_b64": _encode_wav_b64(arr, int(sr)),
            "sample_rate": int(sr),
            "duration_s": round(dur_s, 3),
            "infer_ms": round(infer_s * 1000.0, 2),
            "rtf": round(infer_s / dur_s, 4) if dur_s > 0 else 0.0,
            "voice_used": voice,
            "device": self._device,
        }

    def cancel(self) -> None:
        return


class IndicTinyTtsWorkerAdapter:
    """Isolated Indic Tiny TTS English worker (`24 kHz`, fast Indian English CPU TTS)."""

    def __init__(self) -> None:
        self._tts: Any = None
        self._device: str = "cpu"

    def load(self, model_id: str, local_path: str, device: str, params: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        mdir = Path(local_path)
        if not (mdir / "indic_tiny_tts").is_dir():
            raise FileNotFoundError(f"Missing indic_tiny_tts package in {mdir}")
        if str(mdir) not in sys.path:
            sys.path.insert(0, str(mdir))
        tiny_mod = importlib.import_module("indic_tiny_tts.infer")
        TinyTTS = tiny_mod.TinyTTS

        target_dev = "cpu"
        threads = int(params.get("num_threads", 4))
        self._tts = TinyTTS(mdir, device=target_dev, threads=threads)
        self._device = target_dev
        return {
            "loaded": True,
            "model_id": model_id,
            "device": self._device,
            "voices": sorted(self._tts.voices.keys()),
            "load_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def unload(self) -> dict[str, Any]:
        self._tts = None
        gc.collect()
        return {"unloaded": True}

    def infer(self, payload: dict[str, Any], cancel_event: threading.Event) -> dict[str, Any]:
        if self._tts is None:
            raise RuntimeError("Indic Tiny TTS worker is not loaded")
        if cancel_event.is_set():
            raise InterruptedError("TTS cancelled")

        text = str(payload.get("text") or "").strip()
        if not text:
            raise ValueError("TTS text cannot be empty")
        voice = str(payload.get("speaker_name") or "female").strip()
        if voice not in self._tts.voices:
            voice = self._tts.default_voice
        speed = max(0.6, min(1.8, float(payload.get("speed", 1.0))))
        seed = int(payload.get("seed", 42))

        t0 = time.perf_counter()
        samples = self._tts.synthesize(text, voice=voice, speed=speed, seed=seed)
        if cancel_event.is_set():
            raise InterruptedError("TTS cancelled")

        infer_s = max(1e-4, time.perf_counter() - t0)
        arr = np.asarray(samples, dtype=np.float32)
        sr = int(self._tts.sample_rate)
        dur_s = len(arr) / float(sr) if sr > 0 else 0.0
        return {
            "wav_b64": _encode_wav_b64(arr, sr),
            "sample_rate": sr,
            "duration_s": round(dur_s, 3),
            "infer_ms": round(infer_s * 1000.0, 2),
            "rtf": round(infer_s / dur_s, 4) if dur_s > 0 else 0.0,
            "voice_used": voice,
            "device": self._device,
        }

    def cancel(self) -> None:
        return


class OmniVoiceZeroShotWorkerAdapter:
    """Isolated VoiceStudio native OmniVoice zero-shot cloning adapter (when model weights are installed)."""

    def __init__(self) -> None:
        self._model: Any = None
        self._device: str = "cpu"

    def load(self, model_id: str, local_path: str, device: str, params: dict[str, Any]) -> dict[str, Any]:
        import torch
        from omnivoice.models.omnivoice import OmniVoice

        t0 = time.perf_counter()
        target_dev = "cuda:0" if device.startswith("cuda") and torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if target_dev.startswith("cuda") else torch.float32
        self._model = OmniVoice.from_pretrained(local_path, device_map=target_dev, torch_dtype=dtype)
        self._device = target_dev
        return {
            "loaded": True,
            "model_id": model_id,
            "device": self._device,
            "load_ms": round((time.perf_counter() - t0) * 1000.0, 2),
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
            raise RuntimeError("OmniVoice worker is not loaded")
        if cancel_event.is_set():
            raise InterruptedError("TTS cancelled")

        text = str(payload.get("text") or "").strip()
        if not text:
            raise ValueError("TTS text cannot be empty")
        ref_audio = str(payload.get("reference_audio_path") or "").strip() or None
        ref_text = str(payload.get("reference_text") or "").strip() or None
        raw_instruct = str(payload.get("instruct") or "").strip()
        speed = float(payload.get("speed", 1.0))

        # OmniVoice rejects arbitrary prose in `instruct` (closed attribute set) and does not pair instruct + ref_audio
        valid_omnivoice_tokens = {
            "male",
            "female",
            "child",
            "teenager",
            "young adult",
            "middle-aged",
            "elderly",
            "very low pitch",
            "low pitch",
            "moderate pitch",
            "high pitch",
            "very high pitch",
            "whisper",
            "indian accent",
            "american accent",
            "british accent",
            "australian accent",
            "canadian accent",
            "chinese accent",
            "japanese accent",
            "korean accent",
            "french accent",
            "german accent",
            "portuguese accent",
            "russian accent",
            "filipino accent",
        }
        if ref_audio:
            instruct = None
            if not ref_text:
                qwen_dir = Path(__file__).resolve().parents[2] / "models" / "studio_qwen3-asr-0.6b-int8"
                if (qwen_dir / "encoder.int8.onnx").is_file():
                    try:
                        from .asr_workers import Qwen3AsrWorkerAdapter

                        tmp_asr = Qwen3AsrWorkerAdapter()
                        tmp_asr.load("studio/qwen3-asr-0.6b-int8", str(qwen_dir), "cpu", {})
                        asr_out = tmp_asr.infer({"audio_path": ref_audio}, cancel_event)
                        tmp_asr.unload()
                        ref_text = str(asr_out.get("text") or "").strip() or None
                    except Exception:
                        ref_text = None
        else:
            parts = [p.strip().lower() for p in raw_instruct.split(",") if p.strip().lower() in valid_omnivoice_tokens]
            instruct = ", ".join(parts) if parts else None

        t0 = time.perf_counter()
        audio_tensor = self._model.generate(
            text=text,
            ref_audio=ref_audio,
            ref_text=ref_text,
            instruct=instruct,
            speed=speed,
        )
        arr = np.asarray(audio_tensor[0].detach().cpu().float().numpy(), dtype=np.float32).reshape(-1)
        infer_s = max(1e-4, time.perf_counter() - t0)
        sr = int(getattr(self._model, "sample_rate", 24000))
        dur_s = len(arr) / float(sr) if sr > 0 else 0.0
        return {
            "wav_b64": _encode_wav_b64(arr, sr),
            "sample_rate": sr,
            "duration_s": round(dur_s, 3),
            "infer_ms": round(infer_s * 1000.0, 2),
            "rtf": round(infer_s / dur_s, 4) if dur_s > 0 else 0.0,
            "voice_used": "omnivoice_clone" if ref_audio else "omnivoice_design",
            "device": self._device,
        }

    def cancel(self) -> None:
        return


class MossTtsNanoWorkerAdapter:
    """Isolated CPU-capable MOSS-TTS-Nano 100M multilingual & voice-cloning adapter."""

    def __init__(self) -> None:
        self._model: Any = None
        self._audio_tokenizer: Any = None
        self._tokenizer_dir: str = ""
        self._local_path: str = ""
        self._device: str = "cpu"

    def load(self, model_id: str, local_path: str, device: str, params: dict[str, Any]) -> dict[str, Any]:
        import torch
        import torchaudio
        from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

        # Torchaudio 2.10 defaults to torchcodec which is optional on Windows; bind clean soundfile fallback
        if not getattr(torchaudio, "_sf_fallback", False):
            def _sf_load(uri: Any, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, int]:
                data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
                return torch.from_numpy(data.T.copy()), int(sr)

            def _sf_save(uri: Any, src: torch.Tensor, sample_rate: int, *args: Any, **kwargs: Any) -> None:
                arr = src.detach().cpu().float().numpy()
                if arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > 2:
                    arr = arr.T
                sf.write(str(uri), arr, int(sample_rate), subtype="FLOAT")

            setattr(torchaudio, "load", _sf_load)
            setattr(torchaudio, "save", _sf_save)
            setattr(torchaudio, "_sf_fallback", True)

        t0 = time.perf_counter()
        mpath = Path(local_path).resolve()
        tok_dir = mpath / "audio_tokenizer"
        if not tok_dir.is_dir():
            raise RuntimeError(f"MOSS-Audio-Tokenizer-Nano missing at {tok_dir}")

        target_dev = "cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu"
        _patch_transformers_ignore_unexpected_keys()
        cfg = AutoConfig.from_pretrained(str(mpath), trust_remote_code=True, local_files_only=True)
        cfg.attn_implementation = "sdpa"
        if hasattr(cfg, "local_transformer_attn_implementation"):
            cfg.local_transformer_attn_implementation = "sdpa"
        self._model = AutoModelForCausalLM.from_pretrained(
            str(mpath),
            config=cfg,
            trust_remote_code=True,
            attn_implementation="sdpa",
            torch_dtype=torch.float32,
            local_files_only=True,
        ).to(target_dev)
        if hasattr(self._model, "_set_attention_implementation"):
            self._model._set_attention_implementation("sdpa", "sdpa")
        self._model.eval()
        self._audio_tokenizer = AutoModel.from_pretrained(
            str(tok_dir),
            trust_remote_code=True,
            attn_implementation="eager",
            local_files_only=True,
        ).to(target_dev)
        self._audio_tokenizer.eval()
        self._local_path = str(mpath)
        self._tokenizer_dir = str(tok_dir)
        self._device = target_dev
        return {
            "loaded": True,
            "model_id": model_id,
            "device": self._device,
            "load_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def unload(self) -> dict[str, Any]:
        self._model = None
        self._audio_tokenizer = None
        gc.collect()
        return {"unloaded": True}

    def infer(self, payload: dict[str, Any], cancel_event: threading.Event) -> dict[str, Any]:
        if self._model is None:
            raise RuntimeError("MOSS-TTS-Nano worker is not loaded")
        if cancel_event.is_set():
            raise InterruptedError("TTS cancelled")

        import tempfile

        text = str(payload.get("text") or "").strip()
        if not text:
            raise ValueError("TTS text cannot be empty")
        ref_audio = str(payload.get("reference_audio_path") or "").strip() or None
        if not ref_audio:
            voice_hint = str(payload.get("voice_id") or "").lower()
            sample_name = "male_1.wav" if "male" in voice_hint and "female" not in voice_hint else "female_1.wav"
            root_dir = Path(__file__).resolve().parents[2]
            for cand_ref in (
                root_dir / "models" / "studio_indic-tiny-tts-english" / "samples" / sample_name,
                root_dir.parents[1] / "_staged_audio_models" / "tts" / "indic-tiny-tts-english" / "samples" / sample_name,
            ):
                if cand_ref.is_file():
                    ref_audio = str(cand_ref)
                    break

        t0 = time.perf_counter()
        default_frames = max(90, min(480, int(len(text) * 1.9) + 60))
        max_frames = int(payload.get("max_new_frames", default_frames))
        with tempfile.TemporaryDirectory(prefix="moss_nano_") as tmp_dir:
            out_wav = Path(tmp_dir) / "out.wav"
            pcm = np.zeros(0, dtype=np.float32)
            sr = 48000
            attempts: list[tuple[bool, dict[str, Any]]] = [
                (
                    True,
                    {
                        "text_temperature": 0.85,
                        "text_top_p": 0.95,
                        "text_top_k": 40,
                        "audio_temperature": 1.0,
                        "audio_top_p": 0.9,
                        "audio_top_k": 25,
                        "audio_repetition_penalty": 1.05,
                    },
                ),
                (False, {}),
            ]
            last_err: Exception | None = None
            for do_sample, sample_kw in attempts:
                try:
                    self._model.inference(
                        text=text,
                        output_audio_path=out_wav,
                        mode="voice_clone" if ref_audio else "continuation",
                        prompt_text=None,
                        prompt_audio_path=ref_audio,
                        text_tokenizer_path=self._local_path,
                        audio_tokenizer=self._audio_tokenizer,
                        audio_tokenizer_pretrained_name_or_path=self._tokenizer_dir,
                        device=self._device,
                        max_new_frames=max_frames,
                        do_sample=do_sample,
                        **sample_kw,
                    )
                    arr, sr = sf.read(str(out_wav), dtype="float32")
                    cand = np.asarray(arr, dtype=np.float32)
                    if cand.ndim > 1:
                        cand = cand.mean(axis=1).astype(np.float32)
                    if len(cand) >= int(0.3 * sr):
                        pcm = cand
                        break
                except Exception as exc:
                    last_err = exc
                    continue
            if len(pcm) == 0:
                if last_err is not None:
                    raise last_err
                raise RuntimeError("MOSS-TTS-Nano generated empty audio")

        infer_s = max(1e-4, time.perf_counter() - t0)
        dur_s = len(pcm) / float(sr) if sr > 0 else 0.0
        return {
            "wav_b64": _encode_wav_b64(pcm, int(sr)),
            "sample_rate": int(sr),
            "duration_s": round(dur_s, 3),
            "infer_ms": round(infer_s * 1000.0, 2),
            "rtf": round(infer_s / dur_s, 4) if dur_s > 0 else 0.0,
            "voice_used": "moss_tts_nano_clone" if ref_audio else "moss_tts_nano",
            "device": self._device,
        }

    def cancel(self) -> None:
        return
