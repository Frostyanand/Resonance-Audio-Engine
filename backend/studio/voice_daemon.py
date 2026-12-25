"""Slim standalone CPU-only voice daemon (`kokoro-onnx` + KittenTTS ONNX + Piper VITS + `faster-whisper`, `0 MB VRAM`).

Bypasses the 35-second heavy PyTorch/FastAPI Studio boot path so interactive mic
transcription and first-sentence TTS remain hot in CPU RAM without evicting GPU
LLM workloads or spawning subprocesses per request.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import os
import re
import signal
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .paths import resolve_studio_paths

DEFAULT_VOICE_PORT = 11461

_VOICE_TO_TINY: dict[str, str] = {
    "jarvis_fast_en": "male",
    "jarvis_fast_warm_en": "female",
    "jarvis_indian_male_en": "male",
    "jarvis_indian_en": "female",
    "male": "male",
    "female": "female",
}

_VOICE_TO_KOKORO: dict[str, tuple[str, str]] = {
    "jarvis_british_male_en": ("bm_daniel", "en-gb"),
    "jarvis_british_george_en": ("bm_george", "en-gb"),
    "jarvis_british_lewis_en": ("bm_lewis", "en-gb"),
    "jarvis_calm_en": ("am_michael", "en-us"),
    "jarvis_warm_en": ("af_heart", "en-us"),
    "jarvis_british_en": ("bf_emma", "en-gb"),
}

_VOICE_TO_KITTEN: dict[str, str] = {
    "jarvis_kitten_hugo_en": "Hugo",
    "kitten_hugo": "Hugo",
    "hugo": "Hugo",
    "jarvis_kitten_jasper_en": "Jasper",
    "kitten_jasper": "Jasper",
    "jarvis_kitten_bruno_en": "Bruno",
    "jarvis_kitten_leo_en": "Leo",
}

_VOICE_TO_PIPER: dict[str, int] = {
    "jarvis_piper_s3_en": 3,
    "piper_s3": 3,
    "s3": 3,
    "jarvis_piper_s4_en": 4,
    "piper_s4": 4,
    "s4": 4,
    "jarvis_piper_s7_en": 7,
    "piper_s7": 7,
    "s7": 7,
    "jarvis_piper_s0_en": 0,
    "jarvis_piper_s1_en": 1,
    "jarvis_piper_s2_en": 2,
    "jarvis_piper_s5_en": 5,
    "jarvis_piper_s6_en": 6,
}

_KITTEN_IPA_SYMBOLS = (
    "$",
    *list(';:,.!?¡¿—…"«»"" '),
    *list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"),
    *list("ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"),
)
_KITTEN_TOKEN_MAP: dict[str, int] = {ch: idx for idx, ch in enumerate(_KITTEN_IPA_SYMBOLS)}


def _load_kitten_preprocessor() -> Any:
    """Import kittentts.preprocess directly without triggering kittentts.__init__ (which pulls torch via misaki)."""
    try:
        spec = importlib.util.find_spec("kittentts")
        if spec and spec.origin:
            prep_path = Path(spec.origin).parent / "preprocess.py"
            if prep_path.is_file():
                pspec = importlib.util.spec_from_file_location("_kitten_preprocess_only", prep_path)
                if pspec and pspec.loader:
                    mod = importlib.util.module_from_spec(pspec)
                    pspec.loader.exec_module(mod)
                    return mod.TextPreprocessor(remove_punctuation=False)
    except Exception:
        pass
    return None


def _chunk_kitten_text(text: str, max_len: int = 400) -> list[str]:
    """Split text into sentence-sized chunks matching KittenTTS punctuation rules."""
    def _ensure_punct(chunk: str) -> str:
        c = chunk.strip()
        if c and c[-1] not in ".!?,;:":
            c += ","
        return c

    chunks: list[str] = []
    for sentence in re.split(r"[.!?]+", text):
        s = sentence.strip()
        if not s:
            continue
        if len(s) <= max_len:
            chunks.append(_ensure_punct(s))
        else:
            cur = ""
            for word in s.split():
                if len(cur) + len(word) + 1 <= max_len:
                    cur = f"{cur} {word}".strip()
                else:
                    if cur:
                        chunks.append(_ensure_punct(cur))
                    cur = word
            if cur:
                chunks.append(_ensure_punct(cur))
    return chunks or [_ensure_punct(text)]


class _KittenNanoOnnx:
    """Zero-torch KittenTTS Nano v0.8 ONNX runtime using espeakng-loader + P-core threads."""

    sample_rate = 24000

    def __init__(self, model_dir: Path, threads: int = 6) -> None:
        import espeakng_loader
        import onnxruntime as ort
        import phonemizer
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        cfg_path = model_dir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        onnx_path = model_dir / str(cfg.get("model_file") or "kitten_tts_nano_v0_8.onnx")
        voices_path = model_dir / str(cfg.get("voices") or "voices.npz")
        if not onnx_path.is_file() or not voices_path.is_file():
            try:
                import shutil
                from huggingface_hub import hf_hub_download

                model_dir.mkdir(parents=True, exist_ok=True)
                for fn in ("config.json", "kitten_tts_nano_v0_8.onnx", "voices.npz"):
                    src = Path(hf_hub_download("KittenML/kitten-tts-nano-0.8-int8", fn))
                    shutil.copy2(src, model_dir / fn)
                cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
                onnx_path = model_dir / str(cfg.get("model_file") or "kitten_tts_nano_v0_8.onnx")
                voices_path = model_dir / str(cfg.get("voices") or "voices.npz")
            except Exception:
                pass
        if not onnx_path.is_file() or not voices_path.is_file():
            raise FileNotFoundError(f"Missing KittenTTS Nano assets in {model_dir}")

        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())

        so = ort.SessionOptions()
        so.intra_op_num_threads = min(6, max(1, int(threads)))
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.voices = np.load(str(voices_path))
        self.speed_priors: dict[str, float] = dict(cfg.get("speed_priors") or {})
        self.voice_aliases: dict[str, str] = dict(cfg.get("voice_aliases") or {})
        self.phonemizer = phonemizer.backend.EspeakBackend(
            language="en-us", preserve_punctuation=True, with_stress=True
        )
        self.preprocessor = _load_kitten_preprocessor()

    def create(self, text: str, *, voice: str = "Hugo", speed: float = 1.0) -> tuple[np.ndarray, int]:
        v_key = self.voice_aliases.get(voice, voice)
        if v_key not in self.voices:
            v_key = self.voice_aliases.get("Hugo", "expr-voice-4-m")
        eff_speed = float(speed) * float(self.speed_priors.get(v_key, 1.0))

        clean = self.preprocessor(text) if self.preprocessor is not None else text
        chunks = _chunk_kitten_text(clean)
        pieces: list[np.ndarray] = []
        voice_bank = self.voices[v_key]
        for chunk in chunks:
            phonemes = self.phonemizer.phonemize([chunk])[0]
            ipa_seq = " ".join(re.findall(r"\w+|[^\w\s]", phonemes))
            tokens = [0, *(_KITTEN_TOKEN_MAP[ch] for ch in ipa_seq if ch in _KITTEN_TOKEN_MAP), 10, 0]
            ref_id = min(len(chunk), voice_bank.shape[0] - 1)
            out = self.session.run(
                None,
                {
                    "input_ids": np.array([tokens], dtype=np.int64),
                    "style": voice_bank[ref_id : ref_id + 1],
                    "speed": np.array([eff_speed], dtype=np.float32),
                },
            )[0]
            trimmed = out[..., :-5000] if out.shape[-1] > 6500 else out
            pieces.append(np.asarray(trimmed, dtype=np.float32).flatten())
        audio = np.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0]
        return audio, self.sample_rate


class _PiperVitsTts:
    """Fast British-male Piper VITS wrapper powered by sherpa-onnx C++ CPU inference."""

    def __init__(self, model_dir: Path, threads: int = 6) -> None:
        import sherpa_onnx

        onnx_path = model_dir / "en_GB-southern_english_male-medium.onnx"
        tokens_path = model_dir / "tokens.txt"
        data_dir = model_dir / "espeak-ng-data"
        if not onnx_path.is_file() or not tokens_path.is_file() or not data_dir.is_dir():
            try:
                import shutil
                from huggingface_hub import hf_hub_download, snapshot_download

                model_dir.mkdir(parents=True, exist_ok=True)
                for fn in ("en_GB-southern_english_male-medium.onnx", "tokens.txt"):
                    src = Path(hf_hub_download("csukuangfj/vits-piper-en_GB-southern_english_male-medium", fn))
                    shutil.copy2(src, model_dir / fn)
                if not data_dir.is_dir():
                    alan_dir = Path(snapshot_download("csukuangfj/vits-piper-en_GB-alan-medium"))
                    shutil.copytree(alan_dir / "espeak-ng-data", data_dir)
            except Exception:
                pass
        if not onnx_path.is_file() or not tokens_path.is_file() or not data_dir.is_dir():
            raise FileNotFoundError(f"Missing Piper en_GB assets in {model_dir}")

        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(onnx_path),
                    tokens=str(tokens_path),
                    data_dir=str(data_dir),
                ),
                num_threads=min(6, max(1, int(threads))),
                debug=False,
                provider="cpu",
            ),
            max_num_sentences=1,
        )
        self.tts = sherpa_onnx.OfflineTts(cfg)

    def create(self, text: str, *, sid: int = 3, speed: float = 1.0) -> tuple[np.ndarray, int]:
        gen = self.tts.generate(text, sid=int(sid), speed=float(speed))
        return np.asarray(gen.samples, dtype=np.float32), int(gen.sample_rate)


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 32


class VoiceRuntime:
    """Thread-safe container holding CPU TTS (Kokoro, Kitten Nano, Piper en_GB) and Faster-Whisper ASR."""

    def __init__(
        self,
        *,
        asr_model_dir: Path,
        tts_model_dir: Path,
        artifacts_dir: Path,
        tiny_tts_dir: Path | None = None,
        kitten_tts_dir: Path | None = None,
        piper_tts_dir: Path | None = None,
        default_tts_voice: str | None = None,
        preload_asr: bool = True,
        cpu_threads: int | None = None,
    ) -> None:
        self.asr_model_dir = asr_model_dir
        self.tts_model_dir = tts_model_dir
        self.tiny_tts_dir = tiny_tts_dir or (tts_model_dir.parent / "studio_indic-tiny-tts-english")
        self.kitten_tts_dir = kitten_tts_dir or (tts_model_dir.parent / "studio_kitten-tts-nano-0.8-int8")
        self.piper_tts_dir = piper_tts_dir or (tts_model_dir.parent / "studio_piper-en_GB-southern_english_male-medium")
        self.default_tts_voice = (default_tts_voice or os.environ.get("OMNIVOICE_VOICE_DEFAULT") or "").strip()
        self.artifacts_dir = artifacts_dir
        self.preload_asr = preload_asr
        self.cpu_threads = cpu_threads or min(6, max(4, (os.cpu_count() or 4) // 2))

        self._tiny_tts: Any = None
        self._kokoro: Any = None
        self._kitten_tts: Any = None
        self._piper_tts: Any = None
        self._tts_lock = threading.Lock()
        self._tts_infer_lock = threading.Lock()
        self._tts_ready = threading.Event()
        self._tts_error: str = ""

        self._whisper: Any = None
        self._asr_lock = threading.Lock()
        self._asr_infer_lock = threading.Lock()
        self._asr_ready = threading.Event()
        self._asr_error: str = ""
        self._asr_started = False

    def start_background_loads(self) -> None:
        """Load active TTS (~0.4-1.0 s), then warm ASR (~4 s) sequentially to avoid import-lock contention."""
        def _warm_all() -> None:
            self._ensure_tts()
            if self.preload_asr:
                self._ensure_asr()

        threading.Thread(target=_warm_all, name="voice-warm-loader", daemon=True).start()

    def _ensure_tiny_tts(self) -> Any:
        if self._tiny_tts is not None:
            return self._tiny_tts
        with self._tts_lock:
            if self._tiny_tts is not None:
                return self._tiny_tts
            try:
                if not (self.tiny_tts_dir / "onnx" / "text_encoder.onnx").is_file():
                    raise FileNotFoundError(f"Missing TinyTTS ONNX assets in {self.tiny_tts_dir}")
                mdir_str = str(self.tiny_tts_dir)
                if mdir_str not in sys.path:
                    sys.path.insert(0, mdir_str)
                from indic_tiny_tts.export.onnx_infer import TinyTTSOnnx

                tts = TinyTTSOnnx(self.tiny_tts_dir, threads=min(4, self.cpu_threads))
                try:
                    tts.synthesize("Ready.", voice="male")
                except Exception:
                    pass
                self._tiny_tts = tts
                self._tts_error = ""
                self._tts_ready.set()
            except Exception as exc:
                self._tts_error = f"{type(exc).__name__}: {exc}"
            return self._tiny_tts

    def _ensure_kitten_tts(self) -> Any:
        if self._kitten_tts is not None:
            return self._kitten_tts
        with self._tts_lock:
            if self._kitten_tts is not None:
                return self._kitten_tts
            try:
                kitten = _KittenNanoOnnx(self.kitten_tts_dir, threads=min(6, self.cpu_threads))
                try:
                    kitten.create("Ready.", voice="Hugo", speed=1.0)
                except Exception:
                    pass
                self._kitten_tts = kitten
                self._tts_error = ""
                self._tts_ready.set()
            except Exception as exc:
                self._tts_error = f"{type(exc).__name__}: {exc}"
                self._tts_ready.set()
            return self._kitten_tts

    def _ensure_piper_tts(self) -> Any:
        if self._piper_tts is not None:
            return self._piper_tts
        with self._tts_lock:
            if self._piper_tts is not None:
                return self._piper_tts
            try:
                piper = _PiperVitsTts(self.piper_tts_dir, threads=min(6, self.cpu_threads))
                try:
                    piper.create("Ready.", sid=3, speed=1.0)
                except Exception:
                    pass
                self._piper_tts = piper
                self._tts_error = ""
                self._tts_ready.set()
            except Exception as exc:
                self._tts_error = f"{type(exc).__name__}: {exc}"
                self._tts_ready.set()
            return self._piper_tts

    def _ensure_tts(self) -> Any:
        pref = self.default_tts_voice
        if pref in _VOICE_TO_KITTEN:
            kitten = self._ensure_kitten_tts()
            if kitten is not None:
                return kitten
        elif pref in _VOICE_TO_PIPER:
            piper = self._ensure_piper_tts()
            if piper is not None:
                return piper
        elif pref in _VOICE_TO_TINY:
            tiny = self._ensure_tiny_tts()
            if tiny is not None:
                return tiny
        kokoro = self._ensure_kokoro()
        if kokoro is not None:
            return kokoro
        if (self.kitten_tts_dir / "kitten_tts_nano_v0_8.onnx").is_file():
            kitten = self._ensure_kitten_tts()
            if kitten is not None:
                return kitten
        if (self.piper_tts_dir / "en_GB-southern_english_male-medium.onnx").is_file():
            piper = self._ensure_piper_tts()
            if piper is not None:
                return piper
        return self._ensure_tiny_tts()

    def _ensure_kokoro(self) -> Any:
        if self._kokoro is not None:
            return self._kokoro
        with self._tts_lock:
            if self._kokoro is not None:
                return self._kokoro
            try:
                import onnxruntime as ort
                from kokoro_onnx import Kokoro

                onnx_path = self.tts_model_dir / "kokoro-v1.0.int8.onnx"
                voices_path = self.tts_model_dir / "voices-v1.0.bin"
                if not onnx_path.is_file() or not voices_path.is_file():
                    raise FileNotFoundError(f"Missing Kokoro assets in {self.tts_model_dir}")
                # Keep ONNX Runtime on P-cores (threads=min(6,...)) so E-cores don't stall synthesis.
                so = ort.SessionOptions()
                so.intra_op_num_threads = min(6, self.cpu_threads)
                so.inter_op_num_threads = 1
                kokoro = Kokoro.from_session(
                    ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"]),
                    str(voices_path),
                )
                try:
                    kokoro.create("Ready.", voice="am_michael", speed=1.0, lang="en-us")
                except Exception:
                    pass
                self._kokoro = kokoro
                self._tts_error = ""
                self._tts_ready.set()
            except Exception as exc:
                self._tts_error = f"{type(exc).__name__}: {exc}"
                self._tts_ready.set()
            return self._kokoro

    def _ensure_asr(self) -> Any:
        if self._whisper is not None:
            return self._whisper
        with self._asr_lock:
            if self._whisper is not None:
                return self._whisper
            self._asr_started = True
            try:
                from faster_whisper import WhisperModel

                if not (self.asr_model_dir / "model.bin").is_file():
                    raise FileNotFoundError(f"Missing Faster-Whisper assets in {self.asr_model_dir}")
                model = WhisperModel(
                    str(self.asr_model_dir),
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=self.cpu_threads,
                    local_files_only=True,
                )
                self._whisper = model
                self._asr_error = ""
                self._asr_ready.set()
            except Exception as exc:
                self._asr_error = f"{type(exc).__name__}: {exc}"
                self._asr_ready.set()
            return self._whisper

    def status(self) -> dict[str, Any]:
        loaded: list[str] = []
        if self._kokoro is not None:
            loaded.append("studio/kokoro-int8-en")
        if self._kitten_tts is not None:
            loaded.append("studio/kitten-tts-nano-0.8-int8")
        if self._piper_tts is not None:
            loaded.append("studio/piper-en_GB-southern_english_male-medium")
        if self._tiny_tts is not None:
            loaded.append("studio/indic-tiny-tts-english")
        active = (
            loaded[0]
            if len(loaded) == 1
            else (
                "studio/kitten-tts-nano-0.8-int8"
                if self._kitten_tts is not None and self.default_tts_voice in _VOICE_TO_KITTEN
                else (
                    "studio/piper-en_GB-southern_english_male-medium"
                    if self._piper_tts is not None and self.default_tts_voice in _VOICE_TO_PIPER
                    else (loaded[0] if loaded else "studio/kokoro-int8-en")
                )
            )
        )
        return {
            "ok": True,
            "device": "cpu",
            "vram_mb": 0,
            "tts_ready": bool(loaded),
            "asr_ready": self._whisper is not None,
            "tts_error": self._tts_error or None,
            "asr_error": self._asr_error or None,
            "model_tts": active,
            "loaded_tts_models": loaded,
            "model_asr": "studio/faster-whisper-small",
            "pid": os.getpid(),
        }

    def prewarm(self, *, wait: bool = False) -> dict[str, Any]:
        if not (self._tiny_tts or self._kokoro or self._kitten_tts or self._piper_tts):
            threading.Thread(target=self._ensure_tts, daemon=True).start()
        if self._whisper is None and not self._asr_started:
            threading.Thread(target=self._ensure_asr, daemon=True).start()
        if wait:
            self._tts_ready.wait(timeout=45.0)
            self._asr_ready.wait(timeout=60.0)
        return self.status()

    def transcribe(
        self,
        *,
        audio_path: str = "",
        wav_b64: str = "",
        pcm_f32_b64: str = "",
        sample_rate: int = 16000,
        language: str = "en",
        beam_size: int = 1,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        model = self._ensure_asr()
        if model is None:
            raise RuntimeError(self._asr_error or "ASR model unavailable")

        if pcm_f32_b64:
            raw = base64.b64decode(pcm_f32_b64)
            samples = np.frombuffer(raw, dtype=np.float32).copy()
            sr = int(sample_rate or 16000)
        elif wav_b64:
            raw = base64.b64decode(wav_b64)
            samples, sr = sf.read(io.BytesIO(raw), dtype="float32")
        elif audio_path:
            p = Path(audio_path)
            if not p.is_file():
                raise FileNotFoundError(f"Audio file not found: {audio_path}")
            samples, sr = sf.read(str(p), dtype="float32")
        else:
            raise ValueError("Provide audio_path, wav_b64, or pcm_f32_b64")

        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1).astype(np.float32)
        if len(arr) == 0:
            return {"ok": True, "text": "", "language": language or "en", "elapsed_ms": 0.0}

        if sr != 16000:
            n_out = max(1, int(round(len(arr) * 16000 / max(1, int(sr)))))
            idx = np.linspace(0, len(arr) - 1, n_out, dtype=np.float32)
            arr = np.interp(idx, np.arange(len(arr), dtype=np.float32), arr).astype(np.float32)

        lang = (language or "").strip() or None
        with self._asr_infer_lock:
            segs, info = model.transcribe(
                arr,
                language=lang,
                beam_size=max(1, min(10, int(beam_size or 1))),
                word_timestamps=False,
                vad_filter=False,
            )
            text = " ".join(str(s.text or "").strip() for s in segs if str(s.text or "").strip()).strip()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "ok": True,
            "text": text,
            "language": str(getattr(info, "language", "") or (language or "en")),
            "elapsed_ms": elapsed_ms,
        }

    def synthesize(
        self,
        *,
        text: str,
        voice_id: str = "jarvis_british_male_en",
        speed: float = 1.06,
        save_file: bool = True,
    ) -> dict[str, Any]:
        clean = str(text or "").strip()
        if not clean:
            raise ValueError("TTS text cannot be empty")
        t0 = time.perf_counter()

        spd = max(0.5, min(2.0, float(speed or 1.06)))
        if voice_id in _VOICE_TO_KITTEN:
            kitten = self._ensure_kitten_tts()
            if kitten is not None:
                speaker = _VOICE_TO_KITTEN[voice_id]
                # KittenTTS Nano's speed_priors already tune conversational cadence; keep near 1.0x unless caller changed sharply.
                k_spd = max(0.6, min(1.8, spd / 1.06 if abs(spd - 1.06) < 1e-3 else spd))
                with self._tts_infer_lock:
                    samples, sr = kitten.create(clean, voice=speaker, speed=k_spd)
            else:
                kokoro = self._ensure_kokoro()
                if kokoro is None:
                    raise RuntimeError(self._tts_error or "KittenTTS and Kokoro unavailable")
                with self._tts_infer_lock:
                    samples, sr = kokoro.create(clean, voice="bm_daniel", speed=spd, lang="en-gb")
        elif voice_id in _VOICE_TO_PIPER:
            piper = self._ensure_piper_tts()
            if piper is not None:
                sid = _VOICE_TO_PIPER[voice_id]
                with self._tts_infer_lock:
                    samples, sr = piper.create(clean, sid=sid, speed=spd)
            else:
                kokoro = self._ensure_kokoro()
                if kokoro is None:
                    raise RuntimeError(self._tts_error or "Piper and Kokoro unavailable")
                with self._tts_infer_lock:
                    samples, sr = kokoro.create(clean, voice="bm_daniel", speed=spd, lang="en-gb")
        elif voice_id in _VOICE_TO_TINY:
            tiny = self._ensure_tiny_tts()
            if tiny is None:
                raise RuntimeError(self._tts_error or "Indic Tiny TTS unavailable")
            spk = _VOICE_TO_TINY[voice_id]
            with self._tts_infer_lock:
                samples = tiny.synthesize(clean, voice=spk, speed=max(0.6, min(1.8, spd)))
                sr = int(tiny.sample_rate)
        else:
            kokoro = self._ensure_kokoro()
            if kokoro is None:
                tiny = self._ensure_tiny_tts()
                if tiny is None:
                    raise RuntimeError(self._tts_error or "No TTS runtime available")
                with self._tts_infer_lock:
                    samples = tiny.synthesize(clean, voice="male", speed=max(0.6, min(1.8, spd)))
                    sr = int(tiny.sample_rate)
            else:
                if voice_id in _VOICE_TO_KOKORO:
                    speaker, lang = _VOICE_TO_KOKORO[voice_id]
                elif "_" in voice_id and voice_id.startswith(("af_", "am_", "bf_", "bm_", "ef_", "em_", "hf_", "hm_", "jf_", "jm_", "if_", "im_", "zf_", "zm_", "pf_", "pm_")):
                    speaker = voice_id
                    lang = "en-gb" if voice_id.startswith(("bf_", "bm_")) else "en-us"
                else:
                    speaker, lang = ("bm_daniel", "en-gb")
                with self._tts_infer_lock:
                    samples, sr = kokoro.create(clean, voice=speaker, speed=spd, lang=lang)

        arr = np.asarray(samples, dtype=np.float32)
        pcm16 = np.clip(np.nan_to_num(arr, nan=0.0) * 32767.0, -32768.0, 32767.0).astype(np.int16)

        buf = io.BytesIO()
        sf.write(buf, pcm16, int(sr), format="WAV", subtype="PCM_16")
        wav_bytes = buf.getvalue()
        dur_s = round(len(pcm16) / float(max(1, int(sr))), 3)

        audio_path = ""
        if save_file:
            tts_dir = self.artifacts_dir / "tts"
            tts_dir.mkdir(parents=True, exist_ok=True)
            out_path = tts_dir / f"voice_{int(time.time() * 1000)}.wav"
            out_path.write_bytes(wav_bytes)
            audio_path = str(out_path)

        return {
            "ok": True,
            "audio_path": audio_path,
            "duration_s": dur_s,
            "sample_rate": int(sr),
            "voice_id": voice_id,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
        }


def _make_handler(runtime: VoiceRuntime, server_ref: dict[str, Any]) -> type[BaseHTTPRequestHandler]:
    class VoiceHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.close_connection = True
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n <= 0:
                return {}
            raw = self.rfile.read(n)
            if not raw:
                return {}
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path in {"/health", "/api/v1/health"}:
                st = runtime.status()
                st["port"] = server_ref.get("port", DEFAULT_VOICE_PORT)
                self._send_json(200, st)
                return
            self._send_json(404, {"ok": False, "error": f"Unknown path: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            try:
                body = self._read_json()
                if path in {"/prewarm", "/api/v1/prewarm"}:
                    res = runtime.prewarm(wait=bool(body.get("wait", False)))
                    res["port"] = server_ref.get("port", DEFAULT_VOICE_PORT)
                    self._send_json(200, res)
                    return
                if path in {"/transcribe", "/api/v1/transcribe"}:
                    res = runtime.transcribe(
                        audio_path=str(body.get("audio_path") or ""),
                        wav_b64=str(body.get("wav_b64") or ""),
                        pcm_f32_b64=str(body.get("pcm_f32_b64") or ""),
                        sample_rate=int(body.get("sample_rate") or 16000),
                        language=str(body.get("language") or "en"),
                        beam_size=int(body.get("beam_size") or 1),
                    )
                    self._send_json(200, res)
                    return
                if path in {"/tts", "/api/v1/tts"}:
                    res = runtime.synthesize(
                        text=str(body.get("text") or ""),
                        voice_id=str(body.get("voice_id") or "jarvis_calm_en"),
                        speed=float(body.get("speed") or 1.0),
                        save_file=bool(body.get("save_file", True)),
                    )
                    self._send_json(200, res)
                    return
                if path in {"/shutdown", "/system/shutdown-intent"}:
                    self._send_json(200, {"ok": True, "stopping": True})
                    httpd = server_ref.get("httpd")
                    if httpd is not None:
                        threading.Thread(target=httpd.shutdown, daemon=True).start()
                    return
                self._send_json(404, {"ok": False, "error": f"Unknown path: {path}"})
            except FileNotFoundError as exc:
                self._send_json(404, {"ok": False, "error": str(exc)})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    return VoiceHandler


def serve_voice_daemon(
    *,
    host: str = "127.0.0.1",
    port: int | None = None,
    preload_asr: bool = True,
) -> int:
    """Start the slim standalone CPU voice HTTP daemon."""
    paths = resolve_studio_paths(ensure_dirs=True)
    bind_port = int(port if port is not None else os.environ.get("OMNIVOICE_VOICE_PORT", DEFAULT_VOICE_PORT))
    asr_dir = Path(os.environ.get("OMNIVOICE_VOICE_ASR_DIR") or (paths.models_dir / "studio_faster-whisper-small"))
    tts_dir = Path(os.environ.get("OMNIVOICE_VOICE_TTS_DIR") or (paths.models_dir / "studio_kokoro-int8-en"))

    runtime = VoiceRuntime(
        asr_model_dir=asr_dir,
        tts_model_dir=tts_dir,
        artifacts_dir=paths.artifacts_dir,
        default_tts_voice=(os.environ.get("OMNIVOICE_VOICE_DEFAULT") or "jarvis_kitten_hugo_en"),
        preload_asr=preload_asr,
    )
    server_ref: dict[str, Any] = {"port": bind_port}
    httpd = _ThreadedHTTPServer((host, bind_port), _make_handler(runtime, server_ref))
    server_ref["httpd"] = httpd

    pid_file = paths.logs_dir / "voice_daemon.pid"
    pid_file.write_text(str(os.getpid()), encoding="utf-8")

    def _sig_handler(_signum: int, _frame: Any) -> None:
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _sig_handler)
            except Exception:
                pass

    runtime.start_background_loads()
    try:
        httpd.serve_forever(poll_interval=0.25)
        return 0
    finally:
        try:
            httpd.server_close()
        except Exception:
            pass
        try:
            pid_file.unlink(missing_ok=True)
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Slim CPU voice daemon (Kokoro INT8 + Faster-Whisper)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--no-preload-asr", action="store_true")
    args = parser.parse_args(argv)
    env_preload = (os.environ.get("OMNIVOICE_VOICE_PRELOAD_ASR", "1") or "1").strip().lower()
    preload_asr = (not args.no_preload_asr) and (env_preload not in {"0", "false", "no"})
    return serve_voice_daemon(host=args.host, port=args.port, preload_asr=preload_asr)


if __name__ == "__main__":
    raise SystemExit(main())
