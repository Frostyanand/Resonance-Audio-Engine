"""Slim standalone CPU-only voice daemon (`kokoro-onnx` + `faster-whisper`, `0 MB VRAM`).

Bypasses the 35-second heavy PyTorch/FastAPI Studio boot path so interactive mic
transcription and first-sentence Kokoro TTS remain hot in ~0.95 GB CPU RAM
without evicting GPU LLM workloads or spawning subprocesses per request.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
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
    "jarvis_calm_en": ("am_michael", "en-us"),
    "jarvis_warm_en": ("af_heart", "en-us"),
    "jarvis_british_en": ("bf_emma", "en-gb"),
}


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 32


class VoiceRuntime:
    """Thread-safe container holding preloaded CPU Kokoro TTS and Faster-Whisper ASR."""

    def __init__(
        self,
        *,
        asr_model_dir: Path,
        tts_model_dir: Path,
        artifacts_dir: Path,
        tiny_tts_dir: Path | None = None,
        preload_asr: bool = True,
        cpu_threads: int | None = None,
    ) -> None:
        self.asr_model_dir = asr_model_dir
        self.tts_model_dir = tts_model_dir
        self.tiny_tts_dir = tiny_tts_dir or (tts_model_dir.parent / "studio_indic-tiny-tts-english")
        self.artifacts_dir = artifacts_dir
        self.preload_asr = preload_asr
        self.cpu_threads = cpu_threads or min(6, max(4, (os.cpu_count() or 4) // 2))

        self._tiny_tts: Any = None
        self._kokoro: Any = None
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
        """Load TTS first (~1 s), then warm ASR (~4 s) sequentially to avoid import-lock contention."""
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

    def _ensure_tts(self) -> Any:
        # Preload natural Kokoro ONNX (pinned to P-cores, 0 MB VRAM).
        kokoro = self._ensure_kokoro()
        if kokoro is not None:
            return kokoro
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
        return {
            "ok": True,
            "device": "cpu",
            "vram_mb": 0,
            "tts_ready": (self._tiny_tts is not None) or (self._kokoro is not None),
            "asr_ready": self._whisper is not None,
            "tts_error": self._tts_error or None,
            "asr_error": self._asr_error or None,
            "model_tts": "studio/kokoro-int8-en" if self._kokoro is not None else "studio/indic-tiny-tts-english",
            "model_asr": "studio/faster-whisper-small",
            "pid": os.getpid(),
        }

    def prewarm(self, *, wait: bool = False) -> dict[str, Any]:
        if self._tiny_tts is None and self._kokoro is None:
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
        if voice_id in _VOICE_TO_TINY:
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
