from __future__ import annotations

import base64
import json
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

_MOD_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = _MOD_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from studio.voice_daemon import VoiceRuntime, _make_handler, _ThreadedHTTPServer


class _FakeTinyTts:
    sample_rate = 24000

    def synthesize(self, text: str, *, voice: str, speed: float):
        assert voice in {"male", "female"}
        return np.zeros(2400, dtype=np.float32)


class _FakeKokoro:
    def create(self, text: str, *, voice: str, speed: float, lang: str):
        assert voice in {"am_michael", "af_heart", "bf_emma", "bm_daniel", "bm_george"}
        assert lang in {"en-us", "en-gb"}
        return np.zeros(2400, dtype=np.float32), 24000


class _FakeKitten:
    def create(self, text: str, *, voice: str, speed: float):
        assert voice in {"Hugo", "Jasper", "Bruno", "Leo"}
        return np.zeros(2400, dtype=np.float32), 24000


class _FakePiper:
    def create(self, text: str, *, sid: int, speed: float):
        assert 0 <= sid <= 7
        return np.zeros(2205, dtype=np.float32), 22050


class _FakeSeg:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeWhisper:
    def transcribe(self, arr: np.ndarray, *, language: str | None, beam_size: int, word_timestamps: bool, vad_filter: bool):
        assert arr.dtype == np.float32
        assert beam_size == 1
        assert word_timestamps is False
        assert vad_filter is False
        return [_FakeSeg("Hello Jarvis")], {"language": language or "en"}


def test_voice_daemon_http_roundtrip(tmp_path: Path) -> None:
    asr_dir = tmp_path / "asr"
    tts_dir = tmp_path / "tts"
    asr_dir.mkdir()
    tts_dir.mkdir()
    (asr_dir / "model.bin").write_bytes(b"stub")
    (tts_dir / "kokoro-v1.0.int8.onnx").write_bytes(b"stub")
    (tts_dir / "voices-v1.0.bin").write_bytes(b"stub")

    rt = VoiceRuntime(asr_model_dir=asr_dir, tts_model_dir=tts_dir, artifacts_dir=tmp_path / "artifacts", preload_asr=False)
    rt._tiny_tts = _FakeTinyTts()
    rt._kokoro = _FakeKokoro()
    rt._kitten_tts = _FakeKitten()
    rt._piper_tts = _FakePiper()
    rt._whisper = _FakeWhisper()
    rt._tts_ready.set()
    rt._asr_ready.set()

    server_ref: dict[str, Any] = {"port": 0}
    httpd = _ThreadedHTTPServer(("127.0.0.1", 0), _make_handler(rt, server_ref))
    port = httpd.server_address[1]
    server_ref["port"] = port
    th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["ok"] is True
        assert health["vram_mb"] == 0
        assert health["tts_ready"] is True
        assert health["asr_ready"] is True

        for vid in (
            "jarvis_calm_en",
            "jarvis_british_male_en",
            "jarvis_indian_male_en",
            "jarvis_kitten_hugo_en",
            "jarvis_piper_s3_en",
            "jarvis_piper_s4_en",
            "jarvis_piper_s7_en",
        ):
            req_tts = urllib.request.Request(
                f"http://127.0.0.1:{port}/tts",
                data=json.dumps({"text": "Test speech output.", "voice_id": vid}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_tts, timeout=3) as r:
                tts_out = json.loads(r.read().decode("utf-8"))
            assert tts_out["ok"] is True
            assert Path(tts_out["audio_path"]).is_file()
            assert len(base64.b64decode(tts_out["wav_b64"])) > 44

        pcm = np.zeros(1600, dtype=np.float32).tobytes()
        req_asr = urllib.request.Request(
            f"http://127.0.0.1:{port}/transcribe",
            data=json.dumps({"pcm_f32_b64": base64.b64encode(pcm).decode("ascii"), "language": "en", "beam_size": 1}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_asr, timeout=3) as r:
            asr_out = json.loads(r.read().decode("utf-8"))
        assert asr_out["ok"] is True
        assert asr_out["text"] == "Hello Jarvis"
    finally:
        httpd.shutdown()
        httpd.server_close()
        th.join(timeout=2)
