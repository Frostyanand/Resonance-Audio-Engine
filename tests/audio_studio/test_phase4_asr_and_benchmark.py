"""Exhaustive Phase 4 tests: Silero VAD v5, Qwen3-ASR & Faster-Whisper workers, subtitles, and Indian English benchmark."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Generator
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

AUDIO_ENGINE_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = AUDIO_ENGINE_ROOT / "backend"
JARVIS_ROOT = AUDIO_ENGINE_ROOT.parents[1]
CORE_EXE = JARVIS_ROOT / "core" / "bin" / "jarvis-core.exe"
STAGED_DIR = JARVIS_ROOT / "_staged_audio_models"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from main import app  # noqa: E402
from mcp_server import create_mcp_server  # noqa: E402
from studio.api_v1 import get_studio_runtime, reset_studio_runtime  # noqa: E402
from studio.benchmark import (  # noqa: E402
    compute_cer,
    compute_entity_accuracy,
    compute_token_accuracy,
    compute_wer,
    run_asr_indian_english_benchmark,
)
from studio.subtitles import segments_to_srt, segments_to_vtt, transcript_to_markdown  # noqa: E402
from studio.vad import SileroVadSegmenter, load_normalized_audio_16k  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def isolated_asr_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[Path, str], None, None]:
    test_core_root = tmp_path / "core_p4"
    (test_core_root / "bin").mkdir(parents=True)
    (test_core_root / "state").mkdir(parents=True)
    (test_core_root / "logs").mkdir(parents=True)

    port = _free_port()
    proc = subprocess.Popen(
        [
            str(CORE_EXE),
            "serve",
            "--port",
            str(port),
            "--core-root",
            str(test_core_root),
            "--jarvis-root",
            str(JARVIS_ROOT),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    core_url = f"http://127.0.0.1:{port}"
    with httpx.Client(base_url=core_url, trust_env=False, timeout=2.0) as c:
        for _ in range(100):
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2)
                pytest.fail(f"Core exited prematurely: {out}\n{err}")
            try:
                if c.get("/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.15)

    data_dir = tmp_path / "studio_p4"
    monkeypatch.setenv("JARVIS_CORE_URL", core_url)
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("OMNIVOICE_EAGER_STARTUP", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    reset_studio_runtime()
    try:
        yield data_dir, core_url
    finally:
        reset_studio_runtime()
        try:
            with httpx.Client(base_url=core_url, trust_env=False, timeout=2.0) as c:
                c.post("/v1/runtime/stop-all", json={})
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_metrics_and_subtitle_formatters_unit() -> None:
    assert compute_wer("Hello world in Bengaluru", "hello world in bengaluru") == 0.0
    assert compute_wer("one two three four", "one two X four") == 0.25
    assert compute_cer("abc", "abd") == round(1 / 3, 4)
    assert compute_entity_accuracy("Please transfer via UPI in Bengaluru", ("upi", "bengaluru")) == 1.0
    assert compute_token_accuracy("Send Rs. 12,500 on port eleven thousand four hundred forty", ("12500", "11440")) == 1.0

    segs = [
        {"start_s": 0.0, "end_s": 1.25, "text": "Namaste Bengaluru", "speaker": "spk_0"},
        {"start_s": 1.5, "end_s": 3.0, "text": "FastAPI is online", "speaker": ""},
    ]
    srt = segments_to_srt(segs)
    assert "00:00:00,000 --> 00:00:01,250" in srt
    assert "[spk_0] Namaste Bengaluru" in srt
    vtt = segments_to_vtt(segs)
    assert vtt.startswith("WEBVTT")
    assert "<v spk_0>Namaste Bengaluru</v>" in vtt
    md = transcript_to_markdown({"model_id": "test", "language": "en", "duration_s": 3.0, "segments": segs})
    assert "**spk_0**" in md and "FastAPI is online" in md


def test_audio_normalization_ffmpeg_and_silero_vad(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(tmp_path / "vad_studio"))
    reset_studio_runtime()
    rt = get_studio_runtime()

    # 1. Resample stereo 48 kHz + convert via normalization cache
    sample_wav = STAGED_DIR / "tts" / "indic-tiny-tts-english" / "samples" / "female_1.wav"
    assert sample_wav.is_file()
    raw, sr = sf.read(str(sample_wav), dtype="float32")
    stereo_48k = np.stack([raw, raw * 0.8], axis=1)
    src_48k = tmp_path / "stereo_24k.wav"
    sf.write(str(src_48k), stereo_48k, sr, subtype="FLOAT")

    pcm1, out_sr1, m1 = load_normalized_audio_16k(src_48k, cache=rt.cache)
    assert out_sr1 == 16000 and pcm1.ndim == 1 and m1["cache_hit"] is False
    pcm2, out_sr2, m2 = load_normalized_audio_16k(src_48k, cache=rt.cache)
    assert out_sr2 == 16000 and len(pcm2) == len(pcm1) and m2["cache_hit"] is True

    # 2. Silero VAD v5 distinguishes pure silence vs real speech
    vad_onnx = STAGED_DIR / "vad" / "silero-vad-v5" / "silero_vad_v5.onnx"
    vad = SileroVadSegmenter(vad_onnx)
    silence = np.zeros(16000 * 2, dtype=np.float32)
    assert vad.segment(silence) == []

    # Real speech bounded by 1s silence before and after
    padded = np.concatenate([np.zeros(16000, dtype=np.float32), pcm1, np.zeros(16000, dtype=np.float32)])
    speech_segs = vad.segment(padded)
    assert len(speech_segs) >= 1
    assert speech_segs[0].start_s >= 0.5
    assert speech_segs[-1].duration_s > 1.0
    reset_studio_runtime()


def test_real_qwen3_and_faster_whisper_cuda_via_api_cli_and_mcp(isolated_asr_env: tuple[Path, str]) -> None:
    data_dir, _ = isolated_asr_env
    client = TestClient(app)
    sample_wav = STAGED_DIR / "tts" / "indic-tiny-tts-english" / "samples" / "female_1.wav"

    # Upload WAV as artifact first
    with sample_wav.open("rb") as fh:
        up = client.post("/api/v1/artifacts/upload?kind=source_audio", files={"file": ("female_1.wav", fh, "audio/wav")})
    assert up.status_code == 200
    art_id = up.json()["artifact"]["artifact_id"]

    # 1. Qwen3-ASR 0.6B INT8 via HTTP /api/v1/transcribe
    r_qwen = client.post(
        "/api/v1/transcribe",
        json={
            "artifact_id": art_id,
            "model_id": "studio/qwen3-asr-0.6b-int8",
            "export_formats": ["json", "srt", "vtt", "md"],
        },
    )
    assert r_qwen.status_code == 200
    q_data = r_qwen.json()
    assert q_data["ok"] is True
    assert "maharashtra" in q_data["text"].lower()
    assert len(q_data["artifact_uris"]) == 4

    # Second identical call hits chunk cache (`cache_hits >= 1`)
    r_qwen_cached = client.post(
        "/api/v1/transcribe",
        json={"artifact_id": art_id, "model_id": "studio/qwen3-asr-0.6b-int8", "export_formats": []},
    )
    assert r_qwen_cached.status_code == 200
    assert r_qwen_cached.json()["cache_hits"] >= 1

    # 2. Faster-Whisper Small CUDA (with word timestamps & hotwords)
    r_fw = client.post(
        "/api/v1/transcribe",
        json={
            "artifact_id": art_id,
            "model_id": "studio/faster-whisper-small",
            "device": "auto",
            "language": "en",
            "hotwords": "Maharashtra, Tinseltown",
            "export_formats": [],
        },
    )
    assert r_fw.status_code == 200
    fw_data = r_fw.json()
    assert fw_data["ok"] is True
    assert "maharashtra" in fw_data["text"].lower()
    assert len(fw_data["words"]) > 5

    # 3. Asynchronous /api/v1/jobs (`task_type="transcribe"`)
    r_job = client.post(
        "/api/v1/jobs",
        json={
            "task_type": "transcribe",
            "input": {"artifact_id": art_id},
            "parameters": {"model_id": "studio/qwen3-asr-0.6b-int8", "export_formats": ["srt"]},
        },
    )
    assert r_job.status_code == 200
    jid = r_job.json()["job"]["job_id"]
    for _ in range(120):
        j = client.get(f"/api/v1/jobs/{jid}").json()["job"]
        if j["status"] in {"COMPLETED", "FAILED"}:
            break
        time.sleep(0.1)
    assert j["status"] == "COMPLETED"
    assert len(j["artifact_uris"]) == 1

    # 4. CLI `transcribe --json`
    cli_env = dict(os.environ)
    cli_env["OMNIVOICE_DATA_DIR"] = str(data_dir)
    proc_cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.studio.cli",
            "transcribe",
            "--audio",
            str(sample_wav),
            "--model",
            "studio/qwen3-asr-0.6b-int8",
            "--json",
        ],
        cwd=str(AUDIO_ENGINE_ROOT),
        env=cli_env,
        capture_output=True,
        text=True,
        timeout=90,
        check=True,
    )
    assert "maharashtra" in json.loads(proc_cli.stdout)["text"].lower()

    # 5. Official MCP `studio_transcribe`
    mcp_srv = create_mcp_server(app)

    async def _call_mcp() -> None:
        _, out_meta = await mcp_srv.call_tool(
            "studio_transcribe",
            {"artifact_id": art_id, "model_id": "studio/qwen3-asr-0.6b-int8"},
        )
        assert out_meta["ok"] is True
        assert "maharashtra" in out_meta["text"].lower()

    asyncio.run(_call_mcp())


def test_indian_english_benchmark_gate_and_coresidency(isolated_asr_env: tuple[Path, str]) -> None:
    data_dir, _ = isolated_asr_env
    rt = get_studio_runtime()
    report = run_asr_indian_english_benchmark(
        rt.paths,
        rt.asr,
        rt.resources,
        candidates=[
            ("studio/qwen3-asr-0.6b-int8", "cpu"),
            ("studio/faster-whisper-small", "cuda"),
        ],
        test_coresidency=True,
    )
    assert report["ok"] is True
    assert report["cases_count"] >= 6
    assert report["winner"] is not None
    assert (data_dir / "benchmarks" / "asr_indian_english_results.json").is_file()
    assert (data_dir / "benchmarks" / "asr_default.json").is_file()
    for row in report["results"]:
        assert row["ok"] is True
        assert 0.0 <= row["avg_wer"] < 0.7
        assert row["avg_entity_accuracy"] > 0.3
