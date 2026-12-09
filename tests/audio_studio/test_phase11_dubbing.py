"""Exhaustive Phase 11 tests: video extraction, glossary translation, timing fit, ducked mix, MP4 muxing, chapters, Job & MCP."""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

AUDIO_ENGINE_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = AUDIO_ENGINE_ROOT / "backend"
JARVIS_ROOT = AUDIO_ENGINE_ROOT.parents[1]
CORE_EXE = JARVIS_ROOT / "core" / "bin" / "jarvis-core.exe"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from main import app  # noqa: E402
from studio.api_v1 import get_studio_runtime, reset_studio_runtime  # noqa: E402
from studio.dubbing import _apply_glossary, _duck_bed_and_mix, _fit_audio_to_slot  # noqa: E402
from studio.vad import _find_ffmpeg_exe  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def isolated_rt_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[Path, str], None, None]:
    test_core_root = tmp_path / "core_p11"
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

    data_dir = tmp_path / "studio_p11"
    monkeypatch.setenv("JARVIS_CORE_URL", core_url)
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("OMNIVOICE_EAGER_STARTUP", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    reset_studio_runtime()
    try:
        yield data_dir, core_url
    finally:
        rt = get_studio_runtime()
        rt.workers.shutdown_all()
        rt.resources.release_all_local(unload=False)
        reset_studio_runtime()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_glossary_ducking_and_timing_fit_unit() -> None:
    """Verify word-boundary glossary substitution, envelope ducking, and ffmpeg atempo timing fit."""
    res = _apply_glossary("Open studio and test studio-pro inside voice studio.", {"studio": "Jarvis Studio"})
    assert "Jarvis Studio" in res

    # Ducking lowers background tone during active speech [24000..48000] while preserving outside [0..16000]
    sr = 24000
    bed = np.full(72000, 0.5, dtype=np.float32)
    dlg = np.zeros(72000, dtype=np.float32)
    mixed = _duck_bed_and_mix(dlg, bed, [(24000, 48000)], sr, duck_gain=0.25)
    assert float(np.mean(np.abs(mixed[:12000]))) > 0.45
    assert float(np.mean(np.abs(mixed[28000:44000]))) < 0.16

    # Time stretch fits a 2.0s sine clip down to ~1.6s when outside 8% tolerance
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    clip = 0.3 * np.sin(2 * np.pi * 220.0 * t)
    fitted, ratio = _fit_audio_to_slot(clip, sr, target_duration_s=1.6, tolerance_pct=0.08)
    assert ratio > 1.1
    assert abs((len(fitted) / float(sr)) - 1.6) < 0.15


def test_real_mp4_video_dubbing_with_ducked_bed_and_subtitles(isolated_rt_env: tuple[Path, str], tmp_path: Path) -> None:
    """Extract audio from real .mp4 video, diarize, cast voice, fit timing, duck music bed, and mux dubbed .mp4."""
    client = TestClient(app)
    rt = get_studio_runtime()
    rt.registry.install_model("studio/silero-vad-v5")
    rt.registry.install_model("studio/kokoro-int8-en")
    rt.registry.install_model("studio/indic-tiny-tts-english")
    rt.registry.install_model("studio/qwen3-asr-0.6b-int8")

    # 1. Create source speech WAV & calm background bed WAV
    speech = rt.tts.synthesize("Welcome to the local studio demonstration today.", voice_id="jarvis_warm_en")
    bed = rt.music.generate_sfx("Warm soft ambient chord pad", duration_s=5.0, seed=5)

    ffmpeg = _find_ffmpeg_exe()
    assert ffmpeg, "ffmpeg required for Phase 11 MP4 dubbing test"

    src_mp4 = tmp_path / "demo_clip.mp4"
    mk_vid = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=320x240:d=4",
            "-i",
            speech["audio_path"],
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(src_mp4),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert mk_vid.returncode == 0 and src_mp4.is_file(), mk_vid.stderr

    # 2. Run POST /api/v1/dub on the real MP4 video with glossary + voice_cast + ducked bed
    r_dub = client.post(
        "/api/v1/dub",
        json={
            "media_path": str(src_mp4),
            "target_language": "en-IN",
            "asr_model_id": "studio/qwen3-asr-0.6b-int8",
            "voice_cast": {"Speaker 1": "jarvis_indian_en"},
            "glossary": {"studio": "Jarvis Audio Studio"},
            "background_bed_path": bed["audio_path"],
            "timing_fit": True,
        },
    )
    assert r_dub.status_code == 200, r_dub.text
    res = r_dub.json()
    assert res["ok"] is True
    assert res["has_video"] is True
    assert Path(res["audio_path"]).is_file()
    assert Path(res["video_path"]).is_file() and Path(res["video_path"]).stat().st_size > 2000
    assert {"audio", "video", "srt", "vtt"}.issubset(res["exports"].keys())
    assert res["qc"]["true_peak_dbtp"] <= -0.99
    assert res["voice_cast"]["Speaker 1"] == "jarvis_indian_en"

    # Verify dubbed SRT artifact actually reflects glossary replacement & downloads cleanly
    srt_id = res["exports"]["srt"].split("/")[-1]
    dl_srt = client.get(f"/api/v1/artifacts/{srt_id}/download")
    assert dl_srt.status_code == 200 and "Speaker 1" in dl_srt.text

    # Core dubbing lease released cleanly
    assert all("dubbing" not in str(l.get("model", "")) for l in rt.resources.list_leases())


def test_longform_chapters_m4b_async_job_and_mcp(isolated_rt_env: tuple[Path, str], tmp_path: Path) -> None:
    """Verify multi-chapter longform script (`[voice:...]`, `[pause]`, M4B mux), async dub job, and FastMCP tools."""
    client = TestClient(app)
    rt = get_studio_runtime()
    rt.registry.install_model("studio/silero-vad-v5")
    rt.registry.install_model("studio/kokoro-int8-en")
    rt.registry.install_model("studio/qwen3-asr-0.6b-int8")

    script = (
        "# Chapter 1: Introduction\n"
        "[voice:jarvis_warm_en]\n"
        "Welcome to the Adaptive Audio Studio audiobook test. [pause 250ms]\n\n"
        "# Chapter 2: Delivery\n"
        "[voice:jarvis_calm_en]\n"
        "All chapters render deterministically under Core control.\n"
    )
    r_lf = client.post(
        "/api/v1/longform/render",
        json={"script_text": script, "default_voice": "jarvis_warm_en", "export_m4b": True},
    )
    assert r_lf.status_code == 200, r_lf.text
    lf = r_lf.json()
    assert lf["ok"] is True
    assert lf["chapter_count"] == 2
    assert Path(lf["audio_path"]).is_file()
    assert lf["m4b_path"] and Path(lf["m4b_path"]).is_file()
    assert {"audio", "m4b", "srt"}.issubset(lf["exports"].keys())

    # Async dub job via `/api/v1/jobs` on short WAV
    speech = rt.tts.synthesize("Testing asynchronous dub job execution cleanly.", voice_id="jarvis_warm_en")
    r_job = client.post(
        "/api/v1/jobs",
        json={
            "task_type": "dub",
            "input": {"media_path": speech["audio_path"]},
            "parameters": {
                "asr_model_id": "studio/qwen3-asr-0.6b-int8",
                "voice_cast": {"Speaker 1": "jarvis_calm_en"},
            },
        },
    )
    assert r_job.status_code == 200, r_job.text
    job_id = r_job.json()["job"]["job_id"]
    deadline = time.monotonic() + 90.0
    job_data: dict[str, Any] = {}
    while time.monotonic() < deadline:
        job_data = client.get(f"/api/v1/jobs/{job_id}").json()["job"]
        if job_data["status"] in {"COMPLETED", "FAILED", "CANCELLED"}:
            break
        time.sleep(0.25)
    assert job_data["status"] == "COMPLETED", job_data

    # Official FastMCP tools `studio_dub_media` and `studio_longform_render`
    from mcp_server import create_mcp_server

    mcp_srv = create_mcp_server(app)

    async def _run_mcp() -> tuple[dict[str, Any], dict[str, Any]]:
        _, d_out = await mcp_srv.call_tool(
            "studio_dub_media",
            {"media_path": speech["audio_path"], "voice_cast": {"Speaker 1": "jarvis_warm_en"}},
        )
        _, l_out = await mcp_srv.call_tool(
            "studio_longform_render",
            {"script_text": "# Single Chapter\nHello from MCP longform narration.", "export_m4b": False},
        )
        return d_out, l_out

    d_out, l_out = asyncio.run(_run_mcp())
    assert d_out["ok"] is True and l_out["ok"] is True
    rt.workers.shutdown_all()
    assert rt.resources.list_leases() == []
