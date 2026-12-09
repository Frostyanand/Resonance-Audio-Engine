"""Exhaustive Phase 10 tests: SFX cache, Core exclusive evict+restore, P0 refusal, job cancel, CLI & MCP."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Generator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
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
from studio.errors import StudioError  # noqa: E402
from studio.music import _synthesize_sfx_waveform  # noqa: E402
from studio.resource_adapter import LeaseRequest  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def isolated_rt_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[Path, str], None, None]:
    test_core_root = tmp_path / "core_p10"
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

    data_dir = tmp_path / "studio_p10"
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


def test_sfx_synthesis_categories_cache_and_qc(isolated_rt_env: tuple[Path, str]) -> None:
    """Verify curated SFX categories, DSP stereo mastering QC, and `sfx_library` cache hits."""
    client = TestClient(app)

    for prompt, expected_cat in (
        ("Glass UI notification chime", "ui_chime"),
        ("Soft evening rain and wind whoosh", "atmospheric_noise"),
        ("Heavy cinematic kick drum impact", "percussive_impact"),
    ):
        pcm, cat = _synthesize_sfx_waveform(prompt, 1.0, seed=7)
        assert pcm.ndim == 2 and pcm.shape[1] == 2 and cat == expected_cat

    r1 = client.post("/api/v1/sfx/generate", json={"prompt": "Warm glass UI notification chime", "duration_s": 1.2, "seed": 9})
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    assert d1["ok"] is True and d1["cache_hit"] is False
    assert d1["qc"]["channels"] == 2
    assert d1["qc"]["true_peak_dbtp"] <= -0.99
    assert Path(d1["audio_path"]).is_file()

    # Exact repeat hits sfx_library cache immediately
    r2 = client.post("/api/v1/sfx/generate", json={"prompt": "Warm glass UI notification chime", "duration_s": 1.2, "seed": 9})
    assert r2.status_code == 200 and r2.json()["cache_hit"] is True


def test_music_core_exclusive_evict_restore_and_p0_guard(isolated_rt_env: tuple[Path, str]) -> None:
    """Verify Core exclusive eviction+snapshot+restore of Dev Kit LLM lease and 409 busy_with_p0 protection."""
    client = TestClient(app)
    rt = get_studio_runtime()

    # Start lightweight HTTP callback server representing Portable_Agentic-dev-kit's Ollama runtime
    unload_calls: list[str] = []

    class _DevKitHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            unload_calls.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok": true, "unloaded": true}')

        def log_message(self, format: str, *args: object) -> None:
            return

    cb_port = _free_port()
    cb_srv = ThreadingHTTPServer(("127.0.0.1", cb_port), _DevKitHandler)
    cb_thread = threading.Thread(target=cb_srv.serve_forever, daemon=True)
    cb_thread.start()

    try:
        # 1. Acquire simulated Dev Kit LLM lease (`restorable=True, priority=60`)
        devkit_lease = rt.resources.acquire_lease(
            LeaseRequest(
                task_type="foreground_job",
                module="Portable_Agentic-dev-kit",
                engine="gpu-slot",
                model="qwen3.5:9b-sim",
                vram_est_mb=4000,
                ram_est_mb=1500,
                priority=60,
                restorable=True,
                unload_url=f"http://127.0.0.1:{cb_port}/unload",
                endpoint_url=f"http://127.0.0.1:{cb_port}",
            )
        )
        assert len(rt.resources.list_leases()) == 1

        # 2. Generate music -> Core forces exclusive=True on T1, unloads Dev Kit, snapshots it, generates, restores
        r_mus = client.post(
            "/api/v1/music/generate",
            json={"prompt": "Lo-fi rainy coding focus beats", "duration_s": 2.5, "bpm": 88.0, "style": "lofi", "exclusive": True},
        )
        assert r_mus.status_code == 200, r_mus.text
        md = r_mus.json()
        assert md["ok"] is True
        assert md["exclusive"] is True
        assert devkit_lease.lease_id in md["evicted_leases"]
        assert md["snapshot_id"].startswith("snap-")
        assert len(unload_calls) >= 1
        assert md["qc"]["channels"] == 2
        assert md["qc"]["true_peak_dbtp"] <= -0.99
        pcm, sr = sf.read(md["audio_path"], dtype="float32")
        assert sr == 44100 and pcm.ndim == 2 and len(pcm) >= 44100 * 2

        # Snapshot recorded cleanly in Core
        snaps = rt.resources.list_snapshots()
        assert any(s["snapshot_id"] == md["snapshot_id"] for s in snaps)

        # Release any remaining simulated Dev Kit lease after verification
        rt.resources.release_all_local(unload=False)
        for rem in rt.resources.list_leases():
            rt.resources.release_lease(rem["lease_id"], unload=False)

        # 3. Active P0 live conversation MUST block exclusive music generation (`409 busy_with_p0`)
        s_conv = client.post("/api/v1/conversation/start", json={}).json()
        r_blk = client.post(
            "/api/v1/music/generate",
            json={"prompt": "Should fail while P0 conversation active", "duration_s": 2.0, "exclusive": True},
        )
        assert r_blk.status_code == 409
        assert r_blk.json()["details"]["core_code"] == "busy_with_p0"

        client.post(f"/api/v1/conversation/{s_conv['session_id']}/stop")
        assert rt.resources.list_leases() == []
    finally:
        cb_srv.shutdown()
        cb_srv.server_close()


def test_music_cancellation_cli_and_mcp(isolated_rt_env: tuple[Path, str]) -> None:
    """Verify mid-run music cancellation releases Core lease cleanly, plus CLI and FastMCP integration."""
    data_dir, core_url = isolated_rt_env
    rt = get_studio_runtime()

    # 1. Pre-triggered / mid-run cancel event MUST release Core lease & not raise unmanaged failure
    cancel_ev = threading.Event()
    cancel_ev.set()
    with pytest.raises(StudioError) as exc_c:
        rt.music.generate_music("Cancel check synth", duration_s=2.0, cancel_event=cancel_ev)
    assert exc_c.value.error_code == "cancelled"
    assert rt.resources.list_leases() == []

    # 2. CLI `audio-studio music generate --json`
    cli_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "studio.cli",
            "music",
            "generate",
            "--prompt",
            "Warm ambient synth pad",
            "--duration",
            "2.0",
            "--json",
        ],
        cwd=str(AUDIO_ENGINE_ROOT / "backend"),
        env={
            **dict(os.environ),
            "JARVIS_CORE_URL": core_url,
            "OMNIVOICE_DATA_DIR": str(data_dir),
            "HF_HUB_OFFLINE": "1",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert cli_res.returncode == 0, f"stdout={cli_res.stdout}\nstderr={cli_res.stderr}"
    cli_out = json.loads(cli_res.stdout)
    assert cli_out["ok"] is True and cli_out["qc"]["channels"] == 2
    assert rt.resources.list_leases() == []

    # 3. Official FastMCP `studio_music_generate` & `studio_sfx_generate`
    from mcp_server import create_mcp_server

    mcp_srv = create_mcp_server(app)

    async def _run_mcp() -> tuple[dict[str, Any], dict[str, Any]]:
        _, m_out = await mcp_srv.call_tool(
            "studio_music_generate",
            {"prompt": "Calm focus acoustic pulse", "duration_s": 2.0, "style": "ambient"},
        )
        _, s_out = await mcp_srv.call_tool(
            "studio_sfx_generate",
            {"prompt": "Crisp bell ding chime", "duration_s": 1.0},
        )
        return m_out, s_out

    m_out, s_out = asyncio.run(_run_mcp())
    assert m_out["ok"] is True and s_out["ok"] is True
    assert rt.resources.list_leases() == []
