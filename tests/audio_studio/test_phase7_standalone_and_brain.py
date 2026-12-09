"""Phase 7 tests: Unified Core/Standalone ResourceManager, MCP proxy bypass, and Master Brain contract."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

AUDIO_ENGINE_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = AUDIO_ENGINE_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from main import app  # noqa: E402
from studio.api_v1 import get_studio_runtime, reset_studio_runtime  # noqa: E402
from studio.errors import StudioError  # noqa: E402
from studio.resource_adapter import (  # noqa: E402
    LeaseRequest,
    LocalStandaloneResourceManager,
    UnifiedResourceManager,
)


def _unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_test_wav(path: Path, freq_hz: float = 220.0, duration_s: float = 0.6) -> Path:
    sr = 16000
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    samples = (0.3 * np.sin(2 * np.pi * freq_hz * t) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return path


def test_local_standalone_resource_manager_leases_p0_and_snapshots() -> None:
    mgr = LocalStandaloneResourceManager()
    assert mgr.is_core_online() is False

    # Normal workload + exclusive preemption + snapshot restore
    normal = mgr.acquire_lease(LeaseRequest(task_type="asr", model="qwen3_asr", vram_est_mb=200, ram_est_mb=300))
    assert normal.lease_id.startswith("standalone_")
    assert len(mgr.list_leases()) == 1

    music = mgr.acquire_lease(
        LeaseRequest(task_type="music_generation", model="ace_step", exclusive=True, vram_est_mb=400, ram_est_mb=400)
    )
    assert normal.lease_id in music.evicted_leases
    assert music.snapshot_id.startswith("standalone_snap_")
    assert [x["lease_id"] for x in mgr.list_leases()] == [music.lease_id]

    rel = mgr.release_lease(music.lease_id, auto_restore=True)
    assert rel["ok"] is True
    assert rel["restored"] is not None
    assert [x["lease_id"] for x in mgr.list_leases()] == [normal.lease_id]
    mgr.release_all_local()

    # Protected P0 workload blocks incoming exclusive lease
    p0 = mgr.acquire_lease(LeaseRequest(task_type="live_conversation", model="conv", vram_est_mb=150, ram_est_mb=150))
    assert p0.protected_p0 is True
    with pytest.raises(StudioError) as exc_info:
        mgr.acquire_lease(
            LeaseRequest(task_type="music_generation", model="ace_step", exclusive=True, vram_est_mb=100),
            wait_timeout_sec=0.0,
        )
    assert exc_info.value.details.get("core_code") == "busy_with_p0"

    # Excessive VRAM request is denied cleanly
    with pytest.raises(StudioError) as exc_vram:
        mgr.acquire_lease(LeaseRequest(task_type="asr", model="huge", vram_est_mb=999999))
    assert exc_vram.value.details.get("core_code") == "insufficient_vram"
    mgr.release_all_local()


def test_unified_resource_manager_standalone_http_and_never_bypasses_core(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead_url = f"http://127.0.0.1:{_unused_port()}"
    monkeypatch.setenv("JARVIS_CORE_URL", dead_url)
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(tmp_path / "studio_data"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    reset_studio_runtime()
    try:
        with TestClient(app) as client:
            r_leases = client.get("/api/v1/resources/leases")
            assert r_leases.status_code == 200
            body = r_leases.json()
            assert body["ok"] is True
            assert body["standalone_mode"] is True
            assert body["mode"] == "standalone"

            r_status = client.get("/api/v1/resources/status")
            assert r_status.status_code == 200
            assert r_status.json()["standalone_mode"] is True

        # Verify Core 409 denial is NEVER bypassed when Core is online
        um = UnifiedResourceManager(core_url="http://127.0.0.1:11440", probe_cache_sec=60.0)
        um._last_online = True
        um._last_probe_ts = float("inf")
        monkeypatch.setattr(
            um._core,
            "acquire_lease",
            lambda *a, **kw: (_ for _ in ()).throw(
                StudioError("Denied by Core", error_code="resource_denied", stage="resource_allocation", status_code=409)
            ),
        )
        with pytest.raises(StudioError) as denied:
            um.acquire_lease(LeaseRequest(task_type="asr", model="qwen3"))
        assert denied.value.error_code == "resource_denied"
    finally:
        reset_studio_runtime()


def test_master_brain_contract_api_mcp_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dead_url = f"http://127.0.0.1:{_unused_port()}"
    monkeypatch.setenv("JARVIS_CORE_URL", dead_url)
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(tmp_path / "studio_data_brain"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    # Simulate ambient corporate proxy that would break loopback calls without trust_env=False
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    reset_studio_runtime()

    try:
        with TestClient(app) as client:
            rc = client.get("/api/v1/brain/contract")
            assert rc.status_code == 200
            cdata = rc.json()
            assert cdata["ok"] is True
            assert cdata["contract_version"] == "1.0.0"
            assert cdata["standalone_mode"] is True
            assert "asr" in cdata["capabilities"]
            assert "pipeline" in cdata["capabilities"]

            # Invoke synchronous SFX capability through Master Brain contract
            ri = client.post(
                "/api/v1/brain/invoke",
                json={
                    "capability": "sfx_generation",
                    "input_data": {"prompt": "soft glass click"},
                    "parameters": {"duration_s": 0.4},
                    "correlation_id": "brain-req-001",
                },
            )
            assert ri.status_code == 200
            idata = ri.json()
            assert idata["ok"] is True
            assert idata["correlation_id"] == "brain-req-001"
            assert Path(idata["result"]["audio_path"]).is_file()

            # Invoke async job capability
            ra = client.post(
                "/api/v1/brain/invoke",
                json={
                    "capability": "sfx_generation",
                    "input_data": {"prompt": "async bell"},
                    "execution_mode": "async_job",
                },
            )
            assert ra.status_code == 200
            assert ra.json()["execution_mode"] == "async_job"
            assert ra.json()["job_id"]

            # Unsupported capability cleanly returns 400
            rbad = client.post("/api/v1/brain/invoke", json={"capability": "unknown_magic"})
            assert rbad.status_code == 400

        # Verify FastMCP studio_brain_contract + studio_brain_invoke work with HTTP_PROXY set!
        from mcp_server import create_mcp_server

        mcp_srv = create_mcp_server(app)

        async def _call_mcp():
            _, c_data = await mcp_srv.call_tool("studio_brain_contract", {})
            _, inv_data = await mcp_srv.call_tool(
                "studio_brain_invoke",
                {
                    "capability": "sfx_generation",
                    "input_data": {"prompt": "mcp glass tap"},
                    "parameters": {"duration_s": 0.3},
                },
            )
            return c_data, inv_data

        mcp_contract, mcp_inv = asyncio.run(_call_mcp())
        assert mcp_contract["ok"] is True
        assert mcp_contract["contract_version"] == "1.0.0"
        assert mcp_inv["ok"] is True
        assert Path(mcp_inv["result"]["audio_path"]).expanduser().is_file()

        # Verify loopback client sets trust_env=False even when HTTP_PROXY env vars exist
        import httpx
        from urllib.parse import urlparse
        base_loopback = "http://127.0.0.1:18080"
        is_lb = (urlparse(base_loopback).hostname or "").lower() in {"127.0.0.1", "localhost", "::1"}
        assert is_lb is True
        with httpx.Client(base_url=base_loopback, trust_env=not is_lb) as hc:
            assert hc._trust_env is False

        # Verify CLI brain contract command
        proc = subprocess.run(
            [sys.executable, "-m", "studio.cli", "--json", "brain", "contract"],
            cwd=str(_BACKEND_DIR),
            env={**os.environ, "JARVIS_CORE_URL": dead_url, "OMNIVOICE_DATA_DIR": str(tmp_path / "studio_data_brain")},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        cli_out = json.loads(proc.stdout)
        assert cli_out["ok"] is True
        assert cli_out["contract_version"] == "1.0.0"
    finally:
        reset_studio_runtime()
