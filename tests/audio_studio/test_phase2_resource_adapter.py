"""Exhaustive Phase 2 tests for CoreResourceAdapter and Audio Studio resource APIs."""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from collections.abc import Generator
from pathlib import Path

import httpx
import pytest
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
from studio.resource_adapter import (  # noqa: E402
    CoreResourceAdapter,
    LeaseRequest,
    resolve_workload_policy,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def isolated_core_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[str, None, None]:
    """Start an isolated Core daemon and configure JARVIS_CORE_URL + temp OMNIVOICE_DATA_DIR."""
    test_core_root = tmp_path / "core_adapter_test"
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
    with httpx.Client(base_url=core_url, trust_env=False, timeout=2.0) as client:
        for _ in range(100):
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2)
                pytest.fail(f"jarvis-core exited prematurely: {out}\n{err}")
            try:
                if client.get("/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.15)

    monkeypatch.setenv("JARVIS_CORE_URL", core_url)
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(tmp_path / "studio_data"))
    monkeypatch.setenv("OMNIVOICE_EAGER_STARTUP", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    reset_studio_runtime()
    try:
        yield core_url
    finally:
        reset_studio_runtime()
        try:
            with httpx.Client(base_url=core_url, trust_env=False, timeout=2.0) as client:
                client.post("/v1/runtime/stop-all", json={})
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_workload_priority_matrix_and_tier_exclusivity() -> None:
    call_p = resolve_workload_policy("telephony_call", tier="T1")
    conv_p = resolve_workload_policy("live_conversation", tier="T1")
    speech_p = resolve_workload_policy("interactive_speech", tier="T1")
    fg_p = resolve_workload_policy("foreground_job", tier="T1")
    mtg_p = resolve_workload_policy("meeting_transcription", tier="T1")
    enh_p = resolve_workload_policy("enhancement", tier="T1")
    music_t1 = resolve_workload_policy("music_generation", tier="T1")
    music_t4 = resolve_workload_policy("music_generation", tier="T4")

    assert call_p.priority == 100 and call_p.protected_p0 is True
    assert conv_p.priority == 95 and conv_p.protected_p0 is True
    assert speech_p.priority == 90
    assert fg_p.priority == 70
    assert mtg_p.priority == 50
    assert enh_p.priority == 40
    assert music_t1.exclusive is True and music_t1.priority == 85
    assert music_t4.exclusive is False and music_t4.priority == 30


def test_adapter_unreachable_core_fails_cleanly() -> None:
    dead_port = _free_port()
    adapter = CoreResourceAdapter(core_url=f"http://127.0.0.1:{dead_port}", timeout_sec=1.0)
    assert adapter.is_core_online() is False
    with pytest.raises(StudioError) as exc_info:
        adapter.acquire_lease(LeaseRequest(task_type="tts", vram_est_mb=200))
    assert exc_info.value.error_code == "core_unavailable"
    assert exc_info.value.status_code == 503


def test_adapter_lease_heartbeat_report_and_context_cleanup(isolated_core_url: str) -> None:
    adapter = CoreResourceAdapter(core_url=isolated_core_url)
    assert adapter.is_core_online() is True

    ticks = 0

    def _telemetry() -> dict[str, int]:
        nonlocal ticks
        ticks += 1
        return {"actual_vram_mb": 420 + ticks, "actual_ram_mb": 650}

    with adapter.acquire_context(
        LeaseRequest(task_type="tts", model="kokoro", vram_est_mb=300, restorable=False),
        heartbeat_sec=0.25,
    ) as lease:
        adapter.stop_heartbeat(lease.lease_id)
        adapter.start_heartbeat(lease, interval_sec=0.25, telemetry_fn=_telemetry)
        time.sleep(0.75)

        leases = adapter.list_leases()
        mine = next((x for x in leases if x["lease_id"] == lease.lease_id), None)
        assert mine is not None
        assert mine["priority"] == 90
        assert mine["peak_vram_mb"] >= 421

        rep = adapter.report_usage(lease.lease_id, actual_vram_mb=512, status="busy")
        assert rep["lease"]["peak_vram_mb"] == 512

    # Clean context exit must release lease from Core automatically
    assert all(x["lease_id"] != lease.lease_id for x in adapter.list_leases())


def test_api_resources_endpoints_and_job_contention_wait_and_deny(isolated_core_url: str) -> None:
    client = TestClient(app)
    adapter = get_studio_runtime().resources

    # Resource control-plane endpoints respond cleanly
    r_leases = client.get("/api/v1/resources/leases")
    assert r_leases.status_code == 200 and r_leases.json()["ok"] is True
    assert client.get("/api/v1/resources/toolchain").status_code == 200
    assert client.get("/api/v1/resources/snapshots").status_code == 200

    # Hold a P0 protected lease so exclusive music jobs conflict
    p0 = adapter.acquire_lease(
        LeaseRequest(task_type="telephony_call", model="live-call", vram_est_mb=250)
    )
    try:
        # 1. Immediate failure when wait_timeout_sec=0 -> RESOURCE_DENIED
        r_deny = client.post(
            "/api/v1/jobs",
            json={
                "task_type": "core_lease_probe",
                "parameters": {
                    "workload_type": "music_generation",
                    "exclusive": True,
                    "vram_est_mb": 200,
                    "wait_timeout_sec": 0.0,
                },
            },
        )
        assert r_deny.status_code == 200
        deny_id = r_deny.json()["job"]["job_id"]
        for _ in range(60):
            j = client.get(f"/api/v1/jobs/{deny_id}").json()["job"]
            if j["status"] == "RESOURCE_DENIED":
                break
            time.sleep(0.05)
        assert j["status"] == "RESOURCE_DENIED"
        assert j["error_code"] == "resource_denied"

        # 2. Contention wait -> transitions WAITING_FOR_RESOURCES, then completes when P0 releases!
        r_wait = client.post(
            "/api/v1/jobs",
            json={
                "task_type": "core_lease_probe",
                "parameters": {
                    "workload_type": "music_generation",
                    "exclusive": True,
                    "vram_est_mb": 200,
                    "wait_timeout_sec": 6.0,
                    "hold_s": 0.05,
                },
            },
        )
        assert r_wait.status_code == 200
        wait_id = r_wait.json()["job"]["job_id"]

        saw_waiting = False
        for _ in range(40):
            j = client.get(f"/api/v1/jobs/{wait_id}").json()["job"]
            if j["status"] == "WAITING_FOR_RESOURCES":
                saw_waiting = True
                break
            time.sleep(0.05)
        assert saw_waiting, f"Expected WAITING_FOR_RESOURCES state; got {j['status']}"

        # Release P0 lease -> queued job should unblock and finish!
        adapter.release_lease(p0.lease_id)
        for _ in range(80):
            j = client.get(f"/api/v1/jobs/{wait_id}").json()["job"]
            if j["status"] == "COMPLETED":
                break
            time.sleep(0.05)
        assert j["status"] == "COMPLETED", f"Expected COMPLETED after P0 release; got {j}"

        events = client.get(f"/api/v1/jobs/{wait_id}/events").json()["events"]
        statuses = [e["status"] for e in events]
        assert "WAITING_FOR_RESOURCES" in statuses
        assert "COMPLETED" in statuses

        # 3. Cancel job while blocked in WAITING_FOR_RESOURCES -> CANCELLED cleanly
        p0_2 = adapter.acquire_lease(
            LeaseRequest(task_type="telephony_call", model="live-call-2", vram_est_mb=250)
        )
        r_can = client.post(
            "/api/v1/jobs",
            json={
                "task_type": "core_lease_probe",
                "parameters": {
                    "workload_type": "music_generation",
                    "exclusive": True,
                    "vram_est_mb": 200,
                    "wait_timeout_sec": 10.0,
                },
            },
        )
        can_id = r_can.json()["job"]["job_id"]
        for _ in range(40):
            j = client.get(f"/api/v1/jobs/{can_id}").json()["job"]
            if j["status"] == "WAITING_FOR_RESOURCES":
                break
            time.sleep(0.05)
        assert j["status"] == "WAITING_FOR_RESOURCES"

        res_cancel = client.post(f"/api/v1/jobs/{can_id}/cancel")
        assert res_cancel.status_code == 200
        for _ in range(40):
            j = client.get(f"/api/v1/jobs/{can_id}").json()["job"]
            if j["status"] == "CANCELLED":
                break
            time.sleep(0.05)
        assert j["status"] == "CANCELLED"
        adapter.release_lease(p0_2.lease_id)
    finally:
        adapter.release_all_local(unload=False)
