"""Exhaustive Phase 1 integration tests: /api/v1, CLI --json, Electron preservation, and headless crash recovery."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

_MOD_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = _MOD_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_api_v1_and_cli_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "studio_data"
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("OMNIVOICE_EAGER_STARTUP", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    from studio.api_v1 import reset_studio_runtime

    # Ensure fresh runtime bound to tmp data_dir if main was already imported
    import main as backend_main  # noqa: E402

    reset_studio_runtime()
    try:
        with TestClient(backend_main.app) as client:
            r_health = client.get("/api/v1/health")
            assert r_health.status_code == 200
            assert r_health.json()["ok"] is True

            r_ready = client.get("/api/v1/ready")
            assert r_ready.status_code == 200
            assert r_ready.json()["ready"] is True

            r_hw = client.get("/api/v1/hardware")
            assert r_hw.status_code == 200
            assert r_hw.json()["hardware"]["tier"] in {"T0", "T1", "T2", "T3", "T4"}

            r_caps = client.get("/api/v1/capabilities")
            assert r_caps.status_code == 200
            assert "headless" in r_caps.json()["modes"]

            r_models = client.get("/api/v1/models")
            assert r_models.status_code == 200
            assert r_models.json()["count"] >= 1

            # OpenAPI includes /api/v1 routes and preserves upstream /health
            oapi = client.get("/openapi.json").json()
            assert "/api/v1/jobs" in oapi["paths"]
            assert "/health" in oapi["paths"]

            # Multipart streaming upload + metadata + streaming download
            payload = b"RIFF\x24\x00\x00\x00WAVEfmt test-stream-data"
            r_up = client.post(
                "/api/v1/artifacts/upload",
                files={"file": ("sample.wav", payload, "audio/wav")},
            )
            assert r_up.status_code == 200
            art = r_up.json()["artifact"]
            aid = art["artifact_id"]
            assert art["sha256"] == hashlib.sha256(payload).hexdigest()

            r_meta = client.get(f"/api/v1/artifacts/{aid}")
            assert r_meta.status_code == 200
            assert r_meta.json()["artifact"]["uri"] == art["uri"]

            r_dl = client.get(f"/api/v1/artifacts/{aid}/download")
            assert r_dl.status_code == 200
            assert r_dl.content == payload

            # Submit async job & poll completion
            r_job = client.post(
                "/api/v1/jobs",
                json={"task_type": "noop", "input": {"artifact_id": aid}, "idempotency_key": "api-idem-1"},
            )
            assert r_job.status_code == 200
            jid = r_job.json()["job"]["job_id"]

            deadline = time.monotonic() + 5.0
            final_job = None
            while time.monotonic() < deadline:
                rj = client.get(f"/api/v1/jobs/{jid}").json()["job"]
                if rj["status"] == "COMPLETED":
                    final_job = rj
                    break
                time.sleep(0.05)
            assert final_job is not None
            assert final_job["result"]["echo"]["artifact_id"] == aid

            # Idempotency conflict returns structured error
            r_conflict = client.post(
                "/api/v1/jobs",
                json={"task_type": "noop", "input": {"artifact_id": "other"}, "idempotency_key": "api-idem-1"},
            )
            assert r_conflict.status_code == 409
            assert r_conflict.json()["error_code"] == "idempotency_conflict"
            assert r_conflict.json()["retryable"] is False

            # Submit cancellable sleep job & cancel it
            r_sleep = client.post(
                "/api/v1/jobs",
                json={"task_type": "sleep_cancelable", "parameters": {"duration_s": 5.0}},
            )
            assert r_sleep.status_code == 200
            sid = r_sleep.json()["job"]["job_id"]
            time.sleep(0.1)
            r_cancel = client.post(f"/api/v1/jobs/{sid}/cancel")
            assert r_cancel.status_code == 200

            deadline = time.monotonic() + 5.0
            cancelled_job = None
            while time.monotonic() < deadline:
                sj = client.get(f"/api/v1/jobs/{sid}").json()["job"]
                if sj["status"] == "CANCELLED":
                    cancelled_job = sj
                    break
                time.sleep(0.05)
            assert cancelled_job is not None

            # Events stream recorded lifecycle
            ev_resp = client.get(f"/api/v1/jobs/{jid}/events")
            assert ev_resp.status_code == 200
            assert len(ev_resp.json()["events"]) >= 5
    finally:
        reset_studio_runtime()


def test_cli_json_commands(tmp_path: Path) -> None:
    data_dir = tmp_path / "cli_data"
    env = {
        **os.environ,
        "OMNIVOICE_DATA_DIR": str(data_dir),
        "OMNIVOICE_PORT": str(_free_port()),
        "HF_HUB_OFFLINE": "1",
    }
    py = sys.executable

    for args in (
        ["-m", "backend.studio.cli", "doctor", "--json"],
        ["-m", "backend.studio.cli", "hardware", "--json"],
        ["-m", "backend.studio.cli", "models", "list", "--json"],
        ["-m", "backend.studio.cli", "models", "status", "--json"],
        ["-m", "backend.studio.cli", "models", "recommend", "--json"],
    ):
        proc = subprocess.run([py, *args], cwd=str(_MOD_ROOT), env=env, capture_output=True, text=True, timeout=25)
        assert proc.returncode == 0, proc.stderr or proc.stdout
        parsed = json.loads(proc.stdout)
        assert parsed["ok"] is True

    # Unsupported benchmark suite exits with structured JSON code 2
    stub = subprocess.run(
        [py, "-m", "backend.studio.cli", "benchmark", "run", "nonexistent_suite", "--json"],
        cwd=str(_MOD_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert stub.returncode == 2
    assert json.loads(stub.stdout)["error_code"] == "unsupported_benchmark_suite"


def test_headless_process_restart_recovers_jobs(tmp_path: Path) -> None:
    data_dir = tmp_path / "headless_restart_data"
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "OMNIVOICE_DATA_DIR": str(data_dir),
        "OMNIVOICE_PORT": str(port),
        "OMNIVOICE_BIND_HOST": "127.0.0.1",
        "OMNIVOICE_EAGER_STARTUP": "1",
        "HF_HUB_OFFLINE": "1",
    }

    spawn_idx = 0

    def _spawn() -> subprocess.Popen[str]:
        nonlocal spawn_idx
        spawn_idx += 1
        log_fh = open(tmp_path / f"headless_{spawn_idx}.log", "w", encoding="utf-8")
        return subprocess.Popen(
            [sys.executable, "-m", "backend.studio.headless_host", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
            cwd=str(_MOD_ROOT),
            env=env,
            stdout=log_fh,
            stderr=log_fh,
            text=True,
        )

    def _wait_ready(proc: subprocess.Popen[str]) -> None:
        deadline = time.monotonic() + 60.0
        with httpx.Client(trust_env=False, timeout=5.0) as client:
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    log_txt = (tmp_path / f"headless_{spawn_idx}.log").read_text(encoding="utf-8", errors="ignore")
                    raise RuntimeError(f"Headless host exited early ({proc.returncode}):\n{log_txt}")
                try:
                    r = client.get(f"{base}/api/v1/ready")
                    if r.status_code == 200 and r.json().get("ready"):
                        return
                except Exception:
                    pass
                time.sleep(0.25)
        raise TimeoutError("Headless host failed to become ready")

    p1 = _spawn()
    job_id = ""
    try:
        _wait_ready(p1)
        with httpx.Client(trust_env=False, timeout=5.0) as client:
            r = client.post(
                f"{base}/api/v1/jobs",
                json={"task_type": "sleep_cancelable", "parameters": {"duration_s": 25.0}},
            )
            assert r.status_code == 200
            job_id = r.json()["job"]["job_id"]
            # Wait until running
            for _ in range(40):
                st = client.get(f"{base}/api/v1/jobs/{job_id}").json()["job"]["status"]
                if st == "RUNNING":
                    break
                time.sleep(0.05)
        # Hard-kill the headless server mid-job
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p1.pid)], capture_output=True)
        else:
            p1.kill()
        p1.wait(timeout=10)
    finally:
        if p1.poll() is None:
            p1.kill()

    # Restart against the same OMNIVOICE_DATA_DIR and verify recovery
    p2 = _spawn()
    try:
        _wait_ready(p2)
        with httpx.Client(trust_env=False, timeout=3.0) as client:
            rec = client.get(f"{base}/api/v1/jobs/{job_id}").json()["job"]
        assert rec["status"] == "FAILED"
        assert rec["error_code"] == "interrupted_by_restart"
        assert rec["retryable"] is True
    finally:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p2.pid)], capture_output=True)
        else:
            p2.kill()
        p2.wait(timeout=10)
