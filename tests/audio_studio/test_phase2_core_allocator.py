"""Exhaustive Phase 2 integration tests for Jarvis Core central runtime allocator."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

AUDIO_ENGINE_ROOT = Path(__file__).resolve().parents[2]
JARVIS_ROOT = AUDIO_ENGINE_ROOT.parents[1]
CORE_ROOT = JARVIS_ROOT / "core"
CORE_EXE = CORE_ROOT / "bin" / "jarvis-core.exe"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _core_client(port: int, timeout: float = 10.0) -> httpx.Client:
    return httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=timeout)


@pytest.fixture()
def core_daemon(tmp_path: Path):
    """Launch an isolated jarvis-core.exe daemon on an ephemeral port using copied core root."""
    assert CORE_EXE.is_file(), f"Missing Core binary: {CORE_EXE}"
    test_core_root = tmp_path / "core"
    (test_core_root / "bin").mkdir(parents=True)
    (test_core_root / "state").mkdir(parents=True)
    (test_core_root / "logs").mkdir(parents=True)
    # Create a tiny test jarvis root so ModelScanner won't mutate global core/state,
    # while HardwareProbe still detects real nvidia-smi, toolchain, and Windows memory.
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
    deadline = time.monotonic() + 20.0
    ready = False
    with _core_client(port, timeout=2.0) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2)
                pytest.fail(f"jarvis-core.exe exited prematurely ({proc.returncode}): {out}\n{err}")
            try:
                r = client.get("/health")
                if r.status_code == 200 and r.json().get("ok"):
                    ready = True
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.15)
    assert ready, "Timed out waiting for isolated jarvis-core.exe test daemon"
    try:
        yield port, test_core_root
    finally:
        try:
            with _core_client(port, timeout=3.0) as client:
                client.post("/v1/runtime/stop-all", json={})
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_hardware_probe_and_toolchain_endpoints(core_daemon: tuple[int, Path]) -> None:
    port, _ = core_daemon
    with _core_client(port) as c:
        hw = c.get("/v1/system/hardware").json()
        assert hw["total_ram_mb"] > 4096
        assert hw["free_ram_mb"] > 0
        assert hw["total_pagefile_mb"] >= hw["total_ram_mb"]
        assert hw["free_pagefile_mb"] >= 0
        assert hw["usable_ram_budget_mb"] > 0
        if hw["usable_ram_budget_mb"] < 4096:
            import os
            import psutil

            proc = psutil.Process(os.getpid())
            pytest_rss_mb = (proc.memory_info().rss + sum(ch.memory_info().rss for ch in proc.children(recursive=True))) / (1024.0 * 1024.0)
            if hw["usable_ram_budget_mb"] + pytest_rss_mb >= 4096:
                pytest.skip(
                    f"Preceding in-process ML tests retain {pytest_rss_mb:.0f} MB RSS "
                    f"(usable_ram_budget_mb={hw['usable_ram_budget_mb']} < 4096; passes isolated)"
                )
            pytest.fail(
                f"Host genuinely has insufficient free RAM: usable_ram_budget_mb={hw['usable_ram_budget_mb']} "
                f"(even adding pytest_rss_mb={pytest_rss_mb:.0f} < 4096)"
            )
        assert hw["disk_free_gb"] > 0
        assert hw["disk_total_gb"] >= hw["disk_free_gb"]
        assert hw["policy_tier"] in {"T0", "T1", "T2", "T3", "T4"}
        assert isinstance(hw["policy_tier_summary"], str) and len(hw["policy_tier_summary"]) > 10
        assert isinstance(hw["compute_processes"], list)
        assert hw["committed_vram_mb"] == 0
        assert "bun" in hw["runtimes_available"]

        tc = c.get("/v1/toolchain").json()
        assert tc["ok"] is True
        assert tc["jarvis_root"]
        assert tc["core_root"]
        assert "bun_exe" in tc
        assert "uv_exe" in tc
        assert isinstance(tc["ffmpeg_ok"], bool)


def test_committed_vram_accounting_and_admission_gates(core_daemon: tuple[int, Path]) -> None:
    port, _ = core_daemon
    with _core_client(port) as c:
        hw0 = c.get("/v1/system/hardware").json()
        base_eff_vram = hw0["effective_free_vram_mb"]

        # Acquire a high-priority gpu-slot estimating 1800 MB VRAM
        r1 = c.post(
            "/v1/runtime/acquire",
            json={
                "module": "audio-engine",
                "engine": "gpu-slot",
                "model": "qwen3-asr",
                "priority": 80,
                "vram_est_mb": 1800,
                "ram_est_mb": 600,
            },
        )
        assert r1.status_code == 200
        l1 = r1.json()["lease_id"]
        hw1 = r1.json()["hardware"]
        assert hw1["committed_vram_mb"] >= 1800
        if hw0["nvidia_gpu_found"] and base_eff_vram > 1800:
            assert hw1["effective_free_vram_mb"] < base_eff_vram

        # Lower-priority job demanding huge VRAM cannot evict priority 80 -> 409 insufficient_vram
        if hw0["nvidia_gpu_found"]:
            r_vram = c.post(
                "/v1/runtime/acquire",
                json={
                    "module": "music-worker",
                    "engine": "gpu-slot",
                    "model": "ace-step-large",
                    "priority": 30,
                    "vram_est_mb": hw0["total_vram_mb"] + 2000,
                },
            )
            assert r_vram.status_code == 409
            assert r_vram.json()["code"] == "insufficient_vram"

        # Impossible RAM request rejected with 409 insufficient_ram
        r_ram = c.post(
            "/v1/runtime/acquire",
            json={
                "module": "heavy-job",
                "engine": "gpu-slot",
                "priority": 40,
                "min_ram_mb": 9999999,
            },
        )
        assert r_ram.status_code == 409
        assert r_ram.json()["code"] == "insufficient_ram"

        c.post("/v1/runtime/release", json={"lease_id": l1})


def test_p0_protection_and_cooperative_unload_callback(core_daemon: tuple[int, Path]) -> None:
    port, _ = core_daemon
    unload_calls: list[dict[str, Any]] = []

    class _UnloadHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            unload_calls.append(json.loads(raw))
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    cb_port = _free_port()
    srv = HTTPServer(("127.0.0.1", cb_port), _UnloadHandler)
    cb_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    cb_thread.start()

    try:
        with _core_client(port) as c:
            # 1. Register managed-worker with unload_url + restorable=true
            r1 = c.post(
                "/v1/runtime/acquire",
                json={
                    "module": "Portable_Agentic-dev-kit",
                    "engine": "managed-worker",
                    "model": "qwen3.5:9b",
                    "domain": "agentic-coding",
                    "priority": 60,
                    "vram_est_mb": 400,
                    "unload_url": f"http://127.0.0.1:{cb_port}/unload",
                    "restorable": True,
                },
            )
            assert r1.status_code == 200
            l1 = r1.json()["lease_id"]

            # 2. Acquire exclusive job (audio music mode) -> must cooperatively unload l1 and save snapshot
            r2 = c.post(
                "/v1/runtime/acquire",
                json={
                    "module": "audio-engine",
                    "engine": "gpu-slot",
                    "model": "ace-step-1.5",
                    "priority": 85,
                    "exclusive": True,
                    "vram_est_mb": 500,
                },
            )
            assert r2.status_code == 200
            l2 = r2.json()["lease_id"]
            assert l1 in r2.json()["evicted_leases"]
            snap_id = r2.json()["snapshot_id"]
            assert snap_id.startswith("snap-")
            assert len(unload_calls) == 1
            assert unload_calls[0]["lease_id"] == l1
            assert "evicted_for_audio-engine" in unload_calls[0]["reason"]

            # Inspect persisted snapshot endpoint
            snaps = c.get("/v1/runtime/snapshots").json()["snapshots"]
            assert any(s["snapshot_id"] == snap_id and s["status"] == "saved" for s in snaps)

            # Release l2 and confirm restorable_snapshot_ids points to snap_id
            rel2 = c.post("/v1/runtime/release", json={"lease_id": l2})
            assert rel2.status_code == 200
            assert snap_id in rel2.json()["restorable_snapshot_ids"]

            # 3. P0 lock check: telephony call priority 100 blocks exclusive music
            rp0 = c.post(
                "/v1/runtime/acquire",
                json={
                    "module": "audio-engine",
                    "engine": "gpu-slot",
                    "model": "live-call",
                    "priority": 100,
                    "protected_p0": True,
                    "vram_est_mb": 300,
                },
            )
            assert rp0.status_code == 200
            p0_id = rp0.json()["lease_id"]

            blocked = c.post(
                "/v1/runtime/acquire",
                json={
                    "module": "audio-engine",
                    "engine": "gpu-slot",
                    "model": "ace-step-1.5",
                    "priority": 85,
                    "exclusive": True,
                    "vram_est_mb": 300,
                },
            )
            assert blocked.status_code == 409
            assert blocked.json()["code"] == "busy_with_p0"

            c.post("/v1/runtime/release", json={"lease_id": p0_id})
    finally:
        srv.shutdown()
        srv.server_close()


def test_dead_pid_pruning_ttl_expiry_and_telemetry_report(core_daemon: tuple[int, Path]) -> None:
    port, _ = core_daemon
    dummy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        with _core_client(port) as c:
            # Register lease pointing to dummy worker pid
            r = c.post(
                "/v1/runtime/acquire",
                json={
                    "module": "audio-worker-tts",
                    "engine": "managed-worker",
                    "model": "kokoro-int8",
                    "priority": 70,
                    "worker_pid": dummy.pid,
                    "vram_est_mb": 200,
                    "ram_est_mb": 300,
                    "ttl_sec": 60,
                },
            )
            assert r.status_code == 200
            lid = r.json()["lease_id"]

            # Report actual + peak usage and verify high-watermark retention
            rep1 = c.post(
                "/v1/runtime/report",
                json={
                    "lease_id": lid,
                    "actual_vram_mb": 340,
                    "actual_ram_mb": 520,
                    "status": "busy",
                },
            )
            assert rep1.status_code == 200
            assert rep1.json()["lease"]["actual_vram_mb"] == 340
            assert rep1.json()["lease"]["peak_vram_mb"] == 340

            rep2 = c.post(
                "/v1/runtime/report",
                json={
                    "lease_id": lid,
                    "actual_vram_mb": 190,
                    "actual_ram_mb": 400,
                    "status": "idle",
                },
            )
            assert rep2.status_code == 200
            assert rep2.json()["lease"]["actual_vram_mb"] == 190
            assert rep2.json()["lease"]["peak_vram_mb"] == 340
            assert rep2.json()["lease"]["peak_ram_mb"] == 520

            # Kill dummy worker externally -> Core must prune dead PID lease automatically
            dummy.kill()
            dummy.wait(timeout=5)
            leases_after_kill = c.get("/v1/leases").json()["leases"]
            assert all(item["lease_id"] != lid for item in leases_after_kill)

            # Short TTL expiry test (5s floor)
            r_ttl = c.post(
                "/v1/runtime/acquire",
                json={
                    "module": "ttl-probe",
                    "engine": "gpu-slot",
                    "priority": 40,
                    "ttl_sec": 5,
                },
            )
            assert r_ttl.status_code == 200
            ttl_id = r_ttl.json()["lease_id"]
            assert any(item["lease_id"] == ttl_id for item in c.get("/v1/leases").json()["leases"])

            time.sleep(5.8)
            leases_after_ttl = c.get("/v1/leases").json()["leases"]
            assert all(item["lease_id"] != ttl_id for item in leases_after_ttl)
    finally:
        if dummy.poll() is None:
            dummy.kill()
            dummy.wait(timeout=5)


def test_snapshot_restore_api_and_boot_state_recovery(tmp_path: Path) -> None:
    """Verify Core saves snapshots of restorable managed-workers and handles /v1/runtime/restore + boot restore."""
    test_core_root = tmp_path / "core_boot"
    (test_core_root / "bin").mkdir(parents=True)
    (test_core_root / "state").mkdir(parents=True)
    (test_core_root / "logs").mkdir(parents=True)
    port = _free_port()

    def _spawn():
        return subprocess.Popen(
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

    proc = _spawn()
    try:
        with _core_client(port, timeout=5.0) as c:
            for _ in range(80):
                try:
                    if c.get("/health").status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(0.1)

            # Evict a gpu-slot restorable item and restore it cleanly via POST /v1/runtime/restore
            r1 = c.post(
                "/v1/runtime/acquire",
                json={
                    "module": "Portable_Agentic-dev-kit",
                    "engine": "gpu-slot",
                    "model": "dev-slot",
                    "priority": 60,
                    "vram_est_mb": 200,
                    "restorable": True,
                },
            )
            assert r1.status_code == 200

            r2 = c.post(
                "/v1/runtime/acquire",
                json={
                    "module": "audio-engine",
                    "engine": "gpu-slot",
                    "model": "ace-step",
                    "priority": 85,
                    "exclusive": True,
                    "vram_est_mb": 200,
                },
            )
            assert r2.status_code == 200
            snap_id = r2.json()["snapshot_id"]
            assert snap_id.startswith("snap-")

            c.post("/v1/runtime/release", json={"lease_id": r2.json()["lease_id"]})
            rest = c.post("/v1/runtime/restore", json={"snapshot_id": snap_id})
            assert rest.status_code == 200
            assert rest.json()["ok"] is True
            assert rest.json()["status"] == "restored"
            assert rest.json()["restored"][0]["module"] == "Portable_Agentic-dev-kit"

            leases = c.get("/v1/leases").json()["leases"]
            assert any(item["module"] == "Portable_Agentic-dev-kit" for item in leases)

        # Simulate Core crash/restart and confirm snapshots file persists on disk across boots
        proc.kill()
        proc.wait(timeout=5)

        port2 = _free_port()
        proc = subprocess.Popen(
            [
                str(CORE_EXE),
                "serve",
                "--port",
                str(port2),
                "--core-root",
                str(test_core_root),
                "--jarvis-root",
                str(JARVIS_ROOT),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        with _core_client(port2, timeout=5.0) as c2:
            for _ in range(80):
                try:
                    if c2.get("/health").status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(0.1)
            snaps2 = c2.get("/v1/runtime/snapshots").json()["snapshots"]
            assert any(s["snapshot_id"] == snap_id and s["status"] == "restored" for s in snaps2)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
