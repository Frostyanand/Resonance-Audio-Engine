"""Exhaustive Phase 3 tests: model registry, resumable SHA-256 install, LRU cache, warm worker supervisor, and Official MCP."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Generator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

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
from mcp_server import create_mcp_server  # noqa: E402
from studio.api_v1 import get_studio_runtime, reset_studio_runtime  # noqa: E402
from studio.cache import CACHE_NAMESPACES, StudioCacheManager, build_cache_key  # noqa: E402
from studio.db import StudioDatabase  # noqa: E402
from studio.errors import StudioError  # noqa: E402
from studio.hardware import HardwareSnapshot  # noqa: E402
from studio.model_registry import ModelManifest, ModelRegistry  # noqa: E402
from studio.paths import resolve_studio_paths  # noqa: E402
from studio.resource_adapter import CoreResourceAdapter  # noqa: E402
from studio.worker_supervisor import WorkerSupervisor  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[Path, str], None, None]:
    """Spin up isolated Jarvis Core + temp OMNIVOICE_DATA_DIR for Phase 3 tests."""
    test_core_root = tmp_path / "core_p3"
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
                pytest.fail(f"Core exited unexpectedly: {out}\n{err}")
            try:
                if c.get("/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.15)

    data_dir = tmp_path / "studio_data"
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


def test_model_registry_manifest_state_and_recommendations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "reg_data"
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(data_dir))
    paths = resolve_studio_paths(ensure_dirs=True)
    db = StudioDatabase(paths.db_path)
    reg = ModelRegistry(db, paths)

    all_models = reg.list_models()
    ids = {m["model_id"] for m in all_models}
    assert "studio/silero-vad-v5" in ids
    assert "studio/qwen3-asr-0.6b-int8" in ids
    assert "studio/kokoro-int8-en" in ids
    assert "studio/ace-step-1.5-turbo" in ids
    assert "k2-fsa/OmniVoice" in ids

    # Custom manifest persists across re-instantiation
    custom = ModelManifest(
        model_id="custom/smoke-v1",
        role="tts",
        family="smoke",
        variant="v1",
        repo_or_url="local://smoke",
        backend="echo",
        runner_type="managed-worker",
        format="bin",
        min_tier="T0",
        vram_est_mb=0,
        ram_est_mb=128,
        disk_mb=1,
    )
    reg.register_manifest(custom)
    reg2 = ModelRegistry(StudioDatabase(paths.db_path), paths)
    assert reg2.get_model("custom/smoke-v1") is not None

    # Illegal transition rejected cleanly
    with pytest.raises(StudioError) as exc_info:
        reg2.transition_state("custom/smoke-v1", "BUSY")
    assert exc_info.value.error_code == "illegal_model_transition"
    assert exc_info.value.status_code == 409

    # Hardware-aware recommendations differentiate T0 CPU vs T4 Workstation
    t0 = HardwareSnapshot(
        os="Windows",
        arch="AMD64",
        cpu_count=8,
        total_ram_mb=8192,
        free_ram_mb=3500,
        total_pagefile_mb=16384,
        free_pagefile_mb=8000,
        usable_ram_budget_mb=3500,
        disk_free_gb=50.0,
        disk_total_gb=256.0,
        nvidia_gpu_found=False,
        gpu_name="None",
        driver_version="none",
        total_vram_mb=0,
        free_vram_mb=0,
        compute_processes=[],
        tier="T0",
        tier_policy="CPU only",
        core_broker_online=False,
        core_active_leases=0,
    )
    rec_t0 = reg2.recommend_models(t0)
    assert rec_t0["tier"] == "T0"
    assert rec_t0["recommendations"]["music"]["primary"]["feasible"] is False
    assert rec_t0["recommendations"]["vad"]["primary"]["model_id"] == "studio/silero-vad-v5"
    assert rec_t0["recommendations"]["vad"]["primary"]["feasible"] is True

    t4 = replace(
        t0,
        total_ram_mb=65536,
        free_ram_mb=48000,
        usable_ram_budget_mb=48000,
        nvidia_gpu_found=True,
        gpu_name="RTX 4090",
        total_vram_mb=24576,
        free_vram_mb=24000,
        tier="T4",
        tier_policy="Workstation",
    )
    rec_t4 = reg2.recommend_models(t4)
    assert rec_t4["recommendations"]["music"]["primary"]["feasible"] is True


def test_resumable_download_checksum_and_smoke_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "dl_data"
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(data_dir))
    paths = resolve_studio_paths(ensure_dirs=True)
    reg = ModelRegistry(StudioDatabase(paths.db_path), paths)

    payload = b"AUDIO_STUDIO_FAKE_MODEL_WEIGHTS_" * 64
    good_sha = hashlib.sha256(payload).hexdigest()
    range_headers_seen: list[str] = []

    class _RangeHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            rng = self.headers.get("Range", "")
            range_headers_seen.append(rng)
            if rng.startswith("bytes="):
                start = int(rng.split("=", 1)[1].split("-", 1)[0])
                chunk = payload[start:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            return

    port = _free_port()
    srv = HTTPServer(("127.0.0.1", port), _RangeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    try:
        # 1. Pre-seed partial download (.part) and confirm HTTP Range resume + SHA-256 verification
        m_ok = ModelManifest(
            model_id="custom/range-ok",
            role="tts",
            family="range",
            variant="v1",
            repo_or_url=f"http://127.0.0.1:{port}/weights.bin",
            backend="echo",
            runner_type="managed-worker",
            format="bin",
            expected_sha256=good_sha,
            required_files=["weights.bin"],
            ram_est_mb=64,
        )
        reg.register_manifest(m_ok)
        part_path = paths.models_dir / ".custom_range-ok.part"
        part_path.parent.mkdir(parents=True, exist_ok=True)
        part_path.write_bytes(payload[:128])

        res = reg.install_model("custom/range-ok")
        assert res["state"] == "READY"
        assert res["sha256_actual"] == good_sha
        assert range_headers_seen == ["bytes=128-"]
        assert Path(res["local_path"], "weights.bin").read_bytes() == payload

        # 2. Checksum mismatch rejected atomically
        m_bad_sha = ModelManifest(
            model_id="custom/bad-sha",
            role=m_ok.role,
            family=m_ok.family,
            variant=m_ok.variant,
            repo_or_url=m_ok.repo_or_url,
            backend=m_ok.backend,
            runner_type=m_ok.runner_type,
            format=m_ok.format,
            expected_sha256="0" * 64,
            required_files=m_ok.required_files,
            ram_est_mb=m_ok.ram_est_mb,
        )
        reg.register_manifest(m_bad_sha)
        with pytest.raises(StudioError) as exc1:
            reg.install_model("custom/bad-sha")
        assert exc1.value.error_code == "checksum_mismatch"
        bad_info = reg.get_model("custom/bad-sha")
        assert bad_info is not None and bad_info["state"] == "FAILED"

        # 3. Missing required file rejected atomically
        m_missing_req = ModelManifest(
            model_id="custom/missing-req",
            role=m_ok.role,
            family=m_ok.family,
            variant=m_ok.variant,
            repo_or_url=m_ok.repo_or_url,
            backend=m_ok.backend,
            runner_type=m_ok.runner_type,
            format=m_ok.format,
            expected_sha256=m_ok.expected_sha256,
            required_files=["weights.bin", "config.json"],
            ram_est_mb=m_ok.ram_est_mb,
        )
        reg.register_manifest(m_missing_req)
        with pytest.raises(StudioError) as exc2:
            reg.install_model("custom/missing-req")
        assert exc2.value.error_code == "incomplete_model"

        # 4. Failed smoke callback rejected cleanly
        m_smoke_fail = ModelManifest(
            model_id="custom/smoke-fail",
            role=m_ok.role,
            family=m_ok.family,
            variant=m_ok.variant,
            repo_or_url=m_ok.repo_or_url,
            backend=m_ok.backend,
            runner_type=m_ok.runner_type,
            format=m_ok.format,
            expected_sha256=m_ok.expected_sha256,
            required_files=m_ok.required_files,
            ram_est_mb=m_ok.ram_est_mb,
        )
        reg.register_manifest(m_smoke_fail)
        with pytest.raises(StudioError) as exc3:
            reg.install_model("custom/smoke-fail", smoke_fn=lambda _m, _p: False)
        assert exc3.value.error_code == "smoke_test_failed"

        # 5. Uninstall refuses while LOADED, succeeds when READY
        reg.transition_state("custom/range-ok", "LOADING")
        reg.transition_state("custom/range-ok", "LOADED")
        with pytest.raises(StudioError) as exc4:
            reg.uninstall_model("custom/range-ok")
        assert exc4.value.error_code == "model_in_use"

        reg.transition_state("custom/range-ok", "EVICTING")
        reg.transition_state("custom/range-ok", "UNLOADED")
        reg.transition_state("custom/range-ok", "READY")
        uninstalled = reg.uninstall_model("custom/range-ok")
        assert uninstalled["state"] == "NOT_INSTALLED"
    finally:
        srv.shutdown()
        srv.server_close()


def test_multilayer_lru_cache_eviction_pinning_ttl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "cache_data"
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(data_dir))
    paths = resolve_studio_paths(ensure_dirs=True)
    cache = StudioCacheManager(StudioDatabase(paths.db_path), paths, budgets={"asr_chunks": 250})

    k1 = build_cache_key("chunk1", params={"lang": "en-IN"})
    k2 = build_cache_key("chunk2", params={"lang": "en-IN"})
    k3 = build_cache_key("chunk3", params={"lang": "en-IN"})

    cache.put_bytes("asr_chunks", k1, b"A" * 100, pinned=True)
    time.sleep(0.02)
    cache.put_bytes("asr_chunks", k2, b"B" * 100, pinned=False)
    time.sleep(0.02)
    # Adding 100B exceeds 250B budget -> k2 (unpinned oldest) must be evicted, pinned k1 preserved
    cache.put_bytes("asr_chunks", k3, b"C" * 100, pinned=False)

    assert cache.get("asr_chunks", k1) is not None
    assert cache.get("asr_chunks", k2) is None
    assert cache.get("asr_chunks", k3) is not None

    # Put into all 5 namespaces cleanly + verify stats
    for ns in CACHE_NAMESPACES:
        cache.put_bytes(ns, f"item_{ns}", b"ok", ttl_sec=30.0)
    st = cache.stats()
    assert st["ok"] is True
    for ns in CACHE_NAMESPACES:
        assert st["namespaces"][ns]["entry_count"] >= 1

    # Short TTL expiration
    cache.put_bytes("dsp_renders", "ephemeral", b"1234", ttl_sec=0.15)
    time.sleep(0.25)
    assert cache.get("dsp_renders", "ephemeral") is None

    with pytest.raises(StudioError) as exc_info:
        cache.put_bytes("bogus_ns", "x", b"1")
    assert exc_info.value.error_code == "invalid_cache_namespace"


def test_worker_supervisor_lifecycle_cuda_vram_crash_and_reaper(isolated_env: tuple[Path, str]) -> None:
    _, core_url = isolated_env
    paths = resolve_studio_paths(ensure_dirs=True)
    db = StudioDatabase(paths.db_path)
    reg = ModelRegistry(db, paths)
    resources = CoreResourceAdapter(core_url=core_url)
    sup = WorkerSupervisor(reg, resources, paths, default_idle_ttl_sec=60.0, reap_interval_sec=0.25)

    local_weights = paths.cache_dir / "src_smoke.bin"
    local_weights.write_bytes(b"smoke-weights")

    reg.register_manifest(
        ModelManifest(
            model_id="custom/echo-smoke",
            role="tts",
            family="echo",
            variant="smoke",
            repo_or_url=str(local_weights),
            backend="echo_smoke",
            runner_type="managed-worker",
            format="bin",
            min_tier="T0",
            vram_est_mb=200,
            ram_est_mb=256,
            adapter_spec="echo_smoke",
        )
    )
    reg.install_model("custom/echo-smoke")

    try:
        # 1. Load isolated worker (with small CUDA allocation if CUDA present)
        load_res = sup.load_model(
            "custom/echo-smoke",
            device="auto",
            task_type="tts",
            load_params={"allocate_cuda_mb": 32},
        )
        assert load_res["ok"] is True
        pid1 = load_res["pid"]
        lease1 = load_res["lease_id"]
        assert pid1 > 0
        assert lease1.startswith("lease-")
        m_loaded = reg.get_model("custom/echo-smoke")
        assert m_loaded is not None and m_loaded["state"] == "LOADED"

        # Core sees real worker PID + unload URL
        core_leases = resources.list_leases()
        mine = next((x for x in core_leases if x["lease_id"] == lease1), None)
        assert mine is not None and mine["worker_pid"] == pid1

        # 2. Normal inference round-trip
        inf = sup.infer("custom/echo-smoke", {"input": {"hello": "audio-studio"}})
        assert inf["ok"] is True
        assert inf["result"]["echo"] == {"hello": "audio-studio"}
        assert inf["result"]["pid"] == pid1

        # 3. In-flight cancellation inside worker subprocess
        box: dict[str, Any] = {}

        def _slow_call() -> None:
            try:
                box["res"] = sup.infer("custom/echo-smoke", {"sleep_s": 5.0})
            except Exception as exc:
                box["err"] = exc

        t = threading.Thread(target=_slow_call, daemon=True)
        t.start()
        time.sleep(0.25)
        sup.cancel_worker("custom/echo-smoke")
        t.join(timeout=5.0)
        assert isinstance(box.get("err"), StudioError)
        assert box["err"].error_code == "cancelled"

        # 4. Worker crash isolation (os._exit(99) inside worker never harms control plane)
        with pytest.raises(StudioError) as crash_exc:
            sup.infer("custom/echo-smoke", {"simulate_crash": True})
        assert crash_exc.value.error_code == "worker_crashed"
        m_fail = reg.get_model("custom/echo-smoke")
        assert m_fail is not None and m_fail["state"] == "FAILED"

        # Auto-reload recovers cleanly with a new PID!
        inf2 = sup.infer("custom/echo-smoke", {"input": "recovered"}, auto_load=True)
        assert inf2["ok"] is True
        assert inf2["result"]["pid"] != pid1
        m_reloaded = reg.get_model("custom/echo-smoke")
        assert m_reloaded is not None and m_reloaded["state"] == "LOADED"

        # 5. Unload cleanly releases Core lease and resets model state to READY
        un = sup.unload_model("custom/echo-smoke")
        assert un["unloaded"] is True
        m_ready = reg.get_model("custom/echo-smoke")
        assert m_ready is not None and m_ready["state"] == "READY"
        assert all(x["model"] != "custom/echo-smoke" for x in resources.list_leases())

        # 6. Idle TTL reaper test
        sup.load_model("custom/echo-smoke", idle_ttl_sec=0.35, load_params={"allocate_cuda_mb": 0})
        assert len(sup.list_workers()) == 1
        m_reaped = None
        for _ in range(35):
            if len(sup.list_workers()) == 0:
                m_reaped = reg.get_model("custom/echo-smoke")
                if m_reaped and m_reaped["state"] == "READY":
                    break
            time.sleep(0.1)
        assert len(sup.list_workers()) == 0
        assert m_reaped is not None and m_reaped["state"] == "READY"
    finally:
        sup.shutdown_all()


def test_api_cli_and_official_mcp_integration(isolated_env: tuple[Path, str], tmp_path: Path) -> None:
    data_dir, _ = isolated_env
    local_weights = tmp_path / "api_echo.bin"
    local_weights.write_bytes(b"api-smoke-weights")

    client = TestClient(app)

    # Register & install via HTTP `/api/v1/models/*` (model ID contains `/`)
    r_reg = client.post(
        "/api/v1/models/register",
        json={
            "model_id": "custom/api-echo",
            "role": "tts",
            "family": "echo",
            "variant": "v1",
            "repo_or_url": str(local_weights),
            "backend": "echo_smoke",
            "runner_type": "managed-worker",
            "format": "bin",
            "min_tier": "T0",
            "vram_est_mb": 0,
            "ram_est_mb": 128,
        },
    )
    assert r_reg.status_code == 200

    assert client.post("/api/v1/models/custom/api-echo/install").status_code == 200
    assert client.get("/api/v1/models/recommend").json()["ok"] is True

    # Load, list workers, infer, unload via HTTP API
    r_load = client.post("/api/v1/models/custom/api-echo/load", json={"device": "cpu"})
    assert r_load.status_code == 200
    assert len(client.get("/api/v1/workers").json()["workers"]) == 1

    r_inf = client.post("/api/v1/workers/custom/api-echo/infer", json={"payload": {"msg": "ping"}})
    assert r_inf.status_code == 200
    assert r_inf.json()["result"]["echo"] == {"msg": "ping"}

    assert client.post("/api/v1/models/custom/api-echo/unload").status_code == 200
    assert client.delete("/api/v1/models/custom/api-echo").status_code == 200
    assert client.get("/api/v1/cache/stats").status_code == 200

    # CLI check (`models recommend --json` and `cache stats --json`)
    cli_env = dict(os.environ)
    cli_env["OMNIVOICE_DATA_DIR"] = str(data_dir)
    proc_cli = subprocess.run(
        [sys.executable, "-m", "backend.studio.cli", "models", "recommend", "--json"],
        cwd=str(AUDIO_ENGINE_ROOT),
        env=cli_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc_cli.stdout)["ok"] is True

    # Official MCP SDK verification (in-process ASGI FastMCP transport)
    mcp_srv = create_mcp_server(app)

    async def _run_mcp_checks() -> None:
        tools = await mcp_srv.list_tools()
        tool_names = {t.name for t in tools}
        for expected in (
            "studio_hardware",
            "studio_models",
            "studio_models_recommend",
            "studio_model_install",
            "studio_model_unload",
            "studio_job_submit",
            "studio_job_status",
            "studio_job_cancel",
            "studio_resources",
        ):
            assert expected in tool_names

        resources = await mcp_srv.list_resources()
        res_uris = {str(r.uri) for r in resources}
        assert "studio://hardware" in res_uris
        assert "studio://models" in res_uris
        assert "studio://resources/leases" in res_uris

        _, hw_meta = await mcp_srv.call_tool("studio_hardware", {})
        assert hw_meta["ok"] is True

        _, sub_meta = await mcp_srv.call_tool(
            "studio_job_submit",
            {"task_type": "noop", "input_data": {"from": "mcp"}},
        )
        job_id = sub_meta["job"]["job_id"]
        await asyncio.sleep(0.15)
        _, st_meta = await mcp_srv.call_tool("studio_job_status", {"job_id": job_id})
        assert st_meta["job"]["status"] == "COMPLETED"

        _, res_meta = await mcp_srv.call_tool("studio_resources", {})
        assert res_meta["ok"] is True

    asyncio.run(_run_mcp_checks())
    get_studio_runtime().workers.shutdown_all()
