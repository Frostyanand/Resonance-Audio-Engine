"""Phase 8 tests: Distributed multi-node DAG execution, HMAC auth, chunked SHA-256 transfer & failover."""

from __future__ import annotations

import asyncio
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

AUDIO_ENGINE_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = AUDIO_ENGINE_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from main import app  # noqa: E402
from studio.api_v1 import get_studio_runtime, reset_studio_runtime  # noqa: E402
from studio.distributed import (  # noqa: E402
    NodeAuthSigner,
    NodeRegistry,
    compute_file_sha256,
)
from studio.errors import StudioError  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _spawn_studio_worker_node(port: int, data_dir: Path, node_id: str, secret: str) -> subprocess.Popen[str]:
    """Start a real lightweight HTTP worker process exposing `studio.api_v1.router`."""
    script = (
        "import sys, uvicorn\n"
        "from fastapi import FastAPI\n"
        f"sys.path.insert(0, {str(_BACKEND_DIR)!r})\n"
        "from studio.api_v1 import router\n"
        "from studio.errors import StudioError, studio_error_handler\n"
        "wapp = FastAPI()\n"
        "wapp.add_exception_handler(StudioError, studio_error_handler)\n"
        "wapp.include_router(router)\n"
        f"uvicorn.run(wapp, host='127.0.0.1', port={port}, log_level='warning')\n"
    )
    env = {
        **os.environ,
        "OMNIVOICE_DATA_DIR": str(data_dir),
        "OMNIVOICE_NODE_ID": node_id,
        "OMNIVOICE_NODE_SECRET": secret,
        "JARVIS_CORE_URL": f"http://127.0.0.1:{_free_port()}",
        "HF_HUB_OFFLINE": "1",
    }
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(k, None)
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        cwd=str(_BACKEND_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    url = f"http://127.0.0.1:{port}"
    with httpx.Client(base_url=url, trust_env=False, timeout=5.0) as client:
        for _ in range(80):
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2)
                pytest.fail(f"Worker {node_id} exited prematurely:\n{out}\n{err}")
            try:
                if client.get("/api/v1/ready").status_code == 200:
                    return proc
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
    proc.kill()
    pytest.fail(f"Worker {node_id} on {url} did not become ready in time")


def test_node_auth_hmac_replay_and_revocation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "cluster-test-secret-001"
    monkeypatch.setenv("OMNIVOICE_NODE_SECRET", secret)
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(tmp_path / "orch_auth"))
    monkeypatch.setenv("JARVIS_CORE_URL", f"http://127.0.0.1:{_free_port()}")
    reset_studio_runtime()

    signer = NodeAuthSigner(secret=secret)
    body = b'{"request_id":"r1","stage_id":"s1","stage_type":"sfx","capability":"sfx_generation","input_refs":{"prompt":"ding"}}'
    headers = signer.sign_headers("POST", "/api/v1/remote/execute", body)
    signer.verify_headers("POST", "/api/v1/remote/execute", body, headers)

    # Replay nonce must be rejected!
    with pytest.raises(StudioError) as replay_err:
        signer.verify_headers("POST", "/api/v1/remote/execute", body, headers)
    assert replay_err.value.error_code == "replay_detected"

    # Tampered signature must be rejected!
    bad_headers = dict(headers, **{"X-Studio-Node-Signature": "deadbeef" * 8})
    with pytest.raises(StudioError) as bad_err:
        signer.verify_headers("POST", "/api/v1/remote/execute", body, bad_headers)
    assert bad_err.value.error_code == "invalid_signature"

    # Node revocation blocks future heartbeats & registration
    reg = NodeRegistry(heartbeat_timeout_s=0.15)
    reg.register({"node_id": "n-1", "endpoint_url": "http://127.0.0.1:9999"})
    assert reg.list_nodes()[0]["health"] == "online"
    time.sleep(0.25)
    assert reg.list_nodes()[0]["health"] == "offline"
    reg.revoke("n-1")
    with pytest.raises(StudioError) as rev_err:
        reg.heartbeat("n-1")
    assert rev_err.value.error_code == "node_revoked"
    reset_studio_runtime()


def test_multiprocess_heterogeneous_cluster_dag_execution_and_failover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "cluster-e2e-secret-999"
    dead_core = f"http://127.0.0.1:{_free_port()}"
    monkeypatch.setenv("OMNIVOICE_NODE_SECRET", secret)
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(tmp_path / "orchestrator_data"))
    monkeypatch.setenv("JARVIS_CORE_URL", dead_core)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    reset_studio_runtime()

    p1 = _free_port()
    p2 = _free_port()
    w1 = _spawn_studio_worker_node(p1, tmp_path / "worker_1", "node-sfx-gpu", secret)
    w2 = _spawn_studio_worker_node(p2, tmp_path / "worker_2", "node-dsp-cpu", secret)
    url1 = f"http://127.0.0.1:{p1}"
    url2 = f"http://127.0.0.1:{p2}"

    try:
        with TestClient(app) as client:
            # Register 2 heterogeneous worker nodes
            r1 = client.post(
                "/api/v1/nodes/register",
                json={
                    "node_id": "node-sfx-gpu",
                    "name": "GPU SFX & TTS Worker",
                    "endpoint_url": url1,
                    "gpu_name": "Simulated 16GB Workstation",
                    "gpu_vram_mb": 16384,
                    "vram_free_mb": 14000,
                    "supported_capabilities": ["sfx_generation", "tts"],
                    "supported_backends": ["cuda", "cpu"],
                    "estimated_rtt_ms": 1.5,
                },
            )
            assert r1.status_code == 200
            r2 = client.post(
                "/api/v1/nodes/register",
                json={
                    "node_id": "node-dsp-cpu",
                    "name": "CPU DSP & Enhance Worker",
                    "endpoint_url": url2,
                    "cpu_cores": 16,
                    "ram_total_mb": 32768,
                    "ram_free_mb": 24000,
                    "supported_capabilities": ["speech_enhancement", "vad", "sfx_generation"],
                    "supported_backends": ["onnx_cpu", "cpu"],
                    "estimated_rtt_ms": 2.0,
                },
            )
            assert r2.status_code == 200

            ln = client.get("/api/v1/nodes").json()
            assert ln["count"] == 2

            # Reject unsigned remote execute call on Worker 1 (HTTP 401)
            with httpx.Client(trust_env=False, timeout=15.0) as raw:
                unauth = raw.post(f"{url1}/api/v1/remote/execute", json={"stage_id": "x"})
                assert unauth.status_code == 401

            # Corrupt chunk checksum must be rejected cleanly by Worker 2!
            rt = get_studio_runtime()
            sample = tmp_path / "probe.bin"
            sample.write_bytes(b"audio-chunk-bytes-12345")
            bad_payload = {
                "artifact_name": "bad.bin",
                "chunk_index": 0,
                "expected_sha256": "0" * 64,
                "chunk_sha256": "f" * 64,
                "data_b64": "YXVkaW8=",
                "is_last": True,
            }
            with pytest.raises(StudioError):
                rt.distributed._signed_post(url2, "/api/v1/nodes/artifacts/chunk", bad_payload)

            # Create and execute a heterogeneous 2-node DAG pipeline:
            # Stage 1 (sfx_generation -> node-sfx-gpu) -> Stage 2 (enhance -> node-dsp-cpu)
            spec = {
                "pipeline_id": "dist_sfx_enhance_dag",
                "name": "Distributed SFX + Enhance",
                "stages": [
                    {
                        "stage_id": "gen_sfx",
                        "stage_type": "sfx_generate",
                        "depends_on": [],
                        "execution_node": "node-sfx-gpu",
                        "parameters": {"duration_s": 0.4},
                    },
                    {
                        "stage_id": "clean_sfx",
                        "stage_type": "enhance",
                        "depends_on": ["gen_sfx"],
                        "execution_node": "node-dsp-cpu",
                        "parameters": {"profile": "denoise_raw"},
                    },
                ],
            }
            saved = client.post("/api/v1/pipelines", json=spec)
            assert saved.status_code == 200

            run_resp = client.post(
                "/api/v1/pipelines/dist_sfx_enhance_dag/execute",
                json={"inputs": {"prompt": "warm studio bell"}},
            )
            assert run_resp.status_code == 200, run_resp.text
            run_data = run_resp.json()
            assert run_data["status"] == "COMPLETED"
            gen_out = run_data["outputs"]["gen_sfx"]
            clean_out = run_data["outputs"]["clean_sfx"]
            assert gen_out["executed_node"] == "node-sfx-gpu"
            assert clean_out["executed_node"] == "node-dsp-cpu"
            pulled_file = Path(clean_out["output_path"])
            assert pulled_file.is_file() and pulled_file.stat().st_size > 1000
            assert len(compute_file_sha256(pulled_file)) == 64

            # Idempotency check on Worker 1
            idem_req = {
                "request_id": "idem-check-1",
                "job_id": "job-idem",
                "stage_id": "s1",
                "stage_type": "sfx",
                "capability": "sfx_generation",
                "input_refs": {"prompt": "chime"},
                "parameters": {"duration_s": 0.3},
                "idempotency_key": "fixed-key-123",
            }
            first = rt.distributed._signed_post(url1, "/api/v1/remote/execute", idem_req)
            second = rt.distributed._signed_post(url1, "/api/v1/remote/execute", idem_req)
            assert first["request_id"] == "idem-check-1"
            assert second.get("idempotent_replay") is True

            # Simulate Node 1 disconnect/crash -> auto failover to Node 2 (`sfx_generation` also supported)
            w1.terminate()
            w1.wait(timeout=5)
            failover_run = client.post(
                "/api/v1/pipelines/dist_sfx_enhance_dag/execute",
                json={"inputs": {"prompt": "failover chime"}},
            )
            assert failover_run.status_code == 200, failover_run.text
            fo_data = failover_run.json()
            assert fo_data["status"] == "COMPLETED"
            assert fo_data["outputs"]["gen_sfx"]["executed_node"] == "node-dsp-cpu"

            # Verify MCP studio_nodes tool
            from mcp_server import create_mcp_server

            mcp_srv = create_mcp_server(app)
            _, mcp_nodes = asyncio.run(mcp_srv.call_tool("studio_nodes", {}))
            assert mcp_nodes["ok"] is True
            assert mcp_nodes["count"] == 2

            # Revoke remaining worker via API and verify it is excluded from dispatch
            rev_resp = client.post("/api/v1/nodes/node-dsp-cpu/revoke")
            assert rev_resp.status_code == 200
            rev_nodes = client.get("/api/v1/nodes").json()["nodes"]
            assert any(n["node_id"] == "node-dsp-cpu" and n["health"] == "revoked" for n in rev_nodes)
    finally:
        for proc in (w1, w2):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        reset_studio_runtime()
