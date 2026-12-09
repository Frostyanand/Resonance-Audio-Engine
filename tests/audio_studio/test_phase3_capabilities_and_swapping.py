"""Exhaustive Phase 3 tests: capability abstraction, backend matrix fallback, custom Adapter SDK, profiles & atomic swap."""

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
from mcp_server import create_mcp_server  # noqa: E402
from studio.adapter_sdk import validate_custom_adapter_spec  # noqa: E402
from studio.api_v1 import get_studio_runtime, reset_studio_runtime  # noqa: E402
from studio.capabilities import (  # noqa: E402
    CONFIGURATION_PROFILES,
    SUPPORTED_CAPABILITIES,
    ExecutionCombination,
    select_execution_backend,
)
from studio.errors import StudioError  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def isolated_p3_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[Path, str], None, None]:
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
                pytest.fail(f"Core exited prematurely: {out}\n{err}")
            try:
                if c.get("/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.15)

    data_dir = tmp_path / "studio_p3"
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


def test_capability_contract_and_backend_fallback_unit() -> None:
    """Verify all 18 capabilities, backend fallback without CUDA/VRAM, and Adapter SDK validation."""
    assert len(SUPPORTED_CAPABILITIES) == 18
    assert {"asr", "streaming_asr", "tts", "voice_cloning", "diarization", "music_generation"}.issubset(
        set(SUPPORTED_CAPABILITIES)
    )
    assert len(CONFIGURATION_PROFILES) == 7

    combos = [
        ExecutionCombination("cuda", "cuda", "fp16"),
        ExecutionCombination("cpu", "cpu", "int8"),
    ]
    # 1. Host without CUDA falls back cleanly to CPU without crashing
    sel_no_cuda = select_execution_backend(
        combos,
        preferred_device="cuda",
        available_vram_mb=8000,
        min_vram_mb=2000,
        runtime_backends={"cuda": False, "cpu": True},
    )
    assert sel_no_cuda.selected_backend == "cpu"
    assert sel_no_cuda.selected_device == "cpu"
    assert sel_no_cuda.fallback_used is True
    assert sel_no_cuda.rejected

    # 2. Host with low free VRAM falls back to CPU with explicit VRAM explanation
    sel_low_vram = select_execution_backend(
        combos,
        preferred_device="auto",
        available_vram_mb=400,
        min_vram_mb=2500,
        runtime_backends={"cuda": True, "cpu": True},
    )
    assert sel_low_vram.selected_backend == "cpu"
    assert sel_low_vram.fallback_used is True
    assert "VRAM" in sel_low_vram.reason

    # 3. Validate formal SDK adapter spec
    ok, _ = validate_custom_adapter_spec("studio.adapter_sdk:ExampleCustomCapabilityAdapter", allow_import=True)
    assert ok is True
    bad_ok, _ = validate_custom_adapter_spec("badformat", allow_import=False)
    assert bad_ok is False


def test_dropin_custom_plugin_manifest_and_isolated_worker_execution(
    isolated_p3_env: tuple[Path, str], tmp_path: Path
) -> None:
    """Drop a third-party manifest into `_custom_manifests` and invoke it through Capability APIs."""
    data_dir, _ = isolated_p3_env
    custom_dir = data_dir / "models" / "_custom_manifests"
    custom_dir.mkdir(parents=True, exist_ok=True)
    plugin_src = tmp_path / "dummy_weights"
    plugin_src.mkdir()
    (plugin_src / "weights.bin").write_bytes(b"custom-plugin-model-bytes")

    (custom_dir / "example_plugin.json").write_text(
        json.dumps(
            {
                "model_id": "plugin/example-asr",
                "role": "asr",
                "capabilities": ["asr"],
                "backend": "cpu",
                "quantization": "fp32",
                "vram_est_mb": 0,
                "ram_est_mb": 128,
                "adapter_spec": "studio.adapter_sdk:ExampleCustomCapabilityAdapter",
                "required_files": ["weights.bin"],
                "repo_or_url": str(plugin_src),
                "license": "MIT",
            }
        ),
        encoding="utf-8",
    )

    reset_studio_runtime()
    rt = get_studio_runtime()
    info = rt.registry.get_model("plugin/example-asr")
    assert info is not None
    rt.registry.install_model("plugin/example-asr")

    client = TestClient(app)
    r_con = client.get("/api/v1/models/plugin/example-asr/contract")
    assert r_con.status_code == 200
    assert r_con.json()["contract"]["contract_version"] == "1.0.0"

    # Load and run inference through isolated WorkerSupervisor subprocess
    load_res = rt.workers.load_model("plugin/example-asr", device="cpu", task_type="asr")
    assert load_res["ok"] is True
    inf_res = rt.workers.infer("plugin/example-asr", {"test_text": "plugin works seamlessly"})
    assert inf_res["result"]["text"] == "plugin works seamlessly"
    rt.workers.shutdown_all()


def test_atomic_model_swap_rollback_profiles_and_real_asr_swap(
    isolated_p3_env: tuple[Path, str], tmp_path: Path
) -> None:
    """Test profile persistence, rollback on failed swap, CLI, MCP, and real Qwen3 <-> Whisper swap."""
    client = TestClient(app)
    rt = get_studio_runtime()
    rt.registry.install_model("studio/silero-vad-v5")
    rt.registry.install_model("studio/qwen3-asr-0.6b-int8")
    rt.registry.install_model("studio/faster-whisper-small")

    # 1. Switch profile & verify SQLite persistence across runtime reset
    r_prof = client.post("/api/v1/profiles/select", json={"profile": "CPU Only"})
    assert r_prof.status_code == 200 and r_prof.json()["profile"] == "CPU Only"
    reset_studio_runtime()
    rt = get_studio_runtime()
    assert rt.registry.get_configuration_profile()["profile"] == "CPU Only"

    # 2. Register a broken READY model and verify atomic swap rolls back safely on worker failure
    broken_dir = tmp_path / "broken_weights"
    broken_dir.mkdir()
    (broken_dir / "w.bin").write_bytes(b"1234")
    reg_broken = client.post(
        "/api/v1/models/register",
        json={
            "model_id": "plugin/broken-asr",
            "role": "asr",
            "capabilities": ["asr"],
            "vram_est_mb": 0,
            "adapter_spec": "nonexistent.module:BrokenAdapter",
            "required_files": ["w.bin"],
            "repo_or_url": str(broken_dir),
        },
    )
    assert reg_broken.status_code == 200
    rt.registry.install_model("plugin/broken-asr")

    # Set valid baseline selection first
    ok_swap1 = client.post(
        "/api/v1/capabilities/asr/swap",
        json={"model_id": "studio/qwen3-asr-0.6b-int8", "device": "cpu", "test_load": True},
    )
    assert ok_swap1.status_code == 200 and ok_swap1.json()["active_selection"]["model_id"] == "studio/qwen3-asr-0.6b-int8"

    # Failed swap must return error AND leave Qwen3-ASR intact as active selection
    fail_swap = client.post(
        "/api/v1/capabilities/asr/swap",
        json={"model_id": "plugin/broken-asr", "device": "cpu", "test_load": True},
    )
    assert fail_swap.status_code == 500
    assert rt.registry.get_active_selections()["asr"]["model_id"] == "studio/qwen3-asr-0.6b-int8"

    # 3. Swap live ASR model -> Faster-Whisper Small and run REAL `auto` transcription
    nptel_000 = JARVIS_ROOT / "workspaces" / "audio-engine" / "test_corpus" / "indian_english" / "nptel_000.wav"
    clip_wav = tmp_path / "swap_asr.wav"
    pcm, sr = sf.read(str(nptel_000), dtype="float32")
    sf.write(str(clip_wav), pcm[: min(len(pcm), sr * 3)], sr, subtype="PCM_16")

    ok_swap2 = client.post(
        "/api/v1/capabilities/asr/swap",
        json={"model_id": "studio/faster-whisper-small", "device": "cpu", "test_load": True},
    )
    assert ok_swap2.status_code == 200

    tr_auto = client.post("/api/v1/transcribe", json={"audio_path": str(clip_wav), "model_id": "auto"})
    assert tr_auto.status_code == 200
    assert tr_auto.json()["model_id"] == "studio/faster-whisper-small"
    assert len(tr_auto.json()["text"].strip()) > 3

    # 4. MCP capability/profile tools
    mcp_srv = create_mcp_server(app)

    async def _run_mcp() -> None:
        _, caps = await mcp_srv.call_tool("studio_capabilities", {})
        assert caps["ok"] is True and "asr" in caps["capabilities"]
        _, sw = await mcp_srv.call_tool(
            "studio_capability_swap",
            {"capability": "asr", "model_id": "studio/qwen3-asr-0.6b-int8", "device": "cpu", "test_load": True},
        )
        assert sw["ok"] is True and sw["active_selection"]["model_id"] == "studio/qwen3-asr-0.6b-int8"
        _, pr = await mcp_srv.call_tool("studio_profile_select", {"profile": "Balanced"})
        assert pr["ok"] is True and pr["profile"] == "Balanced"

    asyncio.run(_run_mcp())
    rt.workers.shutdown_all()

    # 5. CLI capability inspect
    cli_env = dict(os.environ)
    cli_env["OMNIVOICE_DATA_DIR"] = str(isolated_p3_env[0])
    proc_cli = subprocess.run(
        [sys.executable, "-m", "backend.studio.cli", "capabilities", "--json"],
        cwd=str(AUDIO_ENGINE_ROOT),
        env=cli_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert json.loads(proc_cli.stdout)["ok"] is True
    assert rt.resources.list_leases() == []
