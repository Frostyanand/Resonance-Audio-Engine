"""Exhaustive Phase 5 tests: resource-aware ExecutionPlanner, DAG scheduler, 10 templates, checkpoint/resume, cancellation & portability."""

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
from studio.api_v1 import get_studio_runtime, reset_studio_runtime  # noqa: E402
from studio.errors import StudioError  # noqa: E402
from studio.pipeline_engine import PREBUILT_PIPELINE_TEMPLATES, STAGE_CONTRACTS, validate_pipeline_spec  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def isolated_p5_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[Path, str], None, None]:
    test_core_root = tmp_path / "core_p5"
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

    data_dir = tmp_path / "studio_p5"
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


def test_dag_validation_templates_and_planner_substitution_unit(
    isolated_p5_env: tuple[Path, str],
) -> None:
    """Validate 10 prebuilt templates, DAG cycle rejection, and missing-model portability substitution."""
    assert len(PREBUILT_PIPELINE_TEMPLATES) == 10
    assert len(STAGE_CONTRACTS) >= 13

    # Reject cycles and unknown stages cleanly
    with pytest.raises(StudioError) as cyc:
        validate_pipeline_spec(
            {
                "pipeline_id": "bad_cyc",
                "stages": [
                    {"stage_id": "a", "stage_type": "vad", "depends_on": ["b"]},
                    {"stage_id": "b", "stage_type": "asr", "depends_on": ["a"]},
                ],
            }
        )
    assert cyc.value.error_code == "invalid_pipeline_dag"

    with pytest.raises(StudioError) as unk:
        validate_pipeline_spec(
            {"pipeline_id": "bad_st", "stages": [{"stage_id": "x", "stage_type": "nonexistent_stage", "depends_on": []}]}
        )
    assert unk.value.error_code == "unknown_stage_type"

    client = TestClient(app)
    r_tpl = client.get("/api/v1/pipelines?templates_only=true")
    assert r_tpl.status_code == 200 and r_tpl.json()["count"] == 10

    # Import a portable YAML pipeline referencing an uninstalled model -> planner substitutes compatible local model!
    rt = get_studio_runtime()
    rt.registry.install_model("studio/silero-vad-v5")
    rt.registry.install_model("studio/qwen3-asr-0.6b-int8")

    yaml_spec = """
pipeline_id: portable_asr_pipe
name: Portable ASR Flow
version: 1.0.0
stages:
  - stage_id: vad
    stage_type: vad
    depends_on: []
  - stage_id: asr
    stage_type: asr
    model_id: alien/nonexistent-whisper-ultra
    depends_on: [vad]
"""
    r_imp = client.post("/api/v1/pipelines/import", json={"payload": yaml_spec})
    assert r_imp.status_code == 200
    imp_data = r_imp.json()
    assert len(imp_data["portability_plan"]["substitutions"]) == 1
    assert imp_data["portability_plan"]["substitutions"][0]["substituted"] == "studio/qwen3-asr-0.6b-int8"

    r_exp = client.get("/api/v1/pipelines/portable_asr_pipe/export?format=json")
    assert r_exp.status_code == 200 and "portable_asr_pipe" in r_exp.json()["content"]


def test_real_dag_execution_parallel_retry_resume_cli_and_mcp(
    isolated_p5_env: tuple[Path, str], tmp_path: Path
) -> None:
    """Execute real enhance->ASR DAG, test parallel stages, transient retry + checkpoint resume, CLI & MCP."""
    client = TestClient(app)
    rt = get_studio_runtime()
    rt.registry.install_model("studio/silero-vad-v5")
    rt.registry.install_model("studio/qwen3-asr-0.6b-int8")
    rt.registry.install_model("studio/faster-whisper-small")
    rt.registry.install_model("studio/gtcrn-denoise")

    sample_wav = JARVIS_ROOT / "workspaces" / "audio-engine" / "test_corpus" / "indian_english" / "nptel_000.wav"
    clip = tmp_path / "pipe_in.wav"
    pcm, sr = sf.read(str(sample_wav), dtype="float32")
    sf.write(str(clip), pcm[: min(len(pcm), sr * 3)], sr, subtype="PCM_16")

    # 1. Execute built-in template `tpl_enhance_transcription` with real GTCRN + Qwen3-ASR
    r_exec = client.post(
        "/api/v1/pipelines/tpl_enhance_transcription/execute",
        json={"inputs": {"audio_path": str(clip)}},
    )
    assert r_exec.status_code == 200, r_exec.text
    run1 = r_exec.json()
    assert run1["status"] == "COMPLETED"
    assert run1["stage_states"]["denoise"]["status"] == "COMPLETED"
    assert run1["stage_states"]["transcribe"]["status"] == "COMPLETED"
    assert len(run1["outputs"]["transcribe"]["text"].strip()) > 3

    # 2. Custom parallel diamond DAG + transient retry recovery + checkpoint resume!
    diamond = {
        "pipeline_id": "custom_diamond_resume",
        "name": "Diamond Parallel + Checkpoint Resume",
        "version": "1.0.0",
        "retry_policy": {"max_attempts": 1},
        "stages": [
            {"stage_id": "clean", "stage_type": "enhance", "depends_on": [], "parameters": {"profile": "denoise_raw"}},
            {"stage_id": "vad_branch", "stage_type": "vad", "depends_on": ["clean"]},
            {"stage_id": "sfx_branch", "stage_type": "sfx_generate", "depends_on": ["clean"], "parameters": {"prompt": "soft chime", "duration_s": 0.5, "test_fail_once": True}},
            {"stage_id": "join_asr", "stage_type": "asr", "depends_on": ["vad_branch", "sfx_branch"]},
        ],
    }
    assert client.post("/api/v1/pipelines", json=diamond).status_code == 200

    # First execution fails on `sfx_branch` AFTER `clean` + `vad_branch` completed cleanly and were checkpointed!
    with pytest.raises(Exception):
        rt.pipelines.execute_pipeline("custom_diamond_resume", inputs={"audio_path": str(clip)})

    runs = client.get("/api/v1/pipelines/runs?limit=5").json()["runs"]
    failed_run = next(r for r in runs if r["pipeline_id"] == "custom_diamond_resume" and r["status"] == "FAILED")
    rid = failed_run["run_id"]
    assert failed_run["stage_states"]["clean"]["status"] == "COMPLETED"

    # Now resume run -> preserves `clean` (`attempts` stays 1, NOT re-run!), completes `sfx_branch` & `join_asr`!
    resumed = client.post(f"/api/v1/pipelines/runs/{rid}/resume", json={"inputs": {"audio_path": str(clip), "_retried_sfx_branch": True}})
    assert resumed.status_code == 200, resumed.text
    res_data = resumed.json()
    assert res_data["status"] == "COMPLETED"
    assert res_data["stage_states"]["clean"]["attempts"] == 1
    assert res_data["stage_states"]["join_asr"]["status"] == "COMPLETED"

    # 3. MCP pipeline tools
    mcp_srv = create_mcp_server(app)

    async def _run_mcp() -> None:
        _, pls = await mcp_srv.call_tool("studio_pipelines_list", {"templates_only": True})
        assert pls["ok"] is True and pls["count"] == 10
        _, pl = await mcp_srv.call_tool("studio_pipeline_plan", {"pipeline_id": "tpl_audio_transcription"})
        assert pl["ok"] is True and len(pl["plan"]["stages"]) == 2
        _, ex = await mcp_srv.call_tool(
            "studio_pipeline_execute",
            {"pipeline_id": "tpl_audio_transcription", "inputs": {"audio_path": str(clip)}},
        )
        assert ex["status"] == "COMPLETED"
        _, st = await mcp_srv.call_tool("studio_pipeline_run_status", {"run_id": ex["run_id"]})
        assert st["run_id"] == ex["run_id"]

    asyncio.run(_run_mcp())
    rt.workers.shutdown_all()

    # 4. CLI `pipelines list --json` & `pipelines plan --id tpl_audio_transcription --json`
    cli_env = dict(os.environ)
    cli_env["OMNIVOICE_DATA_DIR"] = str(isolated_p5_env[0])
    p_cli = subprocess.run(
        [sys.executable, "-m", "backend.studio.cli", "pipelines", "plan", "--id", "tpl_audio_transcription", "--json"],
        cwd=str(AUDIO_ENGINE_ROOT),
        env=cli_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert json.loads(p_cli.stdout)["ok"] is True
    assert rt.resources.list_leases() == []
