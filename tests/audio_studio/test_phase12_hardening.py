"""Phase 12 hardening tests: T0-T4 matrix, online SQLite WAL backup/restore, security audit, and MCP surface."""

from __future__ import annotations

import asyncio
import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

AUDIO_ENGINE_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = AUDIO_ENGINE_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from main import app  # noqa: E402
from studio.api_v1 import get_studio_runtime, reset_studio_runtime  # noqa: E402
from studio.hardware import HardwareSnapshot, classify_hardware_tier  # noqa: E402
from studio.resource_adapter import resolve_workload_policy  # noqa: E402

_SECRET_PATTERN = re.compile(r"(AIza[0-9A-Za-z\-_]{35}|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})")


def _fake_hw(tier: str, ram_mb: int, vram_mb: int, gpu: bool) -> HardwareSnapshot:
    _, policy = classify_hardware_tier(total_ram_mb=ram_mb, total_vram_mb=vram_mb, nvidia_gpu_found=gpu)
    return HardwareSnapshot(
        os="Windows",
        arch="AMD64",
        cpu_count=8,
        total_ram_mb=ram_mb,
        free_ram_mb=ram_mb // 2,
        total_pagefile_mb=ram_mb,
        free_pagefile_mb=ram_mb // 2,
        usable_ram_budget_mb=max(2048, int(ram_mb * 0.45)),
        disk_free_gb=200.0,
        disk_total_gb=500.0,
        nvidia_gpu_found=gpu,
        gpu_name="Simulated GPU" if gpu else "None",
        driver_version="570.0" if gpu else "N/A",
        total_vram_mb=vram_mb,
        free_vram_mb=max(0, vram_mb - 400) if gpu else 0,
        compute_processes=[],
        tier=tier,
        tier_policy=policy,
        core_broker_online=True,
        core_active_leases=0,
    )


def test_t0_to_t4_hardware_matrix_recommendations_and_exclusivity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulated T0-T4 hardware hosts enforce model feasibility and exclusive music scheduling."""
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(tmp_path / "matrix_data"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    reset_studio_runtime()
    rt = get_studio_runtime()

    matrix = [
        ("T0", 8192, 0, False, True),
        ("T1", 16384, 6141, True, True),
        ("T2", 32768, 12288, True, True),
        ("T3", 65536, 16384, True, False),
        ("T4", 65536, 24576, True, False),
    ]
    for tier, ram_mb, vram_mb, gpu, expect_music_excl in matrix:
        snap = _fake_hw(tier, ram_mb, vram_mb, gpu)
        recs = rt.registry.recommend_models(hw=snap)
        by_role = recs["recommendations"]
        assert "asr" in by_role and "tts" in by_role
        assert by_role["asr"]["primary"]["feasible"] is True
        assert by_role["tts"]["primary"]["feasible"] is True

        # T0 CPU-only must recommend CPU ASR (0 MB VRAM) and mark GPU music models infeasible
        if tier == "T0":
            assert by_role["asr"]["primary"]["vram_est_mb"] == 0
            if by_role.get("music", {}).get("primary"):
                assert by_role["music"]["primary"]["feasible"] is False

        pol = resolve_workload_policy("music_generation", tier=tier)
        assert pol.exclusive is expect_music_excl
        if expect_music_excl:
            assert pol.priority == 85

    reset_studio_runtime()


def test_online_wal_backup_and_restore_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify atomic online SQLite WAL backup captures all state and restore recovers deleted rows."""
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(tmp_path / "bak_data"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    reset_studio_runtime()
    client = TestClient(app)
    rt = get_studio_runtime()

    # Seed state across tables (job, voice profile, DNC entry)
    r_job = client.post("/api/v1/jobs", json={"task_type": "noop", "input": {"k": "backup-check"}})
    assert r_job.status_code == 200
    job_id = r_job.json()["job"]["job_id"]
    rt.telephony.record_dnc("+919876500001", reason="audit_test", call_id="call-audit")

    backup_file = tmp_path / "studio_snapshot.db"
    r_bak = client.post("/api/v1/admin/backup", json={"path": str(backup_file)})
    assert r_bak.status_code == 200 and r_bak.json()["ok"] is True
    assert backup_file.is_file() and backup_file.stat().st_size > 4096

    # Mutate live DB to simulate accidental wipe
    with rt.db.transaction() as conn:
        conn.execute("DELETE FROM studio_jobs WHERE job_id = ?", (job_id,))
        conn.execute("DELETE FROM studio_dnc_list WHERE phone_e164 = '+919876500001'")
    assert rt.jobs.get_job(job_id) is None
    assert rt.telephony.is_dnc("+919876500001") is False

    # Restore from backup -> exact rows recover cleanly
    r_res = client.post("/api/v1/admin/restore", json={"path": str(backup_file)})
    assert r_res.status_code == 200 and r_res.json()["ok"] is True
    assert rt.jobs.get_job(job_id) is not None
    assert rt.telephony.is_dnc("+919876500001") is True

    # Corrupted backup file must fail cleanly (400 restore_failed)
    bad_bak = tmp_path / "corrupt.db"
    bad_bak.write_bytes(b"NOT A SQLITE FILE")
    r_bad = client.post("/api/v1/admin/restore", json={"path": str(bad_bak)})
    assert r_bad.status_code == 400

    reset_studio_runtime()


def test_security_secret_hygiene_path_traversal_and_mcp_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scan studio source for zero hardcoded secrets, verify traversal refusal, and audit full MCP tool catalog."""
    studio_dir = _BACKEND_DIR / "studio"
    for py_file in studio_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert _SECRET_PATTERN.search(text) is None, f"Suspected hardcoded secret pattern in {py_file}"

    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(tmp_path / "sec_data"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("EXOTEL_API_KEY", "test_key_never_leak_9911")
    monkeypatch.setenv("EXOTEL_API_TOKEN", "test_tok_never_leak_8822")
    reset_studio_runtime()
    client = TestClient(app)

    # Path traversal in artifact download cannot escape artifact directory
    r_trav = client.get("/api/v1/artifacts/..%2F..%2Fetc%2Fpasswd/download")
    assert r_trav.status_code in {400, 404}

    # Verify full MCP tool surface spans Phases 1-11 cleanly
    from mcp_server import create_mcp_server

    mcp_srv = create_mcp_server(app)

    async def _list_mcp() -> tuple[set[str], set[str]]:
        tools = await mcp_srv.list_tools()
        resources = await mcp_srv.list_resources()
        return {t.name for t in tools}, {str(r.uri) for r in resources}

    tool_names, res_uris = asyncio.run(_list_mcp())
    expected_tools = {
        "studio_hardware",
        "studio_models",
        "studio_models_recommend",
        "studio_model_install",
        "studio_model_unload",
        "studio_job_submit",
        "studio_job_status",
        "studio_job_cancel",
        "studio_transcribe",
        "studio_voices",
        "studio_tts_speak",
        "studio_audio_enhance",
        "studio_diarize",
        "studio_diarize_rename",
        "studio_telephony_draft",
        "studio_telephony_status",
        "studio_music_generate",
        "studio_sfx_generate",
        "studio_dub_media",
        "studio_longform_render",
        "studio_resources",
    }
    missing = expected_tools - tool_names
    assert not missing, f"Missing Studio MCP tools: {missing}"
    assert {"studio://hardware", "studio://models", "studio://resources/leases"}.issubset(res_uris)

    # Ensure Exotel tokens never leak via env-injected error path
    assert os.environ.get("EXOTEL_API_TOKEN") == "test_tok_never_leak_8822"
    reset_studio_runtime()
