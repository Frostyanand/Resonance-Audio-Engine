"""Exhaustive Phase 1 unit tests: paths, artifacts, hardware tiers, and job FSM."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

_MOD_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = _MOD_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from studio.artifacts import ArtifactStore, sha256_file  # noqa: E402
from studio.db import StudioDatabase  # noqa: E402
from studio.errors import StudioError  # noqa: E402
from studio.hardware import classify_hardware_tier, probe_hardware  # noqa: E402
from studio.jobs import (  # noqa: E402
    LEGAL_TRANSITIONS,
    TERMINAL_STATES,
    StudioJobManager,
    compute_request_hash,
)
from studio.paths import StudioPaths, resolve_studio_paths  # noqa: E402


def _temp_paths(tmp_path: Path) -> StudioPaths:
    data = tmp_path / "data"
    paths = StudioPaths(
        module_root=_MOD_ROOT,
        jarvis_root=_MOD_ROOT.parent.parent,
        orchestrated=True,
        core_exe=_MOD_ROOT.parent.parent / "core" / "bin" / "jarvis-core.exe",
        toolchain_dir=_MOD_ROOT.parent.parent / "core" / "toolchain",
        data_dir=data,
        db_path=data / "studio.db",
        artifacts_dir=data / "studio_artifacts",
        jobs_dir=data / "studio_jobs",
        cache_dir=data / "studio_cache",
        logs_dir=data / "studio_logs",
        models_dir=_MOD_ROOT / "models",
    )
    for d in (paths.data_dir, paths.artifacts_dir, paths.jobs_dir, paths.cache_dir, paths.logs_dir):
        d.mkdir(parents=True, exist_ok=True)
    return paths


def test_resolve_paths_respects_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom = tmp_path / "custom_data"
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(custom))
    sp = resolve_studio_paths(ensure_dirs=True)
    assert sp.data_dir == custom.resolve()
    assert sp.artifacts_dir.is_dir()
    assert sp.jobs_dir.is_dir()


def test_studio_error_envelope() -> None:
    err = StudioError(
        "Disk full",
        error_code="disk_full",
        stage="artifacts",
        retryable=True,
        status_code=507,
        details={"free_mb": 12},
    )
    payload = err.to_payload()
    assert payload == {
        "ok": False,
        "error_code": "disk_full",
        "message": "Disk full",
        "stage": "artifacts",
        "retryable": True,
        "details": {"free_mb": 12},
    }


def test_artifact_upload_lineage_and_security(tmp_path: Path) -> None:
    sp = _temp_paths(tmp_path)
    db = StudioDatabase(sp.db_path)
    store = ArtifactStore(db, sp)

    # Empty upload rejected
    with pytest.raises(StudioError) as empty_exc:
        store.save_stream_upload(io.BytesIO(b""), filename="empty.wav")
    assert empty_exc.value.error_code == "empty_upload"

    # Oversize upload rejected
    with pytest.raises(StudioError) as big_exc:
        store.save_stream_upload(io.BytesIO(b"x" * 64), filename="big.wav", max_bytes=32)
    assert big_exc.value.error_code == "payload_too_large"
    assert big_exc.value.status_code == 413

    # Valid upload + lineage child
    raw_bytes = b"RIFF0000WAVEfmt test-audio-bytes"
    parent = store.save_stream_upload(
        io.BytesIO(raw_bytes),
        filename="../../evil/../clip.wav",
        kind="source_audio",
    )
    assert parent["uri"].startswith("audio://artifacts/art_")
    assert parent["size_bytes"] == len(raw_bytes)
    assert "file_path" not in parent  # Never leaked by default

    resolved = store.resolve_artifact_path(parent["uri"])
    assert resolved.read_bytes() == raw_bytes
    assert sha256_file(resolved) == parent["sha256"]

    # Register derived artifact with parent lineage
    derived_file = sp.jobs_dir / "derived.wav"
    derived_file.write_bytes(b"derived-pcm")
    child = store.register_file(
        derived_file,
        uri_namespace="jobs",
        kind="processed_audio",
        parent_ids=[parent["artifact_id"]],
        job_id="audjob_1",
        task="enhance",
        model_id="pedalboard",
        processing_graph=[{"node": "highpass", "hz": 80}],
        synthetic=True,
    )
    assert child["uri"].startswith("audio://jobs/")
    assert child["parent_ids"] == [parent["artifact_id"]]
    assert child["synthetic"] is True
    assert child["processing_graph"] == [{"node": "highpass", "hz": 80}]

    # Path escape rejected
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"secret")
    with pytest.raises(StudioError) as esc_exc:
        store.register_file(outside)
    assert esc_exc.value.error_code == "path_traversal_denied"
    assert esc_exc.value.status_code == 403

    # Malformed URI rejected
    with pytest.raises(StudioError) as bad_uri:
        store.resolve_artifact_path("audio://artifacts/../../etc/passwd")
    assert bad_uri.value.error_code == "invalid_artifact_uri"


@pytest.mark.parametrize(
    ("ram_mb", "vram_mb", "gpu", "expected_tier"),
    [
        (8192, 0, False, "T0"),
        (16384, 3072, True, "T0"),
        (16104, 6141, True, "T1"),
        (32768, 12288, True, "T2"),
        (65536, 16384, True, "T3"),
        (65536, 24576, True, "T4"),
    ],
)
def test_hardware_tier_classification(ram_mb: int, vram_mb: int, gpu: bool, expected_tier: str) -> None:
    tier, policy = classify_hardware_tier(
        total_ram_mb=ram_mb,
        total_vram_mb=vram_mb,
        nvidia_gpu_found=gpu,
    )
    assert tier == expected_tier
    assert policy


def test_probe_hardware_real_host_bounds(tmp_path: Path) -> None:
    snap = probe_hardware(_temp_paths(tmp_path))
    assert snap.cpu_count >= 1
    assert snap.total_ram_mb > 0
    assert snap.disk_free_gb > 0
    assert snap.tier in {"T0", "T1", "T2", "T3", "T4"}
    if snap.total_ram_mb <= 18000:
        assert snap.usable_ram_budget_mb <= 6656


def test_job_state_machine_and_idempotency(tmp_path: Path) -> None:
    sp = _temp_paths(tmp_path)
    db = StudioDatabase(sp.db_path)
    mgr = StudioJobManager(db)
    try:
        # Sync execution of noop job
        job, dedup = mgr.create_and_submit(
            task_type="noop",
            input_data={"hello": "world"},
            idempotency_key="idem-1",
            execute_async=False,
        )
        assert dedup is False
        assert job["status"] == "COMPLETED"
        assert job["result"]["echo"] == {"hello": "world"}

        events = mgr.get_events(job["job_id"])
        statuses = [e["status"] for e in events]
        assert statuses == ["CREATED", "VALIDATING", "QUEUED", "PREPARING", "RUNNING", "POSTPROCESSING", "QC", "COMPLETED"]

        # Idempotent replay
        job2, dedup2 = mgr.create_and_submit(
            task_type="noop",
            input_data={"hello": "world"},
            idempotency_key="idem-1",
            execute_async=False,
        )
        assert dedup2 is True
        assert job2["job_id"] == job["job_id"]

        # Idempotency conflict on different payload
        with pytest.raises(StudioError) as conflict:
            mgr.create_and_submit(
                task_type="noop",
                input_data={"hello": "changed"},
                idempotency_key="idem-1",
                execute_async=False,
            )
        assert conflict.value.error_code == "idempotency_conflict"
        assert conflict.value.status_code == 409

        # Terminal states cannot transition
        for term in TERMINAL_STATES:
            assert LEGAL_TRANSITIONS[term] == frozenset()
        with pytest.raises(StudioError) as illegal:
            mgr.transition(job["job_id"], "RUNNING")
        assert illegal.value.error_code == "invalid_job_transition"
    finally:
        mgr.shutdown_pool(wait=True)


def test_job_restart_reconciliation(tmp_path: Path) -> None:
    sp = _temp_paths(tmp_path)
    db = StudioDatabase(sp.db_path)
    mgr = StudioJobManager(db)
    try:
        # Insert two mid-flight jobs directly to simulate hard process death
        with db.transaction() as conn:
            for jid, resumable in (("audjob_crash_1", 0), ("audjob_resume_1", 1)):
                conn.execute(
                    """
                    INSERT INTO studio_jobs (
                        job_id, task_type, status, stage, resumable, resource_profile,
                        progress, input_json, parameters_json, idempotency_key, request_hash,
                        created_utc, updated_utc
                    ) VALUES (?, 'noop', 'RUNNING', 'running', ?, 'T1', 0.5, '{}', '{}', '', ?, '2026-12-09T00:00:00Z', '2026-12-09T00:00:00Z')
                    """,
                    (jid, resumable, compute_request_hash("noop", {}, {})),
                )
        reconciled = mgr.reconcile_interrupted_jobs()
        by_id = {r["job_id"]: r for r in reconciled}
        assert by_id["audjob_crash_1"]["new_status"] == "FAILED"
        assert by_id["audjob_resume_1"]["new_status"] == "QUEUED"

        j_fail = mgr.get_job("audjob_crash_1")
        assert j_fail is not None
        assert j_fail["error_code"] == "interrupted_by_restart"
        assert j_fail["retryable"] is True

        j_res = mgr.get_job("audjob_resume_1")
        assert j_res is not None
        assert j_res["status"] == "QUEUED"
    finally:
        mgr.shutdown_pool(wait=True)
