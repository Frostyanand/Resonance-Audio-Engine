"""SQLite WAL persistence for Audio Studio jobs, events, idempotency, and artifact lineage."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from .paths import resolve_studio_paths

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS studio_artifacts (
    artifact_id TEXT PRIMARY KEY,
    uri TEXT UNIQUE NOT NULL,
    kind TEXT NOT NULL,
    file_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    media_type TEXT DEFAULT '',
    sample_rate INTEGER,
    channels INTEGER,
    duration_s REAL,
    parent_ids_json TEXT NOT NULL DEFAULT '[]',
    job_id TEXT DEFAULT '',
    task TEXT DEFAULT '',
    model_id TEXT DEFAULT '',
    model_revision TEXT DEFAULT '',
    runtime_version TEXT DEFAULT '',
    parameters_json TEXT NOT NULL DEFAULT '{}',
    processing_graph_json TEXT NOT NULL DEFAULT '[]',
    resource_profile_json TEXT NOT NULL DEFAULT '{}',
    license_provenance_json TEXT NOT NULL DEFAULT '{}',
    synthetic INTEGER NOT NULL DEFAULT 0,
    consent_id TEXT DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_studio_artifacts_job ON studio_artifacts(job_id);
CREATE INDEX IF NOT EXISTS idx_studio_artifacts_sha ON studio_artifacts(sha256);

CREATE TABLE IF NOT EXISTS studio_jobs (
    job_id TEXT PRIMARY KEY,
    task_type TEXT NOT NULL,
    status TEXT NOT NULL,
    stage TEXT NOT NULL,
    resumable INTEGER NOT NULL DEFAULT 0,
    resource_profile TEXT NOT NULL DEFAULT '',
    selected_model TEXT DEFAULT '',
    progress REAL NOT NULL DEFAULT 0.0,
    input_json TEXT NOT NULL DEFAULT '{}',
    parameters_json TEXT NOT NULL DEFAULT '{}',
    artifact_uris_json TEXT NOT NULL DEFAULT '[]',
    result_json TEXT,
    timings_json TEXT NOT NULL DEFAULT '{}',
    error_code TEXT DEFAULT '',
    error_message TEXT DEFAULT '',
    error_stage TEXT DEFAULT '',
    retryable INTEGER NOT NULL DEFAULT 0,
    idempotency_key TEXT DEFAULT '',
    request_hash TEXT DEFAULT '',
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL,
    finished_utc TEXT DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_studio_jobs_status ON studio_jobs(status);
CREATE INDEX IF NOT EXISTS idx_studio_jobs_created ON studio_jobs(created_utc);

CREATE TABLE IF NOT EXISTS studio_job_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    status TEXT NOT NULL,
    stage TEXT NOT NULL,
    message TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_utc TEXT NOT NULL,
    UNIQUE(job_id, seq),
    FOREIGN KEY (job_id) REFERENCES studio_jobs(job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS studio_idempotency (
    idempotency_key TEXT PRIMARY KEY,
    request_hash TEXT NOT NULL,
    job_id TEXT NOT NULL,
    created_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS studio_models_state (
    model_id TEXT PRIMARY KEY,
    role TEXT NOT NULL DEFAULT '',
    family TEXT NOT NULL DEFAULT '',
    variant TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL DEFAULT 'NOT_INSTALLED',
    local_path TEXT NOT NULL DEFAULT '',
    sha256_actual TEXT NOT NULL DEFAULT '',
    disk_bytes INTEGER NOT NULL DEFAULT 0,
    error_code TEXT NOT NULL DEFAULT '',
    error_message TEXT NOT NULL DEFAULT '',
    manifest_json TEXT NOT NULL DEFAULT '{}',
    installed_utc TEXT NOT NULL DEFAULT '',
    updated_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_studio_models_state ON studio_models_state(state);

CREATE TABLE IF NOT EXISTS studio_cache_entries (
    cache_id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    cache_key TEXT NOT NULL,
    file_path TEXT NOT NULL DEFAULT '',
    sha256 TEXT NOT NULL DEFAULT '',
    size_bytes INTEGER NOT NULL DEFAULT 0,
    hit_count INTEGER NOT NULL DEFAULT 0,
    pinned INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_utc TEXT NOT NULL,
    last_accessed_utc TEXT NOT NULL,
    expires_utc TEXT NOT NULL DEFAULT '',
    UNIQUE(namespace, cache_key)
);

CREATE INDEX IF NOT EXISTS idx_studio_cache_ns_lru ON studio_cache_entries(namespace, pinned, last_accessed_utc);

CREATE TABLE IF NOT EXISTS studio_voice_profiles (
    voice_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'preset',
    backend_model TEXT NOT NULL,
    speaker_name TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL DEFAULT 'en-US',
    owner TEXT NOT NULL DEFAULT '',
    permission_source TEXT NOT NULL DEFAULT '',
    consent_scope TEXT NOT NULL DEFAULT 'personal_output',
    explicit_consent INTEGER NOT NULL DEFAULT 0,
    consent_id TEXT NOT NULL DEFAULT '',
    retention_policy TEXT NOT NULL DEFAULT 'user_managed',
    allow_phone_calls INTEGER NOT NULL DEFAULT 0,
    fallback_voice_id TEXT NOT NULL DEFAULT 'jarvis_warm_en',
    reference_artifact_id TEXT NOT NULL DEFAULT '',
    reference_audio_path TEXT NOT NULL DEFAULT '',
    reference_text TEXT NOT NULL DEFAULT '',
    conditioning_cache_key TEXT NOT NULL DEFAULT '',
    reference_qc_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'active',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_studio_voice_status ON studio_voice_profiles(status);

CREATE TABLE IF NOT EXISTS studio_diarization_sessions (
    diarization_id TEXT PRIMARY KEY,
    source_artifact_id TEXT NOT NULL DEFAULT '',
    source_audio_path TEXT NOT NULL DEFAULT '',
    backend TEXT NOT NULL DEFAULT 'auto',
    language TEXT NOT NULL DEFAULT 'en',
    speaker_map_json TEXT NOT NULL DEFAULT '{}',
    result_json TEXT NOT NULL DEFAULT '{}',
    artifact_uris_json TEXT NOT NULL DEFAULT '[]',
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS studio_dnc_list (
    phone_e164 TEXT PRIMARY KEY,
    reason TEXT NOT NULL DEFAULT 'recipient_opt_out',
    call_id TEXT NOT NULL DEFAULT '',
    created_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS studio_telephony_calls (
    call_id TEXT PRIMARY KEY,
    call_request_id TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL,
    provider TEXT NOT NULL DEFAULT 'loopback_sim',
    provider_call_sid TEXT NOT NULL DEFAULT '',
    recipient_e164 TEXT NOT NULL,
    voice_id TEXT NOT NULL,
    approved INTEGER NOT NULL DEFAULT 0,
    brief_json TEXT NOT NULL DEFAULT '{}',
    transcript_json TEXT NOT NULL DEFAULT '[]',
    notes_json TEXT NOT NULL DEFAULT '[]',
    recording_consent INTEGER,
    outcome TEXT NOT NULL DEFAULT '',
    lease_id TEXT NOT NULL DEFAULT '',
    artifact_uris_json TEXT NOT NULL DEFAULT '[]',
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_studio_telephony_state ON studio_telephony_calls(state);

CREATE TABLE IF NOT EXISTS studio_preferences (
    pref_key TEXT PRIMARY KEY,
    pref_value_json TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS studio_pipelines (
    pipeline_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    version TEXT NOT NULL DEFAULT '1.0.0',
    is_template INTEGER NOT NULL DEFAULT 0,
    spec_json TEXT NOT NULL,
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS studio_pipeline_runs (
    run_id TEXT PRIMARY KEY,
    pipeline_id TEXT NOT NULL,
    status TEXT NOT NULL,
    current_stage TEXT NOT NULL DEFAULT '',
    plan_json TEXT NOT NULL DEFAULT '{}',
    inputs_json TEXT NOT NULL DEFAULT '{}',
    stage_states_json TEXT NOT NULL DEFAULT '{}',
    outputs_json TEXT NOT NULL DEFAULT '{}',
    logs_json TEXT NOT NULL DEFAULT '[]',
    error_code TEXT NOT NULL DEFAULT '',
    error_message TEXT NOT NULL DEFAULT '',
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL,
    finished_utc TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_studio_pipeline_runs_status ON studio_pipeline_runs(status);
"""


class StudioDatabase:
    """Thread-safe SQLite WAL database wrapper for Audio Studio state."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = (db_path or resolve_studio_paths().db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._open()
            try:
                conn.executescript(_SCHEMA_SQL)
                conn.commit()
            finally:
                conn.close()

    @contextmanager
    def transaction(self) -> Generator[sqlite3.Connection, None, None]:
        """Execute statements atomically inside a serialized SQLite transaction."""
        with self._lock:
            conn = self._open()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def backup_to(self, dest_path: Path) -> dict[str, object]:
        """Perform an online SQLite WAL backup atomically to `dest_path`."""
        dst = Path(dest_path).expanduser().resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.with_name(f".{dst.name}.tmp")
        with self._lock:
            src_conn = self._open()
            dst_conn = sqlite3.connect(str(tmp_dst), timeout=15.0)
            try:
                src_conn.backup(dst_conn)
                dst_conn.commit()
            finally:
                dst_conn.close()
                src_conn.close()
            tmp_dst.replace(dst)
        return {"ok": True, "backup_path": str(dst), "size_bytes": dst.stat().st_size}

    def restore_from(self, backup_path: Path) -> dict[str, object]:
        """Restore the SQLite database atomically from a previously verified backup file."""
        src = Path(backup_path).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Backup database not found: {src}")
        with self._lock:
            bak_conn = sqlite3.connect(str(src), timeout=15.0)
            try:
                chk = bak_conn.execute("PRAGMA integrity_check;").fetchone()
                if not chk or str(chk[0]).lower() != "ok":
                    raise RuntimeError(f"Backup failed SQLite integrity_check: {chk}")
                dst_conn = self._open()
                try:
                    bak_conn.backup(dst_conn)
                    dst_conn.commit()
                finally:
                    dst_conn.close()
            finally:
                bak_conn.close()
            self._init_schema()
        return {"ok": True, "restored_from": str(src), "db_path": str(self.db_path)}
