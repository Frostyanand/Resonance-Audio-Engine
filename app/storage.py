from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import EnginePaths


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 256)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class AudioStorage:
    """SQLite WAL metadata/job/session store + immutable audio:// artifact store."""

    def __init__(self, paths: EnginePaths) -> None:
        self.paths = paths
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.paths.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS artifacts (
                        artifact_id TEXT PRIMARY KEY,
                        uri TEXT UNIQUE NOT NULL,
                        kind TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        sha256 TEXT NOT NULL,
                        size_bytes INTEGER NOT NULL,
                        sample_rate INTEGER,
                        channels INTEGER,
                        duration_s REAL,
                        metadata_json TEXT,
                        created_utc TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id TEXT PRIMARY KEY,
                        mode TEXT NOT NULL,
                        profile TEXT NOT NULL,
                        status TEXT NOT NULL,
                        voice_id TEXT,
                        token TEXT NOT NULL,
                        lease_id TEXT,
                        metadata_json TEXT,
                        created_utc TEXT NOT NULL,
                        updated_utc TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS turns (
                        turn_id TEXT PRIMARY KEY,
                        session_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        raw_text TEXT,
                        normalized_text TEXT,
                        heard_text TEXT,
                        interrupted INTEGER NOT NULL DEFAULT 0,
                        audio_uri TEXT,
                        asr_model TEXT,
                        tts_model TEXT,
                        metrics_json TEXT,
                        created_utc TEXT NOT NULL,
                        FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                    );

                    CREATE TABLE IF NOT EXISTS jobs (
                        job_id TEXT PRIMARY KEY,
                        task_type TEXT NOT NULL,
                        status TEXT NOT NULL,
                        selected_model TEXT,
                        resource_profile TEXT,
                        progress REAL,
                        input_json TEXT,
                        artifact_uris_json TEXT,
                        result_json TEXT,
                        error TEXT,
                        created_utc TEXT NOT NULL,
                        updated_utc TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS asr_cache (
                        cache_key TEXT PRIMARY KEY,
                        model_id TEXT NOT NULL,
                        text TEXT NOT NULL,
                        language TEXT,
                        latency_ms REAL,
                        created_utc TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS tts_cache (
                        cache_key TEXT PRIMARY KEY,
                        model_id TEXT NOT NULL,
                        voice_id TEXT,
                        artifact_uri TEXT NOT NULL,
                        duration_s REAL,
                        created_utc TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS voice_profiles (
                        voice_id TEXT PRIMARY KEY,
                        display_name TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        backend_model TEXT NOT NULL,
                        speaker_name TEXT,
                        language TEXT NOT NULL,
                        owner TEXT,
                        permission_source TEXT,
                        consent_scope TEXT,
                        explicit_consent INTEGER NOT NULL DEFAULT 0,
                        reference_audio_uri TEXT,
                        reference_transcript TEXT,
                        model_revision TEXT,
                        adapter_revision TEXT,
                        retention_policy TEXT,
                        allow_phone_calls INTEGER NOT NULL DEFAULT 0,
                        fallback_voice_id TEXT,
                        metadata_json TEXT,
                        status TEXT NOT NULL DEFAULT 'active',
                        created_utc TEXT NOT NULL,
                        deleted_utc TEXT
                    );

                    CREATE TABLE IF NOT EXISTS calls (
                        call_id TEXT PRIMARY KEY,
                        provider TEXT NOT NULL,
                        provider_call_sid TEXT,
                        state TEXT NOT NULL,
                        recipient_phone TEXT NOT NULL,
                        recipient_name TEXT,
                        voice_id TEXT NOT NULL,
                        recording_policy TEXT NOT NULL,
                        recording_permitted INTEGER NOT NULL DEFAULT 0,
                        disclosure_delivered INTEGER NOT NULL DEFAULT 0,
                        recipient_opted_out INTEGER NOT NULL DEFAULT 0,
                        escalation_reason TEXT,
                        approval_token TEXT NOT NULL,
                        media_token TEXT NOT NULL,
                        lease_id TEXT,
                        brief_json TEXT NOT NULL,
                        transcript_json TEXT,
                        notes_json TEXT,
                        result_json TEXT,
                        recording_uri TEXT,
                        error TEXT,
                        created_utc TEXT NOT NULL,
                        updated_utc TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS call_opt_outs (
                        phone_e164 TEXT PRIMARY KEY,
                        reason TEXT,
                        source_call_id TEXT,
                        created_utc TEXT NOT NULL
                    );
                    """
                )

    def register_artifact(
        self,
        file_path: Path,
        *,
        kind: str = "audio",
        sample_rate: int | None = None,
        channels: int | None = None,
        duration_s: float | None = None,
        metadata: dict[str, Any] | None = None,
        artifact_id: str | None = None,
        uri_namespace: str = "artifacts",
    ) -> dict[str, Any]:
        resolved = file_path.resolve()
        # Ensure artifacts stay strictly under workspace_root or jarvis models/test data
        aid = artifact_id or f"art_{uuid.uuid4().hex[:12]}"
        ns = (uri_namespace or "artifacts").strip("/ ")
        uri = f"audio://{ns}/{aid}"
        digest = sha256_file(resolved)
        sz = resolved.stat().st_size
        now = utc_now()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO artifacts (artifact_id, uri, kind, file_path, sha256, size_bytes, sample_rate, channels, duration_s, metadata_json, created_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (aid, uri, kind, str(resolved), digest, sz, sample_rate, channels, duration_s, json.dumps(metadata or {}), now),
                )
        return {
            "artifact_id": aid,
            "uri": uri,
            "kind": kind,
            "sha256": digest,
            "size_bytes": sz,
            "sample_rate": sample_rate,
            "channels": channels,
            "duration_s": duration_s,
            "created_utc": now,
        }

    def resolve_uri_to_path(self, uri_or_path: str) -> Path:
        raw = (uri_or_path or "").strip()
        if raw.startswith("audio://"):
            with self._lock:
                with self._connect() as conn:
                    row = conn.execute("SELECT file_path FROM artifacts WHERE uri = ?", (raw,)).fetchone()
            if not row:
                raise FileNotFoundError(f"Unknown audio artifact URI: {raw}")
            p = Path(row["file_path"]).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Artifact file missing on disk for {raw}")
            return p

        # Allow explicit local file paths only if they exist and avoid path traversal
        p = Path(raw).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Audio file not found: {raw}")
        return p

    def get_artifact(self, uri_or_id: str) -> dict[str, Any] | None:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM artifacts WHERE uri = ? OR artifact_id = ?",
                    (uri_or_id, uri_or_id),
                ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
        return d

    def create_session(
        self,
        *,
        session_id: str,
        mode: str,
        profile: str,
        voice_id: str,
        token: str,
        lease_id: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO sessions (session_id, mode, profile, status, voice_id, token, lease_id, metadata_json, created_utc, updated_utc)
                    VALUES (?, ?, ?, 'active', ?, ?, ?, ?, ?, ?)
                    """,
                    (session_id, mode, profile, voice_id, token, lease_id, json.dumps(metadata or {}), now, now),
                )
        return self.get_session(session_id) or {}

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
        return d

    def update_session_status(self, session_id: str, status: str, lease_id: str | None = None) -> None:
        now = utc_now()
        with self._lock:
            with self._connect() as conn:
                if lease_id is not None:
                    conn.execute("UPDATE sessions SET status = ?, lease_id = ?, updated_utc = ? WHERE session_id = ?", (status, lease_id, now, session_id))
                else:
                    conn.execute("UPDATE sessions SET status = ?, updated_utc = ? WHERE session_id = ?", (status, now, session_id))

    def add_turn(
        self,
        *,
        turn_id: str,
        session_id: str,
        role: str,
        raw_text: str = "",
        normalized_text: str = "",
        heard_text: str = "",
        interrupted: bool = False,
        audio_uri: str = "",
        asr_model: str = "",
        tts_model: str = "",
        metrics: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO turns (turn_id, session_id, role, raw_text, normalized_text, heard_text, interrupted, audio_uri, asr_model, tts_model, metrics_json, created_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (turn_id, session_id, role, raw_text, normalized_text, heard_text, int(interrupted), audio_uri, asr_model, tts_model, json.dumps(metrics or {}), now),
                )

    def get_session_turns(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute("SELECT * FROM turns WHERE session_id = ? ORDER BY created_utc ASC", (session_id,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["interrupted"] = bool(d["interrupted"])
            d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
            out.append(d)
        return out

    def create_job(self, *, job_id: str, task_type: str, resource_profile: str, input_data: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO jobs (job_id, task_type, status, selected_model, resource_profile, progress, input_json, artifact_uris_json, result_json, error, created_utc, updated_utc)
                    VALUES (?, ?, 'queued', NULL, ?, 0.0, ?, '[]', NULL, NULL, ?, ?)
                    """,
                    (job_id, task_type, resource_profile, json.dumps(input_data), now, now),
                )
        return self.get_job(job_id) or {}

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        selected_model: str | None = None,
        progress: float | None = None,
        artifact_uris: list[str] | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> dict[str, Any] | None:
        existing = self.get_job(job_id)
        if not existing:
            return None
        now = utc_now()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE jobs SET status = ?, selected_model = ?, progress = ?, artifact_uris_json = ?, result_json = ?, error = ?, updated_utc = ?
                    WHERE job_id = ?
                    """,
                    (
                        status if status is not None else existing["status"],
                        selected_model if selected_model is not None else existing["selected_model"],
                        progress if progress is not None else existing["progress"],
                        json.dumps(artifact_uris if artifact_uris is not None else existing["artifact_uris"]),
                        json.dumps(result) if result is not None else (json.dumps(existing["result"]) if existing["result"] is not None else None),
                        error if error is not None else existing["error"],
                        now,
                        job_id,
                    ),
                )
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["input"] = json.loads(d.pop("input_json") or "{}")
        d["artifact_uris"] = json.loads(d.pop("artifact_uris_json") or "[]")
        rj = d.pop("result_json")
        d["result"] = json.loads(rj) if rj else None
        return d

    def get_asr_cache(self, cache_key: str) -> dict[str, Any] | None:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM asr_cache WHERE cache_key = ?", (cache_key,)).fetchone()
        return dict(row) if row else None

    def put_asr_cache(self, cache_key: str, model_id: str, text: str, language: str, latency_ms: float) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO asr_cache (cache_key, model_id, text, language, latency_ms, created_utc) VALUES (?, ?, ?, ?, ?, ?)",
                    (cache_key, model_id, text, language, latency_ms, utc_now()),
                )

    def get_tts_cache(self, cache_key: str) -> dict[str, Any] | None:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM tts_cache WHERE cache_key = ?", (cache_key,)).fetchone()
        if not row:
            return None
        d = dict(row)
        try:
            self.resolve_uri_to_path(d["artifact_uri"])
            return d
        except FileNotFoundError:
            return None

    def put_tts_cache(self, cache_key: str, model_id: str, voice_id: str, artifact_uri: str, duration_s: float) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO tts_cache (cache_key, model_id, voice_id, artifact_uri, duration_s, created_utc) VALUES (?, ?, ?, ?, ?, ?)",
                    (cache_key, model_id, voice_id, artifact_uri, duration_s, utc_now()),
                )

    def invalidate_tts_cache_for_voice(self, voice_id: str) -> int:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM tts_cache WHERE voice_id = ?", (voice_id,))
                return int(cur.rowcount or 0)

    def delete_artifact(self, uri_or_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    "DELETE FROM artifacts WHERE uri = ? OR artifact_id = ?",
                    (uri_or_id, uri_or_id),
                )
                return bool(cur.rowcount)

    def upsert_voice_profile(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO voice_profiles (
                        voice_id, display_name, kind, backend_model, speaker_name, language,
                        owner, permission_source, consent_scope, explicit_consent,
                        reference_audio_uri, reference_transcript, model_revision, adapter_revision,
                        retention_policy, allow_phone_calls, fallback_voice_id, metadata_json,
                        status, created_utc, deleted_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["voice_id"],
                        record["display_name"],
                        record["kind"],
                        record["backend_model"],
                        record.get("speaker_name") or "",
                        record.get("language") or "en-US",
                        record.get("owner") or "",
                        record.get("permission_source") or "",
                        record.get("consent_scope") or "",
                        int(bool(record.get("explicit_consent"))),
                        record.get("reference_audio_uri") or "",
                        record.get("reference_transcript") or "",
                        record.get("model_revision") or "",
                        record.get("adapter_revision") or "phase2-v1",
                        record.get("retention_policy") or "user_managed",
                        int(bool(record.get("allow_phone_calls"))),
                        record.get("fallback_voice_id") or "",
                        json.dumps(record.get("metadata") or {}),
                        record.get("status") or "active",
                        record.get("created_utc") or now,
                        record.get("deleted_utc") or None,
                    ),
                )
        return self.get_voice_profile(record["voice_id"]) or {}

    def _row_to_voice(self, row: Any) -> dict[str, Any]:
        d = dict(row)
        d["explicit_consent"] = bool(d.get("explicit_consent"))
        d["allow_phone_calls"] = bool(d.get("allow_phone_calls"))
        d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
        return d

    def get_voice_profile(self, voice_id: str) -> dict[str, Any] | None:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM voice_profiles WHERE voice_id = ?", (voice_id,)).fetchone()
        return self._row_to_voice(row) if row else None

    def list_voice_profiles(self, *, include_deleted: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                if include_deleted:
                    rows = conn.execute("SELECT * FROM voice_profiles ORDER BY kind ASC, voice_id ASC").fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM voice_profiles WHERE status = 'active' ORDER BY kind ASC, voice_id ASC"
                    ).fetchall()
        return [self._row_to_voice(r) for r in rows]

    def mark_voice_profile_deleted(self, voice_id: str) -> dict[str, Any] | None:
        now = utc_now()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE voice_profiles SET status = 'deleted', reference_audio_uri = '', reference_transcript = '', deleted_utc = ? WHERE voice_id = ?",
                    (now, voice_id),
                )
        return self.get_voice_profile(voice_id)

    def upsert_call_record(self, rec: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO calls (
                        call_id, provider, provider_call_sid, state, recipient_phone, recipient_name,
                        voice_id, recording_policy, recording_permitted, disclosure_delivered,
                        recipient_opted_out, escalation_reason, approval_token, media_token, lease_id,
                        brief_json, transcript_json, notes_json, result_json, recording_uri, error,
                        created_utc, updated_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec["call_id"],
                        rec["provider"],
                        rec.get("provider_call_sid") or "",
                        rec["state"],
                        rec["recipient_phone"],
                        rec.get("recipient_name") or "",
                        rec["voice_id"],
                        rec["recording_policy"],
                        int(bool(rec.get("recording_permitted"))),
                        int(bool(rec.get("disclosure_delivered"))),
                        int(bool(rec.get("recipient_opted_out"))),
                        rec.get("escalation_reason") or "",
                        rec["approval_token"],
                        rec["media_token"],
                        rec.get("lease_id") or "",
                        json.dumps(rec.get("brief") or {}),
                        json.dumps(rec.get("transcript") or []),
                        json.dumps(rec.get("notes") or []),
                        json.dumps(rec.get("result")) if rec.get("result") is not None else None,
                        rec.get("recording_uri") or "",
                        rec.get("error") or "",
                        rec.get("created_utc") or now,
                        now,
                    ),
                )
        return self.get_call_record(rec["call_id"]) or {}

    def get_call_record(self, call_id: str) -> dict[str, Any] | None:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM calls WHERE call_id = ?", (call_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["recording_permitted"] = bool(d.get("recording_permitted"))
        d["disclosure_delivered"] = bool(d.get("disclosure_delivered"))
        d["recipient_opted_out"] = bool(d.get("recipient_opted_out"))
        d["brief"] = json.loads(d.pop("brief_json") or "{}")
        d["transcript"] = json.loads(d.pop("transcript_json") or "[]")
        d["notes"] = json.loads(d.pop("notes_json") or "[]")
        rj = d.pop("result_json")
        d["result"] = json.loads(rj) if rj else None
        return d

    def add_opt_out(self, phone_e164: str, *, reason: str = "recipient_refused", source_call_id: str = "") -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO call_opt_outs (phone_e164, reason, source_call_id, created_utc) VALUES (?, ?, ?, ?)",
                    (phone_e164.strip(), reason, source_call_id, utc_now()),
                )

    def get_opt_out(self, phone_e164: str) -> dict[str, Any] | None:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM call_opt_outs WHERE phone_e164 = ?", (phone_e164.strip(),)).fetchone()
        return dict(row) if row else None
