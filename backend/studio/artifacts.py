"""Artifact store, opaque `audio://` URI resolution, and lineage tracking."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO

from .db import StudioDatabase
from .errors import StudioError
from .paths import StudioPaths, resolve_studio_paths

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_URI_RE = re.compile(r"^audio://([a-z0-9_-]+)/([A-Za-z0-9._-]+)$")


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp."""
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using bounded chunk reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(256 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class ArtifactStore:
    """Manages immutable audio/metadata artifacts on disk with SQLite lineage."""

    def __init__(self, db: StudioDatabase, paths: StudioPaths | None = None) -> None:
        self.db = db
        self.paths = paths or resolve_studio_paths()

    def _ensure_within_roots(self, candidate: Path) -> Path:
        resolved = candidate.resolve()
        allowed_roots = (
            self.paths.artifacts_dir.resolve(),
            self.paths.jobs_dir.resolve(),
            self.paths.data_dir.resolve(),
        )
        for root in allowed_roots:
            try:
                resolved.relative_to(root)
                return resolved
            except ValueError:
                continue
        raise StudioError(
            "Artifact path escapes authorized Audio Studio storage root.",
            error_code="path_traversal_denied",
            stage="artifacts",
            retryable=False,
            status_code=403,
        )

    def sanitize_filename(self, filename: str, default: str = "upload.bin") -> str:
        """Sanitize an untrusted upload filename."""
        base = Path(filename or default).name
        cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
        return cleaned[:120] or default

    def save_stream_upload(
        self,
        stream: BinaryIO,
        *,
        filename: str,
        kind: str = "uploaded_audio",
        max_bytes: int = 512 * 1024 * 1024,
        media_type: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Stream an uploaded file directly to disk without buffering all bytes in RAM."""
        artifact_id = f"art_{uuid.uuid4().hex[:12]}"
        safe_name = self.sanitize_filename(filename)
        dest_dir = self.paths.artifacts_dir / artifact_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = self._ensure_within_roots(dest_dir / safe_name)

        total = 0
        digest = hashlib.sha256()
        try:
            with dest_path.open("wb") as out:
                while chunk := stream.read(256 * 1024):
                    total += len(chunk)
                    if total > max_bytes:
                        raise StudioError(
                            f"Upload exceeds maximum allowed size ({max_bytes} bytes).",
                            error_code="payload_too_large",
                            stage="upload",
                            retryable=False,
                            status_code=413,
                        )
                    digest.update(chunk)
                    out.write(chunk)
        except Exception:
            if dest_path.exists():
                dest_path.unlink(missing_ok=True)
            raise

        if total == 0:
            dest_path.unlink(missing_ok=True)
            raise StudioError(
                "Uploaded file is empty.",
                error_code="empty_upload",
                stage="upload",
                retryable=False,
                status_code=400,
            )

        guessed_mime = media_type or (mimetypes.guess_type(safe_name)[0] or "application/octet-stream")
        return self.register_file(
            dest_path,
            artifact_id=artifact_id,
            kind=kind,
            media_type=guessed_mime,
            sha256_hex=digest.hexdigest(),
            size_bytes=total,
            metadata={"original_filename": safe_name, **(metadata or {})},
        )

    def register_file(
        self,
        file_path: Path,
        *,
        artifact_id: str | None = None,
        uri_namespace: str = "artifacts",
        kind: str = "audio",
        media_type: str = "",
        sample_rate: int | None = None,
        channels: int | None = None,
        duration_s: float | None = None,
        parent_ids: list[str] | None = None,
        job_id: str = "",
        task: str = "",
        model_id: str = "",
        model_revision: str = "",
        runtime_version: str = "",
        parameters: dict[str, Any] | None = None,
        processing_graph: list[dict[str, Any]] | None = None,
        resource_profile: dict[str, Any] | None = None,
        license_provenance: dict[str, Any] | None = None,
        synthetic: bool = False,
        consent_id: str = "",
        metadata: dict[str, Any] | None = None,
        sha256_hex: str | None = None,
        size_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Register an existing file inside studio storage with full lineage."""
        resolved = self._ensure_within_roots(file_path)
        if not resolved.is_file():
            raise StudioError(
                f"Artifact file does not exist: {resolved.name}",
                error_code="artifact_file_missing",
                stage="artifacts",
                retryable=False,
                status_code=404,
            )

        aid = artifact_id or f"art_{uuid.uuid4().hex[:12]}"
        ns = re.sub(r"[^a-z0-9_-]", "", (uri_namespace or "artifacts").lower()) or "artifacts"
        uri = f"audio://{ns}/{aid}"
        digest = sha256_hex or sha256_file(resolved)
        sz = size_bytes if size_bytes is not None else resolved.stat().st_size
        mime = media_type or (mimetypes.guess_type(resolved.name)[0] or "application/octet-stream")
        now = utc_now_iso()

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO studio_artifacts (
                    artifact_id, uri, kind, file_path, sha256, size_bytes, media_type,
                    sample_rate, channels, duration_s, parent_ids_json, job_id, task,
                    model_id, model_revision, runtime_version, parameters_json,
                    processing_graph_json, resource_profile_json, license_provenance_json,
                    synthetic, consent_id, metadata_json, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    uri,
                    kind,
                    str(resolved),
                    digest,
                    sz,
                    mime,
                    sample_rate,
                    channels,
                    duration_s,
                    json.dumps(parent_ids or []),
                    job_id,
                    task,
                    model_id,
                    model_revision,
                    runtime_version,
                    json.dumps(parameters or {}),
                    json.dumps(processing_graph or []),
                    json.dumps(resource_profile or {}),
                    json.dumps(license_provenance or {}),
                    1 if synthetic else 0,
                    consent_id,
                    json.dumps(metadata or {}),
                    now,
                ),
            )
        return self.get_artifact(aid) or {}

    def get_artifact(self, uri_or_id: str, *, include_path: bool = False) -> dict[str, Any] | None:
        """Fetch artifact metadata and lineage without leaking host paths unless requested."""
        ref = (uri_or_id or "").strip()
        if not ref:
            return None
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM studio_artifacts WHERE artifact_id = ? OR uri = ?",
                (ref, ref),
            ).fetchone()
        if not row:
            return None
        data = dict(row)
        data["parent_ids"] = json.loads(data.pop("parent_ids_json"))
        data["parameters"] = json.loads(data.pop("parameters_json"))
        data["processing_graph"] = json.loads(data.pop("processing_graph_json"))
        data["resource_profile"] = json.loads(data.pop("resource_profile_json"))
        data["license_provenance"] = json.loads(data.pop("license_provenance_json"))
        data["metadata"] = json.loads(data.pop("metadata_json"))
        data["synthetic"] = bool(data["synthetic"])
        file_path = data.pop("file_path")
        if include_path:
            data["file_path"] = file_path
        return data

    def resolve_artifact_path(self, uri_or_id: str) -> Path:
        """Resolve an `audio://` URI or artifact ID to a verified file inside studio roots."""
        ref = (uri_or_id or "").strip()
        if ref.startswith("audio://") and not _URI_RE.match(ref):
            raise StudioError(
                f"Malformed audio URI: {ref}",
                error_code="invalid_artifact_uri",
                stage="artifacts",
                retryable=False,
                status_code=400,
            )
        if not ref or ".." in ref or "/" in ref.removeprefix("audio://").split("/", 1)[-1] and not ref.startswith("audio://"):
            pass

        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT file_path FROM studio_artifacts WHERE artifact_id = ? OR uri = ?",
                (ref, ref),
            ).fetchone()
        if not row:
            raise StudioError(
                f"Artifact not found: {ref}",
                error_code="artifact_not_found",
                stage="artifacts",
                retryable=False,
                status_code=404,
            )
        resolved = self._ensure_within_roots(Path(row["file_path"]))
        if not resolved.is_file():
            raise StudioError(
                f"Artifact payload missing on disk: {ref}",
                error_code="artifact_file_missing",
                stage="artifacts",
                retryable=False,
                status_code=404,
            )
        return resolved
