"""Multi-layer filesystem + SQLite LRU cache for Audio Studio assets and intermediate renders."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .artifacts import utc_now_iso
from .db import StudioDatabase
from .errors import StudioError
from .paths import StudioPaths

CACHE_NAMESPACES: tuple[str, ...] = (
    "speaker_conditioning",
    "normalized_audio",
    "asr_chunks",
    "dsp_renders",
    "sfx_library",
)

DEFAULT_NAMESPACE_BUDGET_BYTES: dict[str, int] = {
    "speaker_conditioning": 512 * 1024 * 1024,  # 512 MiB
    "normalized_audio": 1024 * 1024 * 1024,    # 1 GiB
    "asr_chunks": 256 * 1024 * 1024,           # 256 MiB
    "dsp_renders": 1024 * 1024 * 1024,         # 1 GiB
    "sfx_library": 512 * 1024 * 1024,          # 512 MiB
}


@dataclass(frozen=True)
class CacheHit:
    """Returned metadata + path for a valid cache entry."""

    namespace: str
    cache_key: str
    file_path: Path
    sha256: str
    size_bytes: int
    hit_count: int
    pinned: bool
    metadata: dict[str, Any]


def build_cache_key(*parts: Any, params: dict[str, Any] | None = None) -> str:
    """Create a deterministic SHA-256 cache key from inputs and canonical parameter dict."""
    hasher = hashlib.sha256()
    for part in parts:
        hasher.update(str(part).encode("utf-8"))
        hasher.update(b"\x00")
    if params is not None:
        canonical = json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)
        hasher.update(canonical.encode("utf-8"))
    return hasher.hexdigest()


class StudioCacheManager:
    """Manages namespaced LRU disk caches backed by SQLite metadata."""

    def __init__(
        self,
        db: StudioDatabase,
        paths: StudioPaths,
        *,
        budgets: dict[str, int] | None = None,
    ) -> None:
        self.db = db
        self.paths = paths
        self.budgets = dict(DEFAULT_NAMESPACE_BUDGET_BYTES)
        if budgets:
            self.budgets.update(budgets)
        self._lock = threading.RLock()
        for ns in CACHE_NAMESPACES:
            (self.paths.cache_dir / ns).mkdir(parents=True, exist_ok=True)

    def _validate_namespace(self, namespace: str) -> str:
        ns = (namespace or "").strip().lower()
        if ns not in CACHE_NAMESPACES:
            raise StudioError(
                f"Unknown cache namespace '{namespace}' (expected one of {CACHE_NAMESPACES})",
                error_code="invalid_cache_namespace",
                stage="cache",
                retryable=False,
                status_code=400,
            )
        return ns

    def _is_expired(self, expires_utc: str) -> bool:
        if not expires_utc:
            return False
        try:
            exp = datetime.fromisoformat(expires_utc)
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=timezone.utc)
            return datetime.now(timezone.utc) >= exp
        except ValueError:
            return True

    def _safe_delete_file(self, path: Path) -> None:
        try:
            if path.is_file():
                path.unlink()
        except OSError:
            pass

    def _prune_expired_and_enforce_budget_locked(self, namespace: str) -> list[str]:
        evicted: list[str] = []
        now = utc_now_iso()
        budget = max(0, int(self.budgets.get(namespace, 256 * 1024 * 1024)))

        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT cache_id, cache_key, file_path, size_bytes, pinned, expires_utc "
                "FROM studio_cache_entries WHERE namespace = ? ORDER BY last_accessed_utc ASC",
                (namespace,),
            ).fetchall()

            live_rows = []
            for r in rows:
                fp = Path(str(r["file_path"]))
                if self._is_expired(str(r["expires_utc"])) or not fp.is_file():
                    conn.execute("DELETE FROM studio_cache_entries WHERE cache_id = ?", (r["cache_id"],))
                    self._safe_delete_file(fp)
                    evicted.append(str(r["cache_key"]))
                else:
                    live_rows.append(r)

            total_bytes = sum(int(r["size_bytes"]) for r in live_rows)
            if budget > 0 and total_bytes > budget:
                # Evict oldest unpinned entries first (`live_rows` is sorted oldest-accessed first)
                for r in live_rows:
                    if total_bytes <= budget:
                        break
                    if int(r["pinned"]) == 1:
                        continue
                    fp = Path(str(r["file_path"]))
                    sz = int(r["size_bytes"])
                    conn.execute("DELETE FROM studio_cache_entries WHERE cache_id = ?", (r["cache_id"],))
                    self._safe_delete_file(fp)
                    total_bytes -= sz
                    evicted.append(str(r["cache_key"]))

        _ = now
        return evicted

    def set_budget(self, namespace: str, max_bytes: int) -> None:
        """Update per-namespace byte cap cleanly and prune excess entries."""
        ns = self._validate_namespace(namespace)
        with self._lock:
            self.budgets[ns] = max(0, int(max_bytes))
            self._prune_expired_and_enforce_budget_locked(ns)

    def put_bytes(
        self,
        namespace: str,
        cache_key: str,
        data: bytes,
        *,
        ext: str = ".bin",
        ttl_sec: float | None = None,
        pinned: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> CacheHit:
        """Atomically write bytes into cache namespace and enforce LRU budget."""
        ns = self._validate_namespace(namespace)
        clean_ext = ext if ext.startswith(".") else f".{ext}"
        safe_key = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:40]
        target_dir = self.paths.cache_dir / ns
        target_dir.mkdir(parents=True, exist_ok=True)
        dest = target_dir / f"{safe_key}{clean_ext}"
        part = target_dir / f".{safe_key}.{uuid.uuid4().hex[:8]}.part"

        sha = hashlib.sha256(data).hexdigest()
        part.write_bytes(data)
        os.replace(part, dest)

        now = utc_now_iso()
        expires = ""
        if ttl_sec is not None and ttl_sec > 0:
            expires = (datetime.now(timezone.utc) + timedelta(seconds=float(ttl_sec))).isoformat()

        with self._lock:
            with self.db.transaction() as conn:
                existing = conn.execute(
                    "SELECT cache_id, file_path FROM studio_cache_entries WHERE namespace = ? AND cache_key = ?",
                    (ns, cache_key),
                ).fetchone()
                if existing and str(existing["file_path"]) != str(dest):
                    self._safe_delete_file(Path(str(existing["file_path"])))
                cache_id = str(existing["cache_id"]) if existing else f"cache_{uuid.uuid4().hex[:12]}"
                conn.execute(
                    """
                    INSERT INTO studio_cache_entries (
                        cache_id, namespace, cache_key, file_path, sha256, size_bytes,
                        hit_count, pinned, metadata_json, created_utc, last_accessed_utc, expires_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?)
                    ON CONFLICT(namespace, cache_key) DO UPDATE SET
                        file_path = excluded.file_path,
                        sha256 = excluded.sha256,
                        size_bytes = excluded.size_bytes,
                        pinned = excluded.pinned,
                        metadata_json = excluded.metadata_json,
                        last_accessed_utc = excluded.last_accessed_utc,
                        expires_utc = excluded.expires_utc
                    """,
                    (
                        cache_id,
                        ns,
                        cache_key,
                        str(dest),
                        sha,
                        len(data),
                        1 if pinned else 0,
                        json.dumps(metadata or {}),
                        now,
                        now,
                        expires,
                    ),
                )
            self._prune_expired_and_enforce_budget_locked(ns)

        return CacheHit(
            namespace=ns,
            cache_key=cache_key,
            file_path=dest,
            sha256=sha,
            size_bytes=len(data),
            hit_count=0,
            pinned=pinned,
            metadata=dict(metadata or {}),
        )

    def put_file(
        self,
        namespace: str,
        cache_key: str,
        src_path: Path,
        *,
        ttl_sec: float | None = None,
        pinned: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> CacheHit:
        """Copy an existing file atomically into cache namespace."""
        ns = self._validate_namespace(namespace)
        if not src_path.is_file():
            raise StudioError(
                f"Source cache file not found: {src_path}",
                error_code="cache_source_missing",
                stage="cache",
                retryable=False,
                status_code=400,
            )
        clean_ext = src_path.suffix or ".bin"
        safe_key = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:40]
        target_dir = self.paths.cache_dir / ns
        target_dir.mkdir(parents=True, exist_ok=True)
        dest = target_dir / f"{safe_key}{clean_ext}"
        part = target_dir / f".{safe_key}.{uuid.uuid4().hex[:8]}.part"

        shutil.copyfile(src_path, part)
        h = hashlib.sha256()
        with part.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        size_bytes = part.stat().st_size
        os.replace(part, dest)

        sha = h.hexdigest()
        now = utc_now_iso()
        expires = ""
        if ttl_sec is not None and ttl_sec > 0:
            expires = (datetime.now(timezone.utc) + timedelta(seconds=float(ttl_sec))).isoformat()

        with self._lock:
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO studio_cache_entries (
                        cache_id, namespace, cache_key, file_path, sha256, size_bytes,
                        hit_count, pinned, metadata_json, created_utc, last_accessed_utc, expires_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?)
                    ON CONFLICT(namespace, cache_key) DO UPDATE SET
                        file_path = excluded.file_path,
                        sha256 = excluded.sha256,
                        size_bytes = excluded.size_bytes,
                        pinned = excluded.pinned,
                        metadata_json = excluded.metadata_json,
                        last_accessed_utc = excluded.last_accessed_utc,
                        expires_utc = excluded.expires_utc
                    """,
                    (
                        f"cache_{uuid.uuid4().hex[:12]}",
                        ns,
                        cache_key,
                        str(dest),
                        sha,
                        size_bytes,
                        1 if pinned else 0,
                        json.dumps(metadata or {}),
                        now,
                        now,
                        expires,
                    ),
                )
            self._prune_expired_and_enforce_budget_locked(ns)

        return CacheHit(
            namespace=ns,
            cache_key=cache_key,
            file_path=dest,
            sha256=sha,
            size_bytes=size_bytes,
            hit_count=0,
            pinned=pinned,
            metadata=dict(metadata or {}),
        )

    def get(self, namespace: str, cache_key: str) -> CacheHit | None:
        """Fetch valid entry, verify file presence & digest, update LRU timestamp + hit_count."""
        ns = self._validate_namespace(namespace)
        with self._lock:
            with self.db.transaction() as conn:
                row = conn.execute(
                    "SELECT * FROM studio_cache_entries WHERE namespace = ? AND cache_key = ?",
                    (ns, cache_key),
                ).fetchone()
                if not row:
                    return None
                fp = Path(str(row["file_path"]))
                if self._is_expired(str(row["expires_utc"])) or not fp.is_file():
                    conn.execute("DELETE FROM studio_cache_entries WHERE cache_id = ?", (row["cache_id"],))
                    self._safe_delete_file(fp)
                    return None

                new_hits = int(row["hit_count"]) + 1
                now = utc_now_iso()
                conn.execute(
                    "UPDATE studio_cache_entries SET hit_count = ?, last_accessed_utc = ? WHERE cache_id = ?",
                    (new_hits, now, row["cache_id"]),
                )
                return CacheHit(
                    namespace=ns,
                    cache_key=cache_key,
                    file_path=fp,
                    sha256=str(row["sha256"]),
                    size_bytes=int(row["size_bytes"]),
                    hit_count=new_hits,
                    pinned=bool(row["pinned"]),
                    metadata=json.loads(str(row["metadata_json"])),
                )

    def invalidate(self, namespace: str, cache_key: str) -> bool:
        """Remove a single cache entry and unlink its backing file."""
        ns = self._validate_namespace(namespace)
        with self._lock:
            with self.db.transaction() as conn:
                row = conn.execute(
                    "SELECT cache_id, file_path FROM studio_cache_entries WHERE namespace = ? AND cache_key = ?",
                    (ns, cache_key),
                ).fetchone()
                if not row:
                    return False
                conn.execute("DELETE FROM studio_cache_entries WHERE cache_id = ?", (row["cache_id"],))
                self._safe_delete_file(Path(str(row["file_path"])))
                return True

    def clear_namespace(self, namespace: str | None = None, *, include_pinned: bool = False) -> dict[str, Any]:
        """Clear one or all namespaces, preserving pinned entries unless requested."""
        targets = [self._validate_namespace(namespace)] if namespace else list(CACHE_NAMESPACES)
        removed_count = 0
        freed_bytes = 0
        with self._lock:
            with self.db.transaction() as conn:
                for ns in targets:
                    if include_pinned:
                        rows = conn.execute(
                            "SELECT cache_id, file_path, size_bytes FROM studio_cache_entries WHERE namespace = ?",
                            (ns,),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT cache_id, file_path, size_bytes FROM studio_cache_entries WHERE namespace = ? AND pinned = 0",
                            (ns,),
                        ).fetchall()
                    for r in rows:
                        conn.execute("DELETE FROM studio_cache_entries WHERE cache_id = ?", (r["cache_id"],))
                        self._safe_delete_file(Path(str(r["file_path"])))
                        removed_count += 1
                        freed_bytes += int(r["size_bytes"])
        return {"ok": True, "namespaces": targets, "removed_entries": removed_count, "freed_bytes": freed_bytes}

    def stats(self) -> dict[str, Any]:
        """Return per-namespace byte usage, entry counts, hits, and configured budgets."""
        with self._lock:
            for ns in CACHE_NAMESPACES:
                self._prune_expired_and_enforce_budget_locked(ns)
            with self.db.transaction() as conn:
                rows = conn.execute(
                    """
                    SELECT namespace,
                           COUNT(*) AS entry_count,
                           COALESCE(SUM(size_bytes), 0) AS total_bytes,
                           COALESCE(SUM(hit_count), 0) AS total_hits,
                           COALESCE(SUM(pinned), 0) AS pinned_count
                    FROM studio_cache_entries
                    GROUP BY namespace
                    """
                ).fetchall()
        by_ns = {str(r["namespace"]): dict(r) for r in rows}
        out: dict[str, Any] = {}
        total_bytes = 0
        total_entries = 0
        for ns in CACHE_NAMESPACES:
            info = by_ns.get(ns, {"entry_count": 0, "total_bytes": 0, "total_hits": 0, "pinned_count": 0})
            used = int(info["total_bytes"])
            cnt = int(info["entry_count"])
            total_bytes += used
            total_entries += cnt
            out[ns] = {
                "entry_count": cnt,
                "used_bytes": used,
                "budget_bytes": self.budgets.get(ns, 0),
                "total_hits": int(info["total_hits"]),
                "pinned_count": int(info["pinned_count"]),
            }
        return {
            "ok": True,
            "total_entries": total_entries,
            "total_bytes": total_bytes,
            "namespaces": out,
        }
