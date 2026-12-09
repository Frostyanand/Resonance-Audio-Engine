"""Persistent job state machine, idempotency, cancellation, and restart recovery."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Generator

from .artifacts import utc_now_iso
from .db import StudioDatabase
from .errors import StudioError
from .resource_adapter import CoreResourceAdapter, LeaseRequest, ResourceLease

TERMINAL_STATES: frozenset[str] = frozenset(
    {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT", "RESOURCE_DENIED"}
)

ACTIVE_STATES: frozenset[str] = frozenset(
    {
        "CREATED",
        "VALIDATING",
        "QUEUED",
        "WAITING_FOR_RESOURCES",
        "PREPARING",
        "RUNNING",
        "POSTPROCESSING",
        "QC",
    }
)

LEGAL_TRANSITIONS: dict[str, frozenset[str]] = {
    "CREATED": frozenset({"VALIDATING", "FAILED", "CANCELLED"}),
    "VALIDATING": frozenset({"QUEUED", "FAILED", "CANCELLED"}),
    "QUEUED": frozenset({"WAITING_FOR_RESOURCES", "PREPARING", "RUNNING", "CANCELLED", "FAILED", "TIMED_OUT", "RESOURCE_DENIED"}),
    "WAITING_FOR_RESOURCES": frozenset({"PREPARING", "RUNNING", "CANCELLED", "TIMED_OUT", "RESOURCE_DENIED", "FAILED"}),
    "PREPARING": frozenset({"RUNNING", "CANCELLED", "FAILED", "TIMED_OUT", "RESOURCE_DENIED"}),
    "RUNNING": frozenset({"POSTPROCESSING", "QC", "COMPLETED", "CANCELLED", "FAILED", "TIMED_OUT"}),
    "POSTPROCESSING": frozenset({"QC", "COMPLETED", "CANCELLED", "FAILED", "TIMED_OUT"}),
    "QC": frozenset({"COMPLETED", "CANCELLED", "FAILED"}),
    "COMPLETED": frozenset(),
    "FAILED": frozenset(),
    "CANCELLED": frozenset(),
    "TIMED_OUT": frozenset(),
    "RESOURCE_DENIED": frozenset(),
}


def compute_request_hash(task_type: str, input_data: dict[str, Any], parameters: dict[str, Any]) -> str:
    """Compute a deterministic hash for idempotency payload equivalence."""
    canonical = json.dumps(
        {"task_type": task_type, "input": input_data, "parameters": parameters},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class JobContext:
    """Execution handle passed to job worker functions."""

    job_id: str
    task_type: str
    input_data: dict[str, Any]
    parameters: dict[str, Any]
    cancel_event: threading.Event
    _manager: StudioJobManager
    resources: CoreResourceAdapter | None = None

    def is_cancelled(self) -> bool:
        """Return True if cancellation has been requested."""
        return self.cancel_event.is_set()

    def transition(
        self,
        new_status: str,
        *,
        stage: str | None = None,
        progress: float | None = None,
        message: str = "",
        selected_model: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """Advance the persistent job state safely."""
        self._manager.transition(
            self.job_id,
            new_status,
            stage=stage,
            progress=progress,
            message=message,
            selected_model=selected_model,
            payload=payload,
        )

    @contextmanager
    def lease_context(
        self,
        req: LeaseRequest,
        *,
        wait_timeout_sec: float = 0.0,
        poll_interval_sec: float = 0.25,
        heartbeat_sec: float = 15.0,
        auto_restore_on_release: bool = False,
        unload_on_release: bool = False,
    ) -> Generator[ResourceLease, None, None]:
        """Acquire a Jarvis Core lease for this job, moving to WAITING_FOR_RESOURCES on contention."""
        if self.resources is None:
            raise StudioError(
                "CoreResourceAdapter is not attached to this StudioJobManager",
                error_code="core_unavailable",
                stage="resource_allocation",
                retryable=True,
                status_code=503,
            )

        def _on_waiting(code: str, data: dict[str, Any]) -> None:
            self.transition(
                "WAITING_FOR_RESOURCES",
                stage="waiting_for_resources",
                progress=0.12,
                message=f"Waiting for Jarvis Core resources ({code})",
                payload={"core_code": code, "core_error": str(data.get("error") or "")},
            )

        with self.resources.acquire_context(
            req,
            wait_timeout_sec=wait_timeout_sec,
            poll_interval_sec=poll_interval_sec,
            on_waiting=_on_waiting,
            cancel_event=self.cancel_event,
            heartbeat_sec=heartbeat_sec,
            auto_restore_on_release=auto_restore_on_release,
            unload_on_release=unload_on_release,
        ) as lease:
            yield lease


JobHandler = Callable[[JobContext], dict[str, Any]]


def _builtin_noop_handler(ctx: JobContext) -> dict[str, Any]:
    ctx.transition("PREPARING", stage="preparing", progress=0.25, message="Preparing noop job")
    if ctx.is_cancelled():
        raise StudioError("Cancelled", error_code="cancelled", stage="preparing", retryable=False, status_code=499)
    ctx.transition("RUNNING", stage="running", progress=0.6, message="Executing noop job")
    ctx.transition("POSTPROCESSING", stage="postprocessing", progress=0.85, message="Postprocessing")
    ctx.transition("QC", stage="qc", progress=0.95, message="Running QC")
    return {"echo": ctx.input_data, "artifact_uris": []}


def _builtin_sleep_handler(ctx: JobContext) -> dict[str, Any]:
    duration_s = float(ctx.parameters.get("duration_s", 0.5))
    duration_s = max(0.01, min(30.0, duration_s))
    ctx.transition("PREPARING", stage="preparing", progress=0.15, message="Preparing sleep task")
    ctx.transition("RUNNING", stage="running", progress=0.35, message="Running cancellable task")
    deadline = time.monotonic() + duration_s
    while time.monotonic() < deadline:
        if ctx.is_cancelled():
            raise StudioError("Job cancelled during execution", error_code="cancelled", stage="running", retryable=False, status_code=499)
        time.sleep(0.02)
    ctx.transition("QC", stage="qc", progress=0.95, message="QC passed")
    return {"slept_s": duration_s, "artifact_uris": []}


def _builtin_core_lease_probe_handler(ctx: JobContext) -> dict[str, Any]:
    params = ctx.parameters
    req = LeaseRequest(
        task_type=str(params.get("workload_type") or "foreground_job"),
        engine=str(params.get("engine") or "gpu-slot"),
        model=str(params.get("model") or "probe-slot"),
        vram_est_mb=int(params.get("vram_est_mb", 0)),
        ram_est_mb=int(params.get("ram_est_mb", 0)),
        min_ram_mb=int(params.get("min_ram_mb", 0)),
        priority=int(params["priority"]) if "priority" in params else None,
        exclusive=bool(params["exclusive"]) if "exclusive" in params else None,
        protected_p0=bool(params["protected_p0"]) if "protected_p0" in params else None,
        ttl_sec=int(params.get("ttl_sec", 60)),
    )
    wait_timeout = float(params.get("wait_timeout_sec", 0.0))
    hold_s = max(0.0, min(5.0, float(params.get("hold_s", 0.05))))
    with ctx.lease_context(req, wait_timeout_sec=wait_timeout, poll_interval_sec=0.15) as lease:
        ctx.transition("PREPARING", stage="preparing", progress=0.3, message=f"Acquired lease {lease.lease_id}")
        ctx.transition("RUNNING", stage="running", progress=0.7, message="Holding Core resource lease")
        if hold_s > 0:
            deadline = time.monotonic() + hold_s
            while time.monotonic() < deadline:
                if ctx.is_cancelled():
                    raise StudioError("Job cancelled during lease hold", error_code="cancelled", stage="running", retryable=False, status_code=499)
                time.sleep(0.02)
        return {
            "lease_id": lease.lease_id,
            "priority": lease.priority,
            "exclusive": lease.exclusive,
            "protected_p0": lease.protected_p0,
            "evicted_leases": lease.evicted_leases,
            "snapshot_id": lease.snapshot_id,
            "artifact_uris": [],
        }


class StudioJobManager:
    """Thread-backed persistent job manager with restart recovery and idempotency."""

    def __init__(
        self,
        db: StudioDatabase,
        *,
        max_workers: int = 2,
        resources: CoreResourceAdapter | None = None,
    ) -> None:
        self.db = db
        self.resources = resources
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="studio-job")
        self._lock = threading.Lock()
        self._cancel_flags: dict[str, threading.Event] = {}
        self._futures: dict[str, Future[Any]] = {}
        self._handlers: dict[str, JobHandler] = {
            "noop": _builtin_noop_handler,
            "sleep_cancelable": _builtin_sleep_handler,
            "core_lease_probe": _builtin_core_lease_probe_handler,
        }

    def register_handler(self, task_type: str, handler: JobHandler) -> None:
        """Register an execution handler for a studio job type."""
        self._handlers[task_type] = handler

    def reconcile_interrupted_jobs(self) -> list[dict[str, Any]]:
        """Reconcile non-terminal jobs left behind by a previous process crash/restart."""
        reconciled: list[dict[str, Any]] = []
        now = utc_now_iso()
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM studio_jobs WHERE status NOT IN (?, ?, ?, ?, ?)",
                tuple(TERMINAL_STATES),
            ).fetchall()
            for row in rows:
                job_id = row["job_id"]
                resumable = bool(row["resumable"])
                if resumable:
                    new_status = "QUEUED"
                    msg = "Re-queued resumable job after service restart."
                    err_code = ""
                    err_msg = ""
                    finished = ""
                else:
                    new_status = "FAILED"
                    msg = "Job interrupted by service restart before completion."
                    err_code = "interrupted_by_restart"
                    err_msg = msg
                    finished = now
                conn.execute(
                    """
                    UPDATE studio_jobs
                    SET status = ?, stage = 'restart_recovery', error_code = ?,
                        error_message = ?, error_stage = ?, retryable = 1,
                        updated_utc = ?, finished_utc = ?
                    WHERE job_id = ?
                    """,
                    (new_status, err_code, err_msg, row["stage"], now, finished, job_id),
                )
                seq_row = conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq FROM studio_job_events WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                next_seq = int(seq_row["next_seq"]) if seq_row else 1
                conn.execute(
                    """
                    INSERT INTO studio_job_events (job_id, seq, status, stage, message, payload_json, created_utc)
                    VALUES (?, ?, ?, 'restart_recovery', ?, ?, ?)
                    """,
                    (
                        job_id,
                        next_seq,
                        new_status,
                        msg,
                        json.dumps({"previous_status": row["status"], "resumable": resumable}),
                        now,
                    ),
                )
                reconciled.append({"job_id": job_id, "previous_status": row["status"], "new_status": new_status})
        return reconciled

    def _row_to_dict(self, row: Any) -> dict[str, Any]:
        d = dict(row)
        d["resumable"] = bool(d["resumable"])
        d["retryable"] = bool(d["retryable"])
        d["input"] = json.loads(d.pop("input_json"))
        d["parameters"] = json.loads(d.pop("parameters_json"))
        d["artifact_uris"] = json.loads(d.pop("artifact_uris_json"))
        d["timings"] = json.loads(d.pop("timings_json"))
        raw_res = d.pop("result_json")
        d["result"] = json.loads(raw_res) if raw_res else None
        return d

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Return a job record by ID, or None if not found."""
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM studio_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def list_jobs(self, *, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """List recent jobs ordered newest first."""
        lim = max(1, min(500, int(limit)))
        with self.db.transaction() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM studio_jobs WHERE status = ? ORDER BY created_utc DESC LIMIT ?",
                    (status, lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM studio_jobs ORDER BY created_utc DESC LIMIT ?",
                    (lim,),
                ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_events(self, job_id: str, *, after_seq: int = 0) -> list[dict[str, Any]]:
        """Fetch persisted job lifecycle events."""
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT seq, status, stage, message, payload_json, created_utc "
                "FROM studio_job_events WHERE job_id = ? AND seq > ? ORDER BY seq ASC",
                (job_id, after_seq),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["payload"] = json.loads(item.pop("payload_json"))
            out.append(item)
        return out

    def transition(
        self,
        job_id: str,
        new_status: str,
        *,
        stage: str | None = None,
        progress: float | None = None,
        message: str = "",
        selected_model: str | None = None,
        artifact_uris: list[str] | None = None,
        result: dict[str, Any] | None = None,
        timings: dict[str, Any] | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        error_stage: str | None = None,
        retryable: bool | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate and persist a state transition atomically."""
        now = utc_now_iso()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM studio_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                raise StudioError(
                    f"Job not found: {job_id}",
                    error_code="job_not_found",
                    stage="jobs",
                    retryable=False,
                    status_code=404,
                )
            cur_status = str(row["status"])
            allowed = LEGAL_TRANSITIONS.get(cur_status, frozenset())
            if new_status != cur_status and new_status not in allowed:
                raise StudioError(
                    f"Illegal job transition {cur_status} -> {new_status}",
                    error_code="invalid_job_transition",
                    stage="jobs",
                    retryable=False,
                    status_code=409,
                    details={"job_id": job_id, "from": cur_status, "to": new_status},
                )

            existing_timings = json.loads(row["timings_json"])
            if timings:
                existing_timings.update(timings)

            next_stage = stage if stage is not None else row["stage"]
            next_prog = float(progress) if progress is not None else float(row["progress"])
            next_model = selected_model if selected_model is not None else row["selected_model"]
            next_uris = json.dumps(artifact_uris) if artifact_uris is not None else row["artifact_uris_json"]
            next_res = json.dumps(result) if result is not None else row["result_json"]
            finished = now if new_status in TERMINAL_STATES else row["finished_utc"]

            conn.execute(
                """
                UPDATE studio_jobs
                SET status = ?, stage = ?, progress = ?, selected_model = ?,
                    artifact_uris_json = ?, result_json = ?, timings_json = ?,
                    error_code = ?, error_message = ?, error_stage = ?, retryable = ?,
                    updated_utc = ?, finished_utc = ?
                WHERE job_id = ?
                """,
                (
                    new_status,
                    next_stage,
                    next_prog,
                    next_model,
                    next_uris,
                    next_res,
                    json.dumps(existing_timings),
                    error_code if error_code is not None else row["error_code"],
                    error_message if error_message is not None else row["error_message"],
                    error_stage if error_stage is not None else row["error_stage"],
                    (1 if retryable else 0) if retryable is not None else row["retryable"],
                    now,
                    finished,
                    job_id,
                ),
            )
            seq_row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq FROM studio_job_events WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            next_seq = int(seq_row["next_seq"]) if seq_row else 1
            conn.execute(
                """
                INSERT INTO studio_job_events (job_id, seq, status, stage, message, payload_json, created_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    next_seq,
                    new_status,
                    next_stage,
                    message or f"Transitioned to {new_status}",
                    json.dumps(payload or {}),
                    now,
                ),
            )
        return self.get_job(job_id) or {}

    def create_and_submit(
        self,
        *,
        task_type: str,
        input_data: dict[str, Any] | None = None,
        parameters: dict[str, Any] | None = None,
        resource_profile: str = "auto",
        idempotency_key: str = "",
        resumable: bool = False,
        execute_async: bool = True,
    ) -> tuple[dict[str, Any], bool]:
        """Create, validate, and enqueue a job with idempotency support. Returns (job, deduplicated)."""
        in_data = input_data or {}
        params = parameters or {}
        clean_key = (idempotency_key or "").strip()
        req_hash = compute_request_hash(task_type, in_data, params)

        if clean_key:
            with self.db.transaction() as conn:
                existing = conn.execute(
                    "SELECT request_hash, job_id FROM studio_idempotency WHERE idempotency_key = ?",
                    (clean_key,),
                ).fetchone()
                if existing:
                    if existing["request_hash"] != req_hash:
                        raise StudioError(
                            "Idempotency key reused with a different request payload.",
                            error_code="idempotency_conflict",
                            stage="validation",
                            retryable=False,
                            status_code=409,
                            details={"idempotency_key": clean_key, "existing_job_id": existing["job_id"]},
                        )
                    job = self.get_job(existing["job_id"])
                    if job is not None:
                        return job, True

        if task_type not in self._handlers:
            raise StudioError(
                f"Unsupported studio task_type '{task_type}'.",
                error_code="unsupported_task_type",
                stage="validation",
                retryable=False,
                status_code=400,
                details={"supported_tasks": sorted(self._handlers.keys())},
            )

        job_id = f"audjob_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO studio_jobs (
                    job_id, task_type, status, stage, resumable, resource_profile,
                    progress, input_json, parameters_json, idempotency_key, request_hash,
                    created_utc, updated_utc
                ) VALUES (?, ?, 'CREATED', 'created', ?, ?, 0.0, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    task_type,
                    1 if resumable else 0,
                    resource_profile,
                    json.dumps(in_data),
                    json.dumps(params),
                    clean_key,
                    req_hash,
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO studio_job_events (job_id, seq, status, stage, message, payload_json, created_utc)
                VALUES (?, 1, 'CREATED', 'created', 'Job created', '{}', ?)
                """,
                (job_id, now),
            )
            if clean_key:
                conn.execute(
                    """
                    INSERT INTO studio_idempotency (idempotency_key, request_hash, job_id, created_utc)
                    VALUES (?, ?, ?, ?)
                    """,
                    (clean_key, req_hash, job_id, now),
                )

        self.transition(job_id, "VALIDATING", stage="validating", progress=0.05, message="Validating inputs")
        self.transition(job_id, "QUEUED", stage="queued", progress=0.1, message="Queued for execution")

        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_flags[job_id] = cancel_ev

        if execute_async:
            fut = self._executor.submit(self._run_job, job_id, task_type, in_data, params, cancel_ev)
            with self._lock:
                self._futures[job_id] = fut
        else:
            self._run_job(job_id, task_type, in_data, params, cancel_ev)

        return (self.get_job(job_id) or {}), False

    def _run_job(
        self,
        job_id: str,
        task_type: str,
        input_data: dict[str, Any],
        parameters: dict[str, Any],
        cancel_ev: threading.Event,
    ) -> None:
        t0 = time.perf_counter()
        handler = self._handlers[task_type]
        ctx = JobContext(
            job_id=job_id,
            task_type=task_type,
            input_data=input_data,
            parameters=parameters,
            cancel_event=cancel_ev,
            _manager=self,
            resources=self.resources,
        )
        try:
            if cancel_ev.is_set():
                self.transition(job_id, "CANCELLED", stage="cancelled", message="Cancelled before execution")
                return
            out = handler(ctx)
            if cancel_ev.is_set():
                self.transition(job_id, "CANCELLED", stage="cancelled", message="Cancelled before completion")
                return
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.transition(
                job_id,
                "COMPLETED",
                stage="completed",
                progress=1.0,
                message="Completed",
                selected_model=str(out.get("selected_model") or ""),
                artifact_uris=list(out.get("artifact_uris") or []),
                result=out,
                timings={"total_ms": total_ms},
            )
        except StudioError as exc:
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cur = self.get_job(job_id)
            if cur and cur["status"] not in TERMINAL_STATES:
                target = "CANCELLED" if exc.error_code == "cancelled" else (
                    "RESOURCE_DENIED" if exc.error_code == "resource_denied" else (
                        "TIMED_OUT" if exc.error_code == "timed_out" else "FAILED"
                    )
                )
                self.transition(
                    job_id,
                    target,
                    stage=exc.stage,
                    message=exc.message,
                    error_code=exc.error_code,
                    error_message=exc.message,
                    error_stage=exc.stage,
                    retryable=exc.retryable,
                    timings={"total_ms": total_ms},
                )
        except Exception as exc:
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cur = self.get_job(job_id)
            if cur and cur["status"] not in TERMINAL_STATES:
                target = "CANCELLED" if cancel_ev.is_set() else "FAILED"
                self.transition(
                    job_id,
                    target,
                    stage="execution",
                    message=str(exc),
                    error_code="cancelled" if target == "CANCELLED" else "internal_worker_error",
                    error_message=str(exc),
                    error_stage="execution",
                    retryable=(target == "FAILED"),
                    timings={"total_ms": total_ms},
                )
        finally:
            with self._lock:
                self._cancel_flags.pop(job_id, None)
                self._futures.pop(job_id, None)

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Request immediate cancellation of a job (idempotent on terminal jobs)."""
        job = self.get_job(job_id)
        if not job:
            raise StudioError(
                f"Job not found: {job_id}",
                error_code="job_not_found",
                stage="jobs",
                retryable=False,
                status_code=404,
            )
        if job["status"] in TERMINAL_STATES:
            return job
        with self._lock:
            ev = self._cancel_flags.get(job_id)
            fut = self._futures.get(job_id)
        if ev:
            ev.set()
        if fut and fut.cancel():
            return self.transition(
                job_id,
                "CANCELLED",
                stage="cancelled",
                message="Cancelled while queued",
                error_code="cancelled",
                error_message="Job cancelled before starting",
                error_stage="queued",
                retryable=False,
            )
        if fut is None:
            return self.transition(
                job_id,
                "CANCELLED",
                stage="cancelled",
                message="Cancelled",
                error_code="cancelled",
                error_message="Job cancelled",
                error_stage=job["stage"],
                retryable=False,
            )
        return self.get_job(job_id) or job

    def shutdown_pool(self, *, wait: bool = True) -> None:
        """Signal active jobs to cancel on clean shutdown and stop worker pool."""
        with self._lock:
            for ev in self._cancel_flags.values():
                ev.set()
        self._executor.shutdown(wait=wait)
