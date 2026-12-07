from __future__ import annotations

import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

from .storage import AudioStorage


class JobStateError(RuntimeError):
    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status


class JobManager:
    """Persistent, cancellable asynchronous background job manager."""

    def __init__(self, storage: AudioStorage, max_workers: int = 2) -> None:
        self.storage = storage
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="audio-job")
        self._lock = threading.Lock()
        self._cancel_flags: dict[str, threading.Event] = {}
        self._futures: dict[str, Future[Any]] = {}

    def submit(
        self,
        *,
        task_type: str,
        resource_profile: str,
        input_data: dict[str, Any],
        fn: Callable[[str, threading.Event], dict[str, Any]],
    ) -> dict[str, Any]:
        job_id = f"audjob_{uuid.uuid4().hex[:12]}"
        job = self.storage.create_job(
            job_id=job_id,
            task_type=task_type,
            resource_profile=resource_profile,
            input_data=input_data,
        )
        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_flags[job_id] = cancel_ev

        def _runner() -> None:
            try:
                if cancel_ev.is_set():
                    self.storage.update_job(job_id, status="cancelled", progress=0.0)
                    return
                self.storage.update_job(job_id, status="running", progress=0.1)
                res = fn(job_id, cancel_ev)
                if cancel_ev.is_set():
                    self.storage.update_job(job_id, status="cancelled")
                    return
                self.storage.update_job(
                    job_id,
                    status="completed",
                    progress=1.0,
                    selected_model=res.get("model_id"),
                    artifact_uris=res.get("artifact_uris", []),
                    result=res,
                )
            except JobStateError as exc:
                self.storage.update_job(job_id, status=exc.status, error=str(exc))
            except Exception as exc:
                if cancel_ev.is_set():
                    self.storage.update_job(job_id, status="cancelled", error="cancelled")
                else:
                    self.storage.update_job(job_id, status="failed", error=str(exc))

        fut = self._executor.submit(_runner)
        with self._lock:
            self._futures[job_id] = fut
        return job

    def status(self, job_id: str) -> dict[str, Any] | None:
        return self.storage.get_job(job_id)

    def update_progress(
        self,
        job_id: str,
        *,
        status: str | None = None,
        progress: float | None = None,
        selected_model: str | None = None,
    ) -> dict[str, Any] | None:
        return self.storage.update_job(
            job_id, status=status, progress=progress, selected_model=selected_model
        )

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            ev = self._cancel_flags.get(job_id)
            fut = self._futures.get(job_id)
        if ev:
            ev.set()
        if fut and fut.cancel():
            self.storage.update_job(job_id, status="cancelled")
        else:
            job = self.storage.get_job(job_id)
            if job and job["status"] in ("queued", "running", "waiting_for_resources", "loading_model"):
                self.storage.update_job(job_id, status="cancel_requested")
        return self.storage.get_job(job_id) or {"job_id": job_id, "status": "not_found"}
