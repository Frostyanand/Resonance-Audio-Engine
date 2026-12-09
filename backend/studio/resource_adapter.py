"""Core runtime allocator adapter for Adaptive Local AI Audio Studio.

All GPU/RAM/worker leases, cooperative evictions, telemetry heartbeats, and
exclusive-mode checkpoint/restore operations flow through Jarvis Core
(`http://127.0.0.1:11440` by default) so Audio Studio coexists safely with
other Jarvis modules such as `Portable_Agentic-dev-kit`.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Generator

import httpx

from .errors import StudioError
from .paths import get_core_url


@dataclass(frozen=True)
class WorkloadPolicy:
    """Resolved scheduling priority and exclusivity policy for an audio task."""

    task_type: str
    priority: int
    protected_p0: bool
    exclusive: bool
    default_ttl_sec: int = 600


_POLICY_TABLE: dict[str, WorkloadPolicy] = {
    "telephony_call": WorkloadPolicy("telephony_call", priority=100, protected_p0=True, exclusive=False, default_ttl_sec=900),
    "call_agent": WorkloadPolicy("call_agent", priority=100, protected_p0=True, exclusive=False, default_ttl_sec=900),
    "live_conversation": WorkloadPolicy("live_conversation", priority=95, protected_p0=True, exclusive=False, default_ttl_sec=900),
    "conversation": WorkloadPolicy("conversation", priority=95, protected_p0=True, exclusive=False, default_ttl_sec=900),
    "interactive_speech": WorkloadPolicy("interactive_speech", priority=90, protected_p0=True, exclusive=False, default_ttl_sec=300),
    "tts": WorkloadPolicy("tts", priority=90, protected_p0=False, exclusive=False, default_ttl_sec=300),
    "asr": WorkloadPolicy("asr", priority=90, protected_p0=False, exclusive=False, default_ttl_sec=300),
    "foreground_job": WorkloadPolicy("foreground_job", priority=70, protected_p0=False, exclusive=False, default_ttl_sec=600),
    "dubbing": WorkloadPolicy("dubbing", priority=70, protected_p0=False, exclusive=False, default_ttl_sec=900),
    "audiobook": WorkloadPolicy("audiobook", priority=70, protected_p0=False, exclusive=False, default_ttl_sec=900),
    "meeting_transcription": WorkloadPolicy("meeting_transcription", priority=50, protected_p0=False, exclusive=False, default_ttl_sec=600),
    "diarization": WorkloadPolicy("diarization", priority=50, protected_p0=False, exclusive=False, default_ttl_sec=600),
    "enhancement": WorkloadPolicy("enhancement", priority=40, protected_p0=False, exclusive=False, default_ttl_sec=300),
    "dsp": WorkloadPolicy("dsp", priority=40, protected_p0=False, exclusive=False, default_ttl_sec=300),
    "stem_separation": WorkloadPolicy("stem_separation", priority=40, protected_p0=False, exclusive=False, default_ttl_sec=600),
    "music_generation": WorkloadPolicy("music_generation", priority=30, protected_p0=False, exclusive=False, default_ttl_sec=600),
}


def resolve_workload_policy(
    task_type: str,
    *,
    tier: str = "T1",
    exclusive_override: bool | None = None,
    protected_p0_override: bool | None = None,
    priority_override: int | None = None,
) -> WorkloadPolicy:
    """Resolve Core scheduling policy for a task on the current hardware tier.

    On constrained `T0`/`T1`/`T2` machines, `music_generation` defaults to
    `exclusive=True` with priority `85` unless overridden, so Core snapshots
    preempted workloads (such as Dev Kit Ollama) and restores them afterwards.
    """
    key = (task_type or "foreground_job").strip().lower()
    base = _POLICY_TABLE.get(key, WorkloadPolicy(key, priority=70, protected_p0=False, exclusive=False))

    priority = base.priority if priority_override is None else int(priority_override)
    exclusive = base.exclusive if exclusive_override is None else bool(exclusive_override)
    protected_p0 = base.protected_p0 if protected_p0_override is None else bool(protected_p0_override)

    if exclusive_override is None and key == "music_generation" and tier.upper() in {"T0", "T1", "T2"}:
        exclusive = True
        if priority_override is None:
            priority = 85

    return WorkloadPolicy(
        task_type=key,
        priority=max(1, min(100, priority)),
        protected_p0=protected_p0,
        exclusive=exclusive,
        default_ttl_sec=base.default_ttl_sec,
    )


@dataclass(frozen=True)
class LeaseRequest:
    """Structured lease acquisition request sent to Jarvis Core."""

    task_type: str
    engine: str = "gpu-slot"
    model: str = ""
    domain: str = "audio-engine"
    module: str = "audio-engine"
    vram_est_mb: int = 0
    ram_est_mb: int = 0
    min_ram_mb: int = 0
    worker_pid: int = 0
    port: int = 0
    endpoint_url: str = ""
    unload_url: str = ""
    restorable: bool = False
    ttl_sec: int | None = None
    priority: int | None = None
    exclusive: bool | None = None
    protected_p0: bool | None = None


@dataclass
class ResourceLease:
    """Active Core runtime lease handle owned by Audio Studio."""

    lease_id: str
    module: str
    task_type: str
    engine: str
    model: str
    priority: int
    exclusive: bool
    protected_p0: bool
    evicted_leases: list[str] = field(default_factory=list)
    snapshot_id: str = ""
    worker_pid: int = 0
    endpoint_url: str = ""
    port: int = 0
    env: dict[str, Any] = field(default_factory=dict)
    hardware: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


class CoreResourceAdapter:
    """Synchronous HTTP client & lifecycle manager for Jarvis Core allocator."""

    def __init__(self, core_url: str | None = None, *, timeout_sec: float = 10.0) -> None:
        self.core_url = (core_url or get_core_url()).rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self._lock = threading.Lock()
        self._active_leases: dict[str, ResourceLease] = {}
        self._hb_stops: dict[str, threading.Event] = {}

    def _client(self, *, timeout: float | None = None) -> httpx.Client:
        # Always bypass ambient Windows proxy env vars for loopback calls to Core.
        return httpx.Client(trust_env=False, timeout=timeout or self.timeout_sec)

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, dict[str, Any]]:
        url = f"{self.core_url}{path}"
        try:
            with self._client(timeout=timeout) as client:
                resp = client.request(method.upper(), url, json=payload)
        except httpx.HTTPError as exc:
            raise StudioError(
                f"Jarvis Core allocator is unreachable at {self.core_url}: {exc}",
                error_code="core_unavailable",
                stage="resource_allocation",
                retryable=True,
                status_code=503,
                details={"core_url": self.core_url, "path": path},
            ) from exc

        try:
            data = resp.json()
        except ValueError:
            data = {"ok": False, "error": resp.text}
        if not isinstance(data, dict):
            data = {"ok": False, "raw": data}
        return resp.status_code, data

    def is_core_online(self) -> bool:
        """Return True if Jarvis Core `/health` responds with `ok=true`."""
        try:
            status, data = self._request_json("GET", "/health", timeout=1.5)
            return status == 200 and bool(data.get("ok"))
        except StudioError:
            return False

    def get_hardware(self) -> dict[str, Any]:
        """Fetch live Core hardware & committed budget metrics."""
        status, data = self._request_json("GET", "/v1/system/hardware")
        if status != 200:
            raise StudioError(
                str(data.get("error") or "Failed to query Core hardware"),
                error_code="core_hardware_error",
                stage="resource_allocation",
                retryable=True,
                status_code=502,
                details=data,
            )
        return data

    def get_toolchain(self) -> dict[str, Any]:
        """Fetch Core shared toolchain paths (uv, bun, python cache, ffmpeg)."""
        status, data = self._request_json("GET", "/v1/toolchain")
        if status != 200:
            raise StudioError(
                str(data.get("error") or "Failed to query Core toolchain"),
                error_code="core_toolchain_error",
                stage="resource_allocation",
                retryable=True,
                status_code=502,
                details=data,
            )
        return data

    def list_leases(self) -> list[dict[str, Any]]:
        """List all currently active leases tracked by Core."""
        status, data = self._request_json("GET", "/v1/leases")
        if status != 200:
            raise StudioError(
                str(data.get("error") or "Failed to list Core leases"),
                error_code="core_leases_error",
                stage="resource_allocation",
                retryable=True,
                status_code=502,
                details=data,
            )
        leases = data.get("leases") or []
        return [item for item in leases if isinstance(item, dict)]

    def list_snapshots(self) -> list[dict[str, Any]]:
        """List saved/restored eviction snapshots recorded by Core."""
        status, data = self._request_json("GET", "/v1/runtime/snapshots")
        if status != 200:
            raise StudioError(
                str(data.get("error") or "Failed to list Core snapshots"),
                error_code="core_snapshots_error",
                stage="resource_allocation",
                retryable=True,
                status_code=502,
                details=data,
            )
        snaps = data.get("snapshots") or []
        return [item for item in snaps if isinstance(item, dict)]

    def acquire_lease(
        self,
        req: LeaseRequest,
        *,
        wait_timeout_sec: float = 0.0,
        poll_interval_sec: float = 0.5,
        on_waiting: Callable[[str, dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ResourceLease:
        """Acquire a runtime lease from Core, optionally waiting on transient contention."""
        hw = self.get_hardware()
        tier = str(hw.get("policy_tier") or "T1")
        policy = resolve_workload_policy(
            req.task_type,
            tier=tier,
            exclusive_override=req.exclusive,
            protected_p0_override=req.protected_p0,
            priority_override=req.priority,
        )

        payload: dict[str, Any] = {
            "module": req.module,
            "engine": req.engine,
            "model": req.model,
            "domain": req.domain,
            "vram_est_mb": int(max(0, req.vram_est_mb)),
            "ram_est_mb": int(max(0, req.ram_est_mb)),
            "min_ram_mb": int(max(0, req.min_ram_mb or req.ram_est_mb)),
            "worker_pid": int(max(0, req.worker_pid)),
            "port": int(max(0, req.port)),
            "endpoint_url": req.endpoint_url,
            "unload_url": req.unload_url,
            "restorable": bool(req.restorable),
            "priority": policy.priority,
            "exclusive": policy.exclusive,
            "protected_p0": policy.protected_p0,
            "ttl_sec": int(req.ttl_sec or policy.default_ttl_sec),
        }

        deadline = time.monotonic() + max(0.0, float(wait_timeout_sec))
        notified_wait = False

        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise StudioError(
                    "Cancelled while waiting for Jarvis Core runtime resources",
                    error_code="cancelled",
                    stage="resource_allocation",
                    retryable=False,
                    status_code=499,
                )

            status, data = self._request_json(
                "POST",
                "/v1/runtime/acquire",
                payload=payload,
                timeout=max(self.timeout_sec, 15.0),
            )
            if status == 200 and data.get("ok"):
                lease = ResourceLease(
                    lease_id=str(data.get("lease_id") or ""),
                    module=str(data.get("module") or req.module),
                    task_type=policy.task_type,
                    engine=str(data.get("engine") or req.engine),
                    model=str(data.get("model") or req.model),
                    priority=policy.priority,
                    exclusive=policy.exclusive,
                    protected_p0=policy.protected_p0,
                    evicted_leases=[str(x) for x in (data.get("evicted_leases") or [])],
                    snapshot_id=str(data.get("snapshot_id") or ""),
                    worker_pid=int(data.get("worker_pid") or payload["worker_pid"]),
                    endpoint_url=str(data.get("endpoint_url") or req.endpoint_url),
                    port=int(data.get("port") or req.port),
                    env=dict(data.get("env") or {}),
                    hardware=dict(data.get("hardware") or hw),
                    raw=data,
                )
                with self._lock:
                    self._active_leases[lease.lease_id] = lease
                return lease

            core_code = str(data.get("code") or f"core_http_{status}")
            core_msg = str(data.get("error") or f"Core denied lease with HTTP {status}")

            can_wait = status == 409 and core_code in {"busy_with_p0", "insufficient_vram", "insufficient_ram"}
            if can_wait and time.monotonic() < deadline:
                if not notified_wait and on_waiting is not None:
                    notified_wait = True
                    on_waiting(core_code, data)
                sleep_step = min(max(0.05, poll_interval_sec), max(0.05, deadline - time.monotonic()))
                if cancel_event is not None:
                    if cancel_event.wait(sleep_step):
                        raise StudioError(
                            "Cancelled while waiting for Jarvis Core runtime resources",
                            error_code="cancelled",
                            stage="resource_allocation",
                            retryable=False,
                            status_code=499,
                        )
                else:
                    time.sleep(sleep_step)
                continue

            raise StudioError(
                core_msg,
                error_code="resource_denied" if status == 409 else core_code,
                stage="resource_allocation",
                retryable=(status in {409, 503}),
                status_code=409 if status == 409 else 502,
                details={
                    "core_status": status,
                    "core_code": core_code,
                    "task_type": policy.task_type,
                    "priority": policy.priority,
                    "exclusive": policy.exclusive,
                },
            )

    def start_heartbeat(
        self,
        lease: ResourceLease,
        *,
        interval_sec: float = 15.0,
        telemetry_fn: Callable[[], dict[str, int]] | None = None,
    ) -> None:
        """Start periodic heartbeat + optional VRAM/RAM telemetry updates for a lease."""
        stop_ev = threading.Event()
        with self._lock:
            old = self._hb_stops.pop(lease.lease_id, None)
            if old is not None:
                old.set()
            self._hb_stops[lease.lease_id] = stop_ev

        step = max(0.2, float(interval_sec))

        def _loop() -> None:
            while not stop_ev.wait(step):
                body: dict[str, Any] = {"lease_id": lease.lease_id}
                if telemetry_fn is not None:
                    try:
                        body.update(telemetry_fn() or {})
                    except Exception:
                        pass
                try:
                    self._request_json("POST", "/v1/runtime/heartbeat", payload=body, timeout=3.0)
                except StudioError:
                    # Keep trying until stopped or released.
                    continue

        t = threading.Thread(target=_loop, name=f"core-hb-{lease.lease_id}", daemon=True)
        t.start()

    def stop_heartbeat(self, lease_id: str) -> None:
        """Stop background heartbeat thread for a lease if running."""
        with self._lock:
            ev = self._hb_stops.pop(lease_id, None)
        if ev is not None:
            ev.set()

    def report_usage(
        self,
        lease_id: str,
        *,
        actual_vram_mb: int | None = None,
        actual_ram_mb: int | None = None,
        peak_vram_mb: int | None = None,
        peak_ram_mb: int | None = None,
        vram_est_mb: int | None = None,
        ram_est_mb: int | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        """Report measured actual/peak VRAM & RAM back to Core."""
        body: dict[str, Any] = {"lease_id": lease_id}
        if actual_vram_mb is not None:
            body["actual_vram_mb"] = int(max(0, actual_vram_mb))
        if actual_ram_mb is not None:
            body["actual_ram_mb"] = int(max(0, actual_ram_mb))
        if peak_vram_mb is not None:
            body["peak_vram_mb"] = int(max(0, peak_vram_mb))
        if peak_ram_mb is not None:
            body["peak_ram_mb"] = int(max(0, peak_ram_mb))
        if vram_est_mb is not None:
            body["vram_est_mb"] = int(max(0, vram_est_mb))
        if ram_est_mb is not None:
            body["ram_est_mb"] = int(max(0, ram_est_mb))
        if status is not None:
            body["status"] = status

        code, data = self._request_json("POST", "/v1/runtime/report", payload=body)
        if code != 200 or not data.get("ok"):
            raise StudioError(
                str(data.get("error") or f"Failed to report telemetry for {lease_id}"),
                error_code="core_report_error",
                stage="resource_allocation",
                retryable=True,
                status_code=404 if "not found" in str(data.get("error", "")).lower() else 502,
                details=data,
            )
        return data

    def release_lease(
        self,
        lease_id: str,
        *,
        unload: bool = True,
        auto_restore: bool = False,
    ) -> dict[str, Any]:
        """Release a Core lease cleanly and optionally auto-restore evicted snapshots."""
        self.stop_heartbeat(lease_id)
        with self._lock:
            self._active_leases.pop(lease_id, None)

        status, data = self._request_json(
            "POST",
            "/v1/runtime/release",
            payload={
                "lease_id": lease_id,
                "unload": bool(unload),
                "auto_restore": bool(auto_restore),
            },
            timeout=max(self.timeout_sec, 15.0),
        )
        if status != 200 or not data.get("ok"):
            raise StudioError(
                str(data.get("error") or f"Failed to release lease {lease_id}"),
                error_code="core_release_error",
                stage="resource_allocation",
                retryable=True,
                status_code=502,
                details=data,
            )
        return data

    def restore_snapshot(self, *, snapshot_id: str = "", trigger_lease_id: str = "") -> dict[str, Any]:
        """Ask Core to restore previously evicted workloads from a saved snapshot."""
        status, data = self._request_json(
            "POST",
            "/v1/runtime/restore",
            payload={"snapshot_id": snapshot_id, "trigger_lease_id": trigger_lease_id},
            timeout=60.0,
        )
        if status != 200 or not data.get("ok"):
            raise StudioError(
                str(data.get("error") or "Failed to restore Core snapshot"),
                error_code="core_restore_error",
                stage="resource_allocation",
                retryable=True,
                status_code=404 if "no matching" in str(data.get("error", "")).lower() else 502,
                details=data,
            )
        return data

    def release_all_local(self, *, unload: bool = True) -> None:
        """Best-effort release of all leases tracked by this adapter instance."""
        with self._lock:
            ids = list(self._active_leases.keys())
        for lid in ids:
            try:
                self.release_lease(lid, unload=unload, auto_restore=False)
            except Exception:
                self.stop_heartbeat(lid)

    @contextmanager
    def acquire_context(
        self,
        req: LeaseRequest,
        *,
        wait_timeout_sec: float = 0.0,
        poll_interval_sec: float = 0.5,
        on_waiting: Callable[[str, dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
        heartbeat_sec: float = 0.0,
        auto_restore_on_release: bool = False,
        unload_on_release: bool = False,
    ) -> Generator[ResourceLease, None, None]:
        """Context manager acquiring a lease, running optional heartbeat, and releasing cleanly."""
        lease = self.acquire_lease(
            req,
            wait_timeout_sec=wait_timeout_sec,
            poll_interval_sec=poll_interval_sec,
            on_waiting=on_waiting,
            cancel_event=cancel_event,
        )
        if heartbeat_sec > 0:
            self.start_heartbeat(lease, interval_sec=heartbeat_sec)
        try:
            yield lease
        finally:
            try:
                self.release_lease(
                    lease.lease_id,
                    unload=unload_on_release,
                    auto_restore=auto_restore_on_release,
                )
            except Exception:
                self.stop_heartbeat(lease.lease_id)
