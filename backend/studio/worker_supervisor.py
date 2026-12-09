"""Warm isolated model worker supervisor coordinated with Jarvis Core and ModelRegistry."""

from __future__ import annotations

import gc
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .capabilities import probe_available_runtime_backends, select_execution_backend
from .errors import StudioError
from .hardware import probe_hardware
from .model_registry import ModelRegistry
from .paths import StudioPaths, resolve_studio_paths
from .resource_adapter import LeaseRequest, ResourceLease, ResourceManager


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class WorkerHandle:
    """Tracked live isolated worker subprocess."""

    worker_id: str
    model_id: str
    port: int
    url: str
    pid: int
    process: subprocess.Popen[str]
    lease_id: str
    device: str
    idle_ttl_sec: float
    last_used_monotonic: float
    unload_url: str


class WorkerSupervisor:
    """Spawns, monitors, evicts, and reaps isolated warm AI model worker processes."""

    def __init__(
        self,
        registry: ModelRegistry,
        resources: ResourceManager,
        paths: StudioPaths | None = None,
        *,
        default_idle_ttl_sec: float = 180.0,
        reap_interval_sec: float = 5.0,
        require_core: bool = True,
    ) -> None:
        self.registry = registry
        self.resources = resources
        self.paths = paths or resolve_studio_paths()
        self.default_idle_ttl_sec = float(default_idle_ttl_sec)
        self.reap_interval_sec = max(0.2, float(reap_interval_sec))
        self.require_core = require_core
        self._lock = threading.RLock()
        self._workers: dict[str, WorkerHandle] = {}
        self._stop_reaper = threading.Event()
        self._reaper_thread = threading.Thread(
            target=self._reaper_loop, name="studio-worker-reaper", daemon=True
        )
        self._reaper_thread.start()

    def _client(self, timeout: float = 15.0) -> httpx.Client:
        return httpx.Client(trust_env=False, timeout=timeout)

    def _kill_process(self, proc: subprocess.Popen[str]) -> None:
        if proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    check=False,
                    timeout=5.0,
                )
            else:
                proc.terminate()
            proc.wait(timeout=3.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=3.0)
            except Exception:
                pass

    def _cleanup_dead_locked(self, model_id: str, handle: WorkerHandle, *, crashed: bool) -> None:
        self._workers.pop(model_id, None)
        if handle.lease_id:
            try:
                self.resources.release_lease(handle.lease_id, unload=False)
            except Exception:
                self.resources.stop_heartbeat(handle.lease_id)
        try:
            info = self.registry.get_model(model_id)
            if info:
                target = "FAILED" if crashed else ("READY" if info.get("local_path") else "NOT_INSTALLED")
                self.registry.transition_state(
                    model_id,
                    target,
                    error_code="worker_crashed" if crashed else "",
                    error_message=f"Worker PID {handle.pid} exited unexpectedly" if crashed else "",
                )
        except Exception:
            pass

    def _probe_dead_workers_locked(self) -> None:
        for mid, h in list(self._workers.items()):
            rc = h.process.poll()
            if rc is not None:
                self._cleanup_dead_locked(mid, h, crashed=(rc != 0))

    def _reaper_loop(self) -> None:
        while not self._stop_reaper.wait(self.reap_interval_sec):
            try:
                self.reap_idle_workers()
            except Exception:
                continue

    def reap_idle_workers(self) -> list[str]:
        """Unload any idle warm workers past their idle TTL and release Core leases."""
        to_unload: list[str] = []
        now = time.monotonic()
        with self._lock:
            self._probe_dead_workers_locked()
            for mid, h in list(self._workers.items()):
                if h.idle_ttl_sec > 0 and (now - h.last_used_monotonic) >= h.idle_ttl_sec:
                    info = self.registry.get_model(mid)
                    if info and info["state"] == "BUSY":
                        continue
                    to_unload.append(mid)
        unloaded: list[str] = []
        for mid in to_unload:
            try:
                self.unload_model(mid)
                unloaded.append(mid)
            except Exception:
                continue
        return unloaded

    def _evict_oldest_idle_worker(self, exclude_model_id: str = "") -> str | None:
        """Unload the least-recently-used non-busy warm worker to reclaim Core RAM/VRAM."""
        cand: WorkerHandle | None = None
        with self._lock:
            self._probe_dead_workers_locked()
            for mid, h in self._workers.items():
                if mid == exclude_model_id:
                    continue
                info = self.registry.get_model(mid)
                if info and info["state"] == "BUSY":
                    continue
                if cand is None or h.last_used_monotonic < cand.last_used_monotonic:
                    cand = h
        if cand is None:
            return None
        try:
            self.unload_model(cand.model_id)
            return cand.model_id
        except Exception:
            return None

    def list_workers(self) -> list[dict[str, Any]]:
        """Return status + live metrics for active warm workers."""
        with self._lock:
            self._probe_dead_workers_locked()
            items = list(self._workers.values())

        out: list[dict[str, Any]] = []
        for h in items:
            metrics: dict[str, Any] = {}
            try:
                with self._client(timeout=2.0) as client:
                    r = client.get(f"{h.url}/metrics")
                    if r.status_code == 200:
                        metrics = r.json()
            except Exception:
                metrics = {"ok": False}
            out.append(
                {
                    "worker_id": h.worker_id,
                    "model_id": h.model_id,
                    "pid": h.pid,
                    "port": h.port,
                    "url": h.url,
                    "lease_id": h.lease_id,
                    "device": h.device,
                    "idle_ttl_sec": h.idle_ttl_sec,
                    "idle_for_s": round(max(0.0, time.monotonic() - h.last_used_monotonic), 2),
                    "metrics": metrics,
                }
            )
        return out

    def load_model(
        self,
        model_id: str,
        *,
        device: str = "auto",
        task_type: str = "foreground_job",
        idle_ttl_sec: float | None = None,
        load_params: dict[str, Any] | None = None,
        allow_uninstalled: bool = False,
        existing_lease_id: str = "",
    ) -> dict[str, Any]:
        """Ensure an isolated warm worker holds `model_id` loaded and leased from Core."""
        manifest = self.registry.get_manifest(model_id)
        info = self.registry.get_model(model_id)
        if manifest is None or info is None:
            raise StudioError(
                f"Unknown model_id '{model_id}'",
                error_code="model_not_found",
                stage="worker_load",
                retryable=False,
                status_code=404,
            )

        with self._lock:
            self._probe_dead_workers_locked()
            existing = self._workers.get(model_id)
            if existing is not None and existing.process.poll() is None:
                is_loaded = False
                try:
                    with self._client(timeout=1.5) as hc:
                        hr = hc.get(f"{existing.url}/health")
                        is_loaded = hr.status_code == 200 and bool(hr.json().get("loaded"))
                except Exception:
                    is_loaded = False
                if is_loaded:
                    existing.last_used_monotonic = time.monotonic()
                    return {
                        "ok": True,
                        "reused": True,
                        "worker_id": existing.worker_id,
                        "model_id": model_id,
                        "pid": existing.pid,
                        "port": existing.port,
                        "url": existing.url,
                        "lease_id": existing.lease_id,
                        "device": existing.device,
                    }
                self._cleanup_dead_locked(model_id, existing, crashed=False)

        if not allow_uninstalled and info["state"] not in {"READY", "UNLOADED", "LOADED", "FAILED"}:
            raise StudioError(
                f"Model '{model_id}' is not installed/ready (state={info['state']})",
                error_code="model_not_ready",
                stage="worker_load",
                retryable=False,
                status_code=409,
            )
        if not allow_uninstalled and not info.get("local_path"):
            raise StudioError(
                f"Model '{model_id}' has no local_path; install it first",
                error_code="model_not_installed",
                stage="worker_load",
                retryable=False,
                status_code=409,
            )

        target_device = device
        if target_device == "auto":
            try:
                hw = probe_hardware(self.paths)
                bsel = select_execution_backend(
                    manifest.to_contract().execution_combinations,
                    preferred_device="auto",
                    available_vram_mb=hw.free_vram_mb if hw.nvidia_gpu_found else 0,
                    min_vram_mb=manifest.vram_est_mb,
                    runtime_backends=probe_available_runtime_backends(),
                )
                target_device = (
                    bsel.selected_device
                    if bsel.selected_device not in {"none", ""}
                    else ("cuda" if manifest.vram_est_mb > 0 else "cpu")
                )
            except Exception:
                target_device = "cuda" if manifest.vram_est_mb > 0 else "cpu"

        worker_id = f"wrk_{uuid.uuid4().hex[:10]}"
        port = _free_loopback_port()
        url = f"http://127.0.0.1:{port}"
        adapter_spec = manifest.adapter_spec or "echo_smoke"
        py_exe = sys.executable
        if manifest.python_executable:
            cand_py = Path(manifest.python_executable)
            if not cand_py.is_absolute():
                cand_py = self.paths.module_root / cand_py
            if not cand_py.is_file():
                raise StudioError(
                    f"Configured worker python executable missing for '{model_id}': {cand_py}",
                    error_code="worker_python_missing",
                    stage="worker_load",
                    retryable=False,
                    status_code=500,
                )
            py_exe = str(cand_py)

        cmd = [
            py_exe,
            "-m",
            "backend.studio.worker_host",
            "--worker-id",
            worker_id,
            "--port",
            str(port),
            "--adapter-spec",
            adapter_spec,
        ]
        env = dict(os.environ)
        env.setdefault("NO_PROXY", "127.0.0.1,localhost")
        self.paths.logs_dir.mkdir(parents=True, exist_ok=True)
        worker_log_path = self.paths.logs_dir / f"worker_{worker_id}.log"
        log_fh = worker_log_path.open("w", encoding="utf-8", errors="replace")
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.paths.module_root),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=log_fh,
                text=True,
            )
        finally:
            log_fh.close()

        # Wait for worker HTTP server `/health`
        healthy = False
        worker_pid = proc.pid
        deadline = time.monotonic() + 45.0
        with self._client(timeout=2.0) as client:
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    try:
                        err_text = worker_log_path.read_text(encoding="utf-8", errors="replace")[-500:]
                    except Exception:
                        err_text = ""
                    raise StudioError(
                        f"Isolated worker exited during startup ({proc.returncode}): {err_text}",
                        error_code="worker_startup_failed",
                        stage="worker_load",
                        retryable=True,
                        status_code=500,
                    )
                try:
                    r = client.get(f"{url}/health")
                    if r.status_code == 200:
                        hdata = r.json()
                        if hdata.get("ok"):
                            worker_pid = int(hdata.get("pid") or proc.pid)
                            healthy = True
                            break
                except httpx.HTTPError:
                    pass
                time.sleep(0.1)

        if not healthy:
            self._kill_process(proc)
            raise StudioError(
                f"Timed out waiting for worker {worker_id} on {url}",
                error_code="worker_startup_timeout",
                stage="worker_load",
                retryable=True,
                status_code=504,
            )

        lease: ResourceLease | None = None
        lease_id = existing_lease_id.strip()
        owns_lease = False
        try:
            if self.require_core and not lease_id:
                owns_lease = True
                lease_req = LeaseRequest(
                    task_type=task_type,
                    engine="managed-worker",
                    model=model_id,
                    domain="audio-engine",
                    vram_est_mb=manifest.vram_est_mb if target_device.startswith("cuda") else 0,
                    ram_est_mb=manifest.ram_est_mb,
                    min_ram_mb=min(manifest.ram_est_mb, 1400) if target_device.startswith("cuda") and manifest.vram_est_mb > 0 else manifest.ram_est_mb,
                    worker_pid=worker_pid,
                    port=port,
                    endpoint_url=url,
                    unload_url=f"{url}/unload",
                    restorable=False,
                )
                for _attempt in range(4):
                    try:
                        lease = self.resources.acquire_lease(lease_req)
                        break
                    except StudioError as exc:
                        if exc.error_code != "resource_denied":
                            raise
                        if self._evict_oldest_idle_worker(exclude_model_id=model_id) is None:
                            raise
                if lease is None:
                    lease = self.resources.acquire_lease(lease_req)
                lease_id = lease.lease_id

            if info["state"] == "FAILED":
                self.registry.transition_state(model_id, "READY")
            elif info["state"] == "NOT_INSTALLED" and allow_uninstalled:
                self.registry.transition_state(model_id, "READY")

            self.registry.transition_state(model_id, "LOADING")
            with self._client(timeout=240.0) as client:
                r_load = client.post(
                    f"{url}/load",
                    json={
                        "model_id": model_id,
                        "local_path": info.get("local_path") or "",
                        "device": target_device,
                        "params": dict(load_params or {}),
                    },
                )
                if r_load.status_code != 200 or not r_load.json().get("ok"):
                    raise StudioError(
                        f"Worker /load failed for '{model_id}': {r_load.text}",
                        error_code="worker_load_failed",
                        stage="worker_load",
                        retryable=True,
                        status_code=500,
                    )
                load_data = r_load.json()

            self.registry.transition_state(model_id, "LOADED")

            if lease is not None and lease_id:
                self.resources.report_usage(
                    lease_id,
                    actual_vram_mb=int(load_data.get("actual_vram_mb", 0)),
                    actual_ram_mb=int(load_data.get("actual_ram_mb", 0)),
                    status="loaded",
                )

                def _worker_telemetry() -> dict[str, int]:
                    try:
                        with self._client(timeout=1.5) as hc:
                            mr = hc.get(f"{url}/metrics")
                            if mr.status_code == 200:
                                mj = mr.json()
                                return {
                                    "actual_vram_mb": int(mj.get("actual_vram_mb", 0)),
                                    "actual_ram_mb": int(mj.get("actual_ram_mb", 0)),
                                }
                    except Exception:
                        pass
                    return {}

                self.resources.start_heartbeat(lease, interval_sec=10.0, telemetry_fn=_worker_telemetry)

            ttl = self.default_idle_ttl_sec if idle_ttl_sec is None else float(idle_ttl_sec)
            handle = WorkerHandle(
                worker_id=worker_id,
                model_id=model_id,
                port=port,
                url=url,
                pid=worker_pid,
                process=proc,
                lease_id=lease_id,
                device=target_device,
                idle_ttl_sec=ttl,
                last_used_monotonic=time.monotonic(),
                unload_url=f"{url}/unload",
            )
            with self._lock:
                self._workers[model_id] = handle

            return {
                "ok": True,
                "reused": False,
                "worker_id": worker_id,
                "model_id": model_id,
                "pid": worker_pid,
                "port": port,
                "url": url,
                "lease_id": lease_id,
                "device": target_device,
                "actual_ram_mb": load_data.get("actual_ram_mb", 0),
                "actual_vram_mb": load_data.get("actual_vram_mb", 0),
            }
        except Exception:
            if lease_id and owns_lease:
                try:
                    self.resources.release_lease(lease_id, unload=False)
                except Exception:
                    self.resources.stop_heartbeat(lease_id)
            self._kill_process(proc)
            try:
                cur = self.registry.get_model(model_id)
                if cur and cur["state"] == "LOADING":
                    self.registry.transition_state(model_id, "FAILED", error_code="worker_load_failed")
            except Exception:
                pass
            raise

    def infer(
        self,
        model_id: str,
        payload: dict[str, Any],
        *,
        timeout_sec: float = 120.0,
        auto_load: bool = True,
    ) -> dict[str, Any]:
        """Run inference against an isolated warm worker (auto-loading or restarting if dead)."""
        with self._lock:
            self._probe_dead_workers_locked()
            handle = self._workers.get(model_id)

        if handle is None:
            if not auto_load:
                raise StudioError(
                    f"No warm worker running for '{model_id}'",
                    error_code="worker_not_running",
                    stage="worker_infer",
                    retryable=True,
                    status_code=409,
                )
            self.load_model(model_id)
            with self._lock:
                handle = self._workers.get(model_id)

        assert handle is not None
        self.registry.transition_state(model_id, "BUSY")
        try:
            with self._client(timeout=timeout_sec) as client:
                resp = client.post(f"{handle.url}/infer", json=payload)
            if resp.status_code == 499:
                raise StudioError(
                    "Worker inference cancelled",
                    error_code="cancelled",
                    stage="worker_infer",
                    retryable=False,
                    status_code=499,
                )
            if resp.status_code != 200:
                raise StudioError(
                    f"Worker inference failed with HTTP {resp.status_code}: {resp.text}",
                    error_code="worker_infer_error",
                    stage="worker_infer",
                    retryable=True,
                    status_code=500,
                )
            data = resp.json()
            handle.last_used_monotonic = time.monotonic()
            self.registry.transition_state(model_id, "LOADED")
            metrics = data.get("metrics") or {}
            if handle.lease_id:
                try:
                    self.resources.report_usage(
                        handle.lease_id,
                        actual_vram_mb=int(metrics.get("actual_vram_mb", 0)),
                        actual_ram_mb=int(metrics.get("actual_ram_mb", 0)),
                        status="loaded",
                    )
                except Exception:
                    pass
            return data
        except httpx.HTTPError as exc:
            # Allow brief grace window for Windows uv trampoline to propagate child exit after socket reset
            if handle.process.poll() is None:
                try:
                    handle.process.wait(timeout=0.6)
                except subprocess.TimeoutExpired:
                    pass
            with self._lock:
                crashed = handle.process.poll() is not None
                if crashed:
                    self._cleanup_dead_locked(model_id, handle, crashed=True)
                else:
                    cur = self.registry.get_model(model_id)
                    if cur and cur["state"] == "BUSY":
                        self.registry.transition_state(model_id, "LOADED")
            raise StudioError(
                f"Worker process failure during inference on '{model_id}': {exc}",
                error_code="worker_crashed" if crashed else "worker_comm_error",
                stage="worker_infer",
                retryable=True,
                status_code=502,
            ) from exc
        except StudioError:
            cur = self.registry.get_model(model_id)
            if cur and cur["state"] == "BUSY":
                self.registry.transition_state(model_id, "LOADED")
            raise

    def cancel_worker(self, model_id: str) -> dict[str, Any]:
        """Request immediate cooperative cancellation of in-flight work on `model_id`."""
        with self._lock:
            handle = self._workers.get(model_id)
        if not handle or handle.process.poll() is not None:
            return {"ok": True, "cancelled": False, "reason": "worker_not_running"}
        with self._client(timeout=3.0) as client:
            r = client.post(f"{handle.url}/cancel", json={})
            return r.json() if r.status_code == 200 else {"ok": False, "status_code": r.status_code}

    def unload_model(self, model_id: str, *, release_lease: bool = True) -> dict[str, Any]:
        """Cooperatively unload model, free GPU VRAM, terminate worker, and release Core lease."""
        with self._lock:
            self._probe_dead_workers_locked()
            handle = self._workers.pop(model_id, None)

        if handle is None:
            info = self.registry.get_model(model_id)
            return {
                "ok": True,
                "unloaded": False,
                "model_id": model_id,
                "state": info["state"] if info else "NOT_INSTALLED",
            }

        cur = self.registry.get_model(model_id)
        if cur and cur["state"] in {"LOADING", "LOADED", "BUSY"}:
            self.registry.transition_state(model_id, "EVICTING")

        try:
            with self._client(timeout=5.0) as client:
                client.post(f"{handle.url}/shutdown", json={})
                handle.process.wait(timeout=3.0)
        except Exception:
            self._kill_process(handle.process)

        if handle.lease_id and release_lease:
            try:
                self.resources.release_lease(handle.lease_id, unload=False)
            except Exception:
                self.resources.stop_heartbeat(handle.lease_id)

        cur_after = self.registry.get_model(model_id)
        if cur_after and cur_after["state"] == "EVICTING":
            self.registry.transition_state(model_id, "UNLOADED")
            self.registry.transition_state(model_id, "READY")

        return {
            "ok": True,
            "unloaded": True,
            "model_id": model_id,
            "released_lease_id": handle.lease_id,
            "pid": handle.pid,
        }

    def shutdown_all(self, *, stop_reaper: bool = True) -> None:
        """Stop reaper thread (optional) and cleanly shut down all active workers + Core leases."""
        if stop_reaper:
            self._stop_reaper.set()
            if self._reaper_thread.is_alive():
                self._reaper_thread.join(timeout=2.0)
        with self._lock:
            ids = list(self._workers.keys())
        for mid in ids:
            try:
                self.unload_model(mid)
            except Exception:
                continue
        gc.collect()
