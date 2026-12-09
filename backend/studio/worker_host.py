"""Isolated HTTP model worker host process (`GET /health`, `/metrics`, `POST /load`, `/unload`, `/infer`, `/cancel`).

Runs each heavy or stateful AI model in its own OS subprocess so crashes or C++/CUDA
faults stay isolated from the main Studio control plane and Core can monitor/evict PIDs.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol


class WorkerAdapter(Protocol):
    """Contract implemented by model-family worker adapters."""

    def load(self, model_id: str, local_path: str, device: str, params: dict[str, Any]) -> dict[str, Any]: ...
    def unload(self) -> dict[str, Any]: ...
    def infer(self, payload: dict[str, Any], cancel_event: threading.Event) -> dict[str, Any]: ...
    def cancel(self) -> None: ...


class EchoSmokeWorkerAdapter:
    """Lightweight built-in adapter supporting disk verify, cancellation, and optional real CUDA allocation tests."""

    def __init__(self) -> None:
        self.model_id = ""
        self.local_path = ""
        self.device = "cpu"
        self.loaded = False
        self._cuda_tensor: Any = None

    def load(self, model_id: str, local_path: str, device: str, params: dict[str, Any]) -> dict[str, Any]:
        self.model_id = model_id
        self.local_path = local_path
        self.device = device
        alloc_mb = int(params.get("allocate_cuda_mb", 0))
        if alloc_mb > 0 and device.startswith("cuda"):
            import torch

            if torch.cuda.is_available():
                num_floats = (alloc_mb * 1024 * 1024) // 4
                self._cuda_tensor = torch.zeros(num_floats, dtype=torch.float32, device="cuda")
        self.loaded = True
        return {"loaded": True, "model_id": model_id, "device": self.device, "allocated_cuda_mb": alloc_mb}

    def unload(self) -> dict[str, Any]:
        self._cuda_tensor = None
        self.loaded = False
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception:
            pass
        return {"unloaded": True}

    def infer(self, payload: dict[str, Any], cancel_event: threading.Event) -> dict[str, Any]:
        if not self.loaded:
            raise RuntimeError("Worker model is not loaded")
        if payload.get("simulate_crash"):
            os._exit(99)
        sleep_s = float(payload.get("sleep_s", 0.0))
        if sleep_s > 0:
            deadline = time.monotonic() + min(30.0, sleep_s)
            while time.monotonic() < deadline:
                if cancel_event.is_set():
                    raise InterruptedError("Worker inference cancelled")
                time.sleep(0.02)
        if cancel_event.is_set():
            raise InterruptedError("Worker inference cancelled")
        return {
            "model_id": self.model_id,
            "device": self.device,
            "echo": payload.get("input", payload),
            "pid": os.getpid(),
        }

    def cancel(self) -> None:
        return


def _resolve_adapter(spec: str) -> WorkerAdapter:
    clean = (spec or "").strip()
    if not clean or clean in {"echo_smoke", "studio.worker_host:EchoSmokeWorkerAdapter"}:
        return EchoSmokeWorkerAdapter()
    if ":" not in clean:
        raise ValueError(f"Invalid adapter spec '{clean}'; expected 'module:ClassName'")
    mod_name, cls_name = clean.split(":", 1)
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, cls_name)
    return cls()


def _measure_process_memory() -> dict[str, int]:
    rss_mb = 0
    vram_mb = 0
    pid = os.getpid()
    try:
        import psutil

        rss_mb = int(round(psutil.Process(pid).memory_info().rss / (1024 * 1024)))
    except Exception:
        pass
    try:
        import pynvml  # type: ignore[import-untyped]

        pynvml.nvmlInit()
        try:
            count = pynvml.nvmlDeviceGetCount()
            for idx in range(count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
                for fn_name in ("nvmlDeviceGetComputeRunningProcesses", "nvmlDeviceGetGraphicsRunningProcesses"):
                    fn = getattr(pynvml, fn_name, None)
                    if fn is None:
                        continue
                    try:
                        for pinfo in fn(handle):
                            if int(getattr(pinfo, "pid", -1)) == pid:
                                used_b = int(getattr(pinfo, "usedGpuMemory", 0) or 0)
                                vram_mb = max(vram_mb, int(round(used_b / (1024 * 1024))))
                    except Exception:
                        pass
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except Exception:
        pass
    if vram_mb == 0 and "torch" in sys.modules:
        try:
            torch = sys.modules["torch"]
            if torch.cuda.is_available():
                vram_mb = int(
                    round(
                        max(torch.cuda.memory_allocated(0), torch.cuda.memory_reserved(0), torch.cuda.max_memory_reserved(0))
                        / (1024 * 1024)
                    )
                )
        except Exception:
            pass
    return {"actual_ram_mb": rss_mb, "actual_vram_mb": vram_mb}


def _gpu_device_used_mb() -> int:
    """Query total GPU VRAM currently used via NVML without initializing a CUDA runtime context."""
    try:
        import pynvml  # type: ignore[import-untyped]

        pynvml.nvmlInit()
        try:
            if pynvml.nvmlDeviceGetCount() <= 0:
                return 0
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return int(round(int(mem_info.used) / (1024 * 1024)))
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except Exception:
        return 0


class WorkerRuntimeState:
    """Thread-safe container backing HTTP worker endpoints."""

    def __init__(self, worker_id: str, adapter: WorkerAdapter) -> None:
        self.worker_id = worker_id
        self.adapter = adapter
        self.model_id = ""
        self.device = "cpu"
        self.loaded = False
        self.busy = False
        self.started_monotonic = time.monotonic()
        self.requests_served = 0
        self.peak_ram_mb = 0
        self.peak_vram_mb = 0
        self._load_vram_delta_mb = 0
        self._op_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self.server: ThreadingHTTPServer | None = None

    def metrics(self) -> dict[str, Any]:
        mem = _measure_process_memory()
        eff_vram = mem["actual_vram_mb"]
        if eff_vram == 0 and self.loaded and str(self.device).startswith("cuda"):
            eff_vram = self._load_vram_delta_mb
        self.peak_ram_mb = max(self.peak_ram_mb, mem["actual_ram_mb"])
        self.peak_vram_mb = max(self.peak_vram_mb, eff_vram)
        return {
            "ok": True,
            "worker_id": self.worker_id,
            "pid": os.getpid(),
            "model_id": self.model_id,
            "loaded": self.loaded,
            "busy": self.busy,
            "actual_ram_mb": mem["actual_ram_mb"],
            "actual_vram_mb": eff_vram,
            "peak_ram_mb": self.peak_ram_mb,
            "peak_vram_mb": self.peak_vram_mb,
            "requests_served": self.requests_served,
            "uptime_s": round(time.monotonic() - self.started_monotonic, 2),
        }


def _make_handler(state: WorkerRuntimeState) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            body = self.rfile.read(length).decode("utf-8")
            if not body.strip():
                return {}
            parsed = json.loads(body)
            return parsed if isinstance(parsed, dict) else {}

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "worker_id": state.worker_id,
                        "pid": os.getpid(),
                        "model_id": state.model_id,
                        "loaded": state.loaded,
                        "busy": state.busy,
                    },
                )
                return
            if path == "/metrics":
                self._send_json(200, state.metrics())
                return
            self._send_json(404, {"ok": False, "error": f"Unknown GET route: {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": f"Invalid JSON body: {exc}"})
                return

            if path == "/load":
                with state._op_lock:
                    model_id = str(body.get("model_id") or "")
                    local_path = str(body.get("local_path") or "")
                    device = str(body.get("device") or "cpu")
                    params = dict(body.get("params") or {})
                    vram_before = _gpu_device_used_mb() if device.startswith("cuda") else 0
                    res = state.adapter.load(model_id, local_path, device, params)
                    eff_dev = str(res.get("device") or device)
                    vram_after = _gpu_device_used_mb() if eff_dev.startswith("cuda") else vram_before
                    state.model_id = model_id
                    state.device = eff_dev
                    state.loaded = True
                    state._load_vram_delta_mb = max(0, vram_after - vram_before)
                    m = state.metrics()
                    self._send_json(200, {"ok": True, **res, **m})
                return

            if path == "/unload":
                state._cancel_event.set()
                state.adapter.cancel()
                with state._op_lock:
                    res = state.adapter.unload()
                    state.loaded = False
                    state._load_vram_delta_mb = 0
                    m = state.metrics()
                    self._send_json(200, {"ok": True, **res, **m})
                return

            if path == "/cancel":
                state._cancel_event.set()
                state.adapter.cancel()
                self._send_json(200, {"ok": True, "cancelled": True})
                return

            if path == "/infer":
                if not state.loaded:
                    self._send_json(409, {"ok": False, "error_code": "model_not_loaded", "error": "Model not loaded"})
                    return
                with state._op_lock:
                    state._cancel_event.clear()
                    state.busy = True
                    try:
                        out = state.adapter.infer(body, state._cancel_event)
                        state.requests_served += 1
                        self._send_json(200, {"ok": True, "result": out, "metrics": state.metrics()})
                    except InterruptedError as exc:
                        self._send_json(499, {"ok": False, "error_code": "cancelled", "error": str(exc)})
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error_code": "worker_infer_error", "error": str(exc)})
                    finally:
                        state.busy = False
                return

            if path == "/shutdown":
                state._cancel_event.set()
                with state._op_lock:
                    try:
                        if state.loaded:
                            state.adapter.unload()
                    except Exception:
                        pass
                    state.loaded = False
                self._send_json(200, {"ok": True, "shutting_down": True})
                if state.server is not None:
                    threading.Thread(target=state.server.shutdown, daemon=True).start()
                return

            self._send_json(404, {"ok": False, "error": f"Unknown POST route: {path}"})

    return _Handler


def main(argv: list[str] | None = None) -> int:
    _backend_dir = str(Path(__file__).resolve().parents[1])
    if _backend_dir not in sys.path:
        sys.path.insert(0, _backend_dir)

    parser = argparse.ArgumentParser(description="Audio Studio isolated model worker host")
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--adapter-spec", default="echo_smoke")
    args = parser.parse_args(argv)

    adapter = _resolve_adapter(args.adapter_spec)
    state = WorkerRuntimeState(args.worker_id, adapter)
    srv = ThreadingHTTPServer((args.host, int(args.port)), _make_handler(state))
    state.server = srv
    try:
        srv.serve_forever(poll_interval=0.2)
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
