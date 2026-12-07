from __future__ import annotations

import subprocess
from typing import Any

import httpx

from .config import EnginePaths, get_core_url


class CoreClientError(RuntimeError):
    def __init__(self, message: str, status_code: int = 500, code: str = "core_error") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class JarvisCoreClient:
    """Client for Jarvis Core hardware discovery and VRAM/RAM lease orchestration."""

    def __init__(self, paths: EnginePaths, base_url: str | None = None) -> None:
        self.paths = paths
        self.base_url = (base_url or get_core_url()).rstrip("/")

    def _client(self, timeout: float = 30.0) -> httpx.Client:
        return httpx.Client(trust_env=False, timeout=timeout)

    def health(self) -> dict[str, Any] | None:
        try:
            with self._client(2.0) as c:
                r = c.get(f"{self.base_url}/health")
                if r.status_code == 200:
                    return r.json()
        except Exception:
            pass
        return None

    def leases(self) -> list[dict[str, Any]]:
        try:
            with self._client(5.0) as c:
                r = c.get(f"{self.base_url}/v1/leases")
                if r.status_code == 200:
                    return list(r.json().get("leases") or [])
        except Exception:
            pass
        return []

    def ensure_running(self) -> dict[str, Any]:
        h = self.health()
        if h and h.get("ok"):
            return h
        if not self.paths.core_exe.is_file():
            raise CoreClientError(f"jarvis-core.exe not found at {self.paths.core_exe}", 500, "core_missing")
        proc = subprocess.run(
            [str(self.paths.core_exe), "ensure", "--port", self.base_url.rsplit(":", 1)[-1]],
            capture_output=True,
            text=True,
            timeout=25,
        )
        if proc.returncode != 0:
            raise CoreClientError(f"Failed to start jarvis-core: {proc.stderr or proc.stdout}", 500, "core_boot_failed")
        h = self.health()
        if not h:
            raise CoreClientError("jarvis-core started but /health unreachable", 500, "core_unreachable")
        return h

    def hardware(self) -> dict[str, Any]:
        self.ensure_running()
        with self._client(5.0) as c:
            r = c.get(f"{self.base_url}/v1/system/hardware")
            r.raise_for_status()
            return r.json()

    def list_models(self) -> dict[str, Any]:
        self.ensure_running()
        with self._client(5.0) as c:
            r = c.get(f"{self.base_url}/v1/models")
            r.raise_for_status()
            return r.json()

    def acquire(
        self,
        *,
        module: str = "audio-engine",
        engine: str = "gpu-slot",
        model: str = "",
        domain: str = "audio",
        num_ctx: int = 0,
        vram_est_mb: int = 0,
        ram_est_mb: int = 0,
        min_ram_mb: int = 0,
        priority: int = 95,
        exclusive: bool = False,
        protected_p0: bool | None = None,
        ttl_sec: int = 600,
    ) -> dict[str, Any]:
        self.ensure_running()
        payload: dict[str, Any] = {
            "module": module,
            "engine": engine,
            "model": model,
            "domain": domain,
            "num_ctx": num_ctx,
            "vram_est_mb": vram_est_mb,
            "ram_est_mb": ram_est_mb,
            "min_ram_mb": min_ram_mb,
            "priority": priority,
            "exclusive": exclusive,
            "ttl_sec": ttl_sec,
        }
        if protected_p0 is not None:
            payload["protected_p0"] = protected_p0
        with self._client(75.0) as c:
            r = c.post(f"{self.base_url}/v1/runtime/acquire", json=payload)
            data = r.json()
            if r.status_code >= 400 or not data.get("ok"):
                raise CoreClientError(
                    data.get("error", f"HTTP {r.status_code}"),
                    status_code=r.status_code,
                    code=data.get("code", "acquire_failed"),
                )
            return data

    def heartbeat(self, lease_id: str) -> dict[str, Any]:
        with self._client(5.0) as c:
            r = c.post(f"{self.base_url}/v1/runtime/heartbeat", json={"lease_id": lease_id})
            return r.json()

    def release(self, lease_id: str = "", module: str = "", unload: bool = True) -> dict[str, Any]:
        try:
            with self._client(15.0) as c:
                r = c.post(
                    f"{self.base_url}/v1/runtime/release",
                    json={"lease_id": lease_id, "module": module, "unload": unload},
                )
                return r.json()
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
