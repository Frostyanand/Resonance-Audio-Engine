"""Headless backend service host decoupled from Electron."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .paths import get_studio_host, get_studio_port, resolve_studio_paths


def configure_headless_env(*, host: str | None = None, port: int | None = None) -> tuple[str, int, Path]:
    """Ensure environment defaults align with Jarvis-Automation / standalone layout."""
    paths = resolve_studio_paths(ensure_dirs=True)
    os.environ.setdefault("OMNIVOICE_DATA_DIR", str(paths.data_dir))
    os.environ.setdefault("OMNIVOICE_EAGER_STARTUP", "1")
    bind_host = host or get_studio_host()
    bind_port = port if port is not None else get_studio_port()
    os.environ["OMNIVOICE_PORT"] = str(bind_port)
    os.environ["OMNIVOICE_BIND_HOST"] = bind_host

    backend_dir = str(paths.module_root / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    root_dir = str(paths.module_root)
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)
    return bind_host, bind_port, paths.data_dir / "studio_server.pid"


def serve_headless(*, host: str | None = None, port: int | None = None, log_level: str = "info") -> int:
    """Run the Audio Studio FastAPI backend in headless mode without Electron."""
    bind_host, bind_port, pid_file = configure_headless_env(host=host, port=port)
    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    try:
        import uvicorn

        uvicorn.run(
            "main:app",
            app_dir=str(resolve_studio_paths().module_root / "backend"),
            host=bind_host,
            port=bind_port,
            log_level=log_level,
        )
        return 0
    finally:
        try:
            pid_file.unlink(missing_ok=True)
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Adaptive Local AI Audio Studio headless backend")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)
    return serve_headless(host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    raise SystemExit(main())
