"""Path resolution for standalone vs Jarvis-Automation orchestrator layouts."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StudioPaths:
    """Resolved filesystem locations for the Audio Studio module and host workspace."""

    module_root: Path
    jarvis_root: Path
    orchestrated: bool
    core_exe: Path
    toolchain_dir: Path
    data_dir: Path
    db_path: Path
    artifacts_dir: Path
    jobs_dir: Path
    cache_dir: Path
    logs_dir: Path
    models_dir: Path


def detect_module_root() -> Path:
    """Return the `modules/audio-engine` (or standalone VoiceStudio) root."""
    return Path(__file__).resolve().parent.parent.parent


def resolve_studio_paths(*, ensure_dirs: bool = True) -> StudioPaths:
    """Resolve studio paths honoring `OMNIVOICE_DATA_DIR` and orchestrator layout."""
    module_root = detect_module_root()
    outer_root = module_root.parent.parent
    orchestrated = (
        (outer_root / "modules").is_dir()
        or (outer_root / "core" / "bin" / "jarvis-core.exe").is_file()
        or (outer_root / "core" / "scripts" / "src" / "JarvisCore.cs").is_file()
    )
    jarvis_root = outer_root if orchestrated else module_root

    env_data = (os.environ.get("OMNIVOICE_DATA_DIR") or "").strip()
    if env_data:
        data_dir = Path(env_data).expanduser().resolve()
    elif orchestrated:
        data_dir = (outer_root / "workspaces" / "audio-engine").resolve()
    else:
        data_dir = (module_root / "workspace").resolve()

    core_exe = jarvis_root / "core" / "bin" / "jarvis-core.exe"
    toolchain_dir = jarvis_root / "core" / "toolchain"

    paths = StudioPaths(
        module_root=module_root,
        jarvis_root=jarvis_root,
        orchestrated=orchestrated,
        core_exe=core_exe,
        toolchain_dir=toolchain_dir,
        data_dir=data_dir,
        db_path=data_dir / "studio.db",
        artifacts_dir=data_dir / "studio_artifacts",
        jobs_dir=data_dir / "studio_jobs",
        cache_dir=data_dir / "studio_cache",
        logs_dir=data_dir / "studio_logs",
        models_dir=module_root / "models",
    )
    if ensure_dirs:
        for directory in (
            paths.data_dir,
            paths.artifacts_dir,
            paths.jobs_dir,
            paths.cache_dir,
            paths.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
    return paths


def get_core_url() -> str:
    """Return the Jarvis Core broker base URL."""
    return os.environ.get("JARVIS_CORE_URL", "http://127.0.0.1:11440").rstrip("/")


def get_studio_port() -> int:
    """Return the configured Audio Studio HTTP/WebSocket port."""
    raw = os.environ.get("OMNIVOICE_PORT") or os.environ.get("JARVIS_AUDIO_PORT") or "11460"
    return int(raw)


def get_studio_host() -> str:
    """Return the bind host (loopback by default)."""
    return (os.environ.get("OMNIVOICE_BIND_HOST") or "127.0.0.1").strip() or "127.0.0.1"
