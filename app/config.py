from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EnginePaths:
    module_root: Path
    jarvis_root: Path
    core_exe: Path
    models_audio_root: Path
    workspace_root: Path
    sessions_dir: Path
    artifacts_dir: Path
    jobs_dir: Path
    cache_dir: Path
    db_path: Path
    logs_dir: Path
    active_profile_path: Path
    catalog_path: Path
    profiles_path: Path


def get_paths() -> EnginePaths:
    module_root = Path(__file__).resolve().parent.parent
    outer_root = module_root.parent.parent
    use_outer = (
        (outer_root / "modules").is_dir()
        or (outer_root / "core" / "bin" / "jarvis-core.exe").is_file()
        or (outer_root / "core" / "scripts" / "src" / "JarvisCore.cs").is_file()
    )
    jarvis_root = outer_root if use_outer else module_root
    ws_root = (jarvis_root / "workspaces" / "audio-engine") if use_outer else (module_root / "workspace")
    core_exe = jarvis_root / "core" / "bin" / "jarvis-core.exe"
    paths = EnginePaths(
        module_root=module_root,
        jarvis_root=jarvis_root,
        core_exe=core_exe,
        models_audio_root=module_root / "models",
        workspace_root=ws_root,
        sessions_dir=ws_root / "sessions",
        artifacts_dir=ws_root / "artifacts",
        jobs_dir=ws_root / "jobs",
        cache_dir=ws_root / "cache",
        db_path=ws_root / "audio_engine.db",
        logs_dir=ws_root / "logs",
        active_profile_path=module_root / "config" / "active_profile.json",
        catalog_path=module_root / "config" / "models_catalog.json",
        profiles_path=module_root / "config" / "resource_profiles.json",
    )
    for d in (paths.workspace_root, paths.sessions_dir, paths.artifacts_dir, paths.jobs_dir, paths.cache_dir, paths.logs_dir):
        d.mkdir(parents=True, exist_ok=True)
    return paths


def get_core_url() -> str:
    return os.environ.get("JARVIS_CORE_URL", "http://127.0.0.1:11440").rstrip("/")


def get_audio_server_port() -> int:
    return int(os.environ.get("JARVIS_AUDIO_PORT", "11460"))


def load_active_profile(paths: EnginePaths | None = None) -> dict[str, Any]:
    p = paths or get_paths()
    if p.active_profile_path.is_file():
        return json.loads(p.active_profile_path.read_text(encoding="utf-8"))
    return {
        "selected_profile": "cpu_only",
        "live_voice": {
            "vad_model": "silero-vad-v5",
            "asr_model": "qwen3-asr-0.6b-int8",
            "asr_comparator": "faster-whisper-small",
            "asr_device": "cpu",
            "tts_model": "kokoro-int8-en",
            "tts_fallback": "indic-tiny-tts-english",
            "tts_device": "cpu",
            "concurrent_with_master": True,
            "core_lease_mode": "cpu-only",
            "priority": 95,
        },
        "models": {},
    }
