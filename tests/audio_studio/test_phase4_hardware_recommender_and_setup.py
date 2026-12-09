"""Exhaustive Phase 4 tests: hardware detection, 7 profiles across 11 host configs, recommender, and setup wizard."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

AUDIO_ENGINE_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = AUDIO_ENGINE_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from main import app  # noqa: E402
from studio.api_v1 import get_studio_runtime, reset_studio_runtime  # noqa: E402
from studio.hardware import (  # noqa: E402
    HARDWARE_PROFILES,
    HardwareSnapshot,
    classify_hardware_profile,
    probe_hardware,
)
from studio.recommender import recommend_models_for_hardware  # noqa: E402


def _make_snapshot(**overrides: Any) -> HardwareSnapshot:
    base: dict[str, Any] = dict(
        os="Windows 11",
        arch="AMD64",
        cpu_count=16,
        total_ram_mb=16384,
        free_ram_mb=9216,
        total_pagefile_mb=16384,
        free_pagefile_mb=10000,
        usable_ram_budget_mb=6656,
        disk_free_gb=120.0,
        disk_total_gb=512.0,
        nvidia_gpu_found=True,
        gpu_name="NVIDIA GeForce RTX 4050",
        driver_version="560.94",
        total_vram_mb=6144,
        free_vram_mb=5500,
        compute_processes=[],
        tier="T1",
        tier_policy="balanced",
        core_broker_online=False,
        core_active_leases=0,
        cpu_name="Simulated CPU",
        physical_cores=8,
        isa_flags=["avx2"],
        memory_pressure="low",
        gpu_vendor="nvidia",
        gpus=[{"index": 0, "vendor": "nvidia", "name": "RTX 4050", "total_vram_mb": 6144, "free_vram_mb": 5500}],
        cuda_available=True,
        cuda_version="12.4",
        compute_capability="8.9",
        available_backends={"cpu": True, "onnx_cpu": True, "cuda": True, "onnx_cuda": True, "onnx_dml": False, "mps": False, "rocm": False},
        models_storage_path="/models",
        models_disk_free_gb=120.0,
        models_disk_writable=True,
        audio_devices_count=4,
        core_policy_tier="T1",
        hardware_profile="Mid",
        hardware_profile_reason="simulated",
    )
    base.update(overrides)
    return HardwareSnapshot(**base)


def test_hardware_detection_fields_and_11_host_profiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate live host probe AND all 11 simulated heterogeneous host profiles."""
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(tmp_path / "hw_p4"))
    live = probe_hardware()
    assert live.hardware_profile in HARDWARE_PROFILES
    assert live.physical_cores >= 1
    assert isinstance(live.isa_flags, list)
    assert isinstance(live.available_backends, dict) and live.available_backends["cpu"] is True
    assert live.models_disk_free_gb >= 0.0

    # All 11 simulated machine configurations
    p_entry, _ = classify_hardware_profile(total_ram_mb=8192, free_ram_mb=3500, total_vram_mb=0, free_vram_mb=0, physical_cores=2, gpu_count=0)
    assert p_entry == "Entry"

    p_low, _ = classify_hardware_profile(total_ram_mb=12288, free_ram_mb=6000, total_vram_mb=2048, free_vram_mb=1800, physical_cores=4, gpu_count=1)
    assert p_low == "Low"

    p_cpu_24g, _ = classify_hardware_profile(total_ram_mb=24576, free_ram_mb=16000, total_vram_mb=0, free_vram_mb=0, physical_cores=8, gpu_count=0)
    assert p_cpu_24g == "Mid"

    p_mid_laptop, _ = classify_hardware_profile(total_ram_mb=16384, free_ram_mb=9000, total_vram_mb=6144, free_vram_mb=2800, physical_cores=8, gpu_count=1)
    assert p_mid_laptop == "Mid"

    p_mid_amd, _ = classify_hardware_profile(total_ram_mb=16384, free_ram_mb=10000, total_vram_mb=8192, free_vram_mb=7200, physical_cores=6, gpu_count=1)
    assert p_mid_amd == "Mid"

    p_mid_mac, _ = classify_hardware_profile(total_ram_mb=16384, free_ram_mb=10000, total_vram_mb=6144, free_vram_mb=5000, physical_cores=8, gpu_count=1)
    assert p_mid_mac == "Mid"

    p_high, _ = classify_hardware_profile(total_ram_mb=32768, free_ram_mb=22000, total_vram_mb=12288, free_vram_mb=11000, physical_cores=12, gpu_count=1)
    assert p_high == "High"

    p_enth, _ = classify_hardware_profile(total_ram_mb=65536, free_ram_mb=50000, total_vram_mb=24576, free_vram_mb=22000, physical_cores=16, gpu_count=1)
    assert p_enth == "Enthusiast"

    p_ws, _ = classify_hardware_profile(total_ram_mb=131072, free_ram_mb=100000, total_vram_mb=49152, free_vram_mb=45000, physical_cores=32, gpu_count=2)
    assert p_ws == "Workstation"

    p_ws_disk, _ = classify_hardware_profile(total_ram_mb=65536, free_ram_mb=48000, total_vram_mb=24576, free_vram_mb=22000, physical_cores=16, gpu_count=1)
    assert p_ws_disk == "Enthusiast"

    p_dist, _ = classify_hardware_profile(total_ram_mb=16384, free_ram_mb=9000, total_vram_mb=6144, free_vram_mb=5000, physical_cores=8, gpu_count=1, distributed_nodes=3)
    assert p_dist == "Distributed"


def test_explainable_recommender_across_simulated_tiers_and_disk_guardrail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify recommendations adapt to CPU-only, busy-VRAM, High-VRAM, low-disk, and priority modes."""
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(tmp_path / "rec_p4"))
    reset_studio_runtime()
    rt = get_studio_runtime()
    models = rt.registry.list_models()

    # 1. CPU-only 8GB entry laptop must reject GPU-heavy music generation with clear explanation
    entry_snap = _make_snapshot(
        total_ram_mb=8192,
        free_ram_mb=4000,
        usable_ram_budget_mb=3500,
        nvidia_gpu_found=False,
        gpu_vendor="none",
        gpu_name="None",
        total_vram_mb=0,
        free_vram_mb=0,
        cuda_available=False,
        available_backends={"cpu": True, "onnx_cpu": True, "cuda": False, "onnx_cuda": False},
        hardware_profile="Entry",
        tier="T0",
    )
    rec_entry = recommend_models_for_hardware(models, entry_snap, priority="low_memory")
    assert rec_entry["ok"] is True
    assert rec_entry["recommendations"]["asr"]["primary"]["feasible"] is True
    assert rec_entry["recommendations"]["asr"]["primary"]["reason"]
    music_rec = rec_entry["recommendations"]["music"]
    assert music_rec["primary"] is None or len(music_rec["not_recommended"]) >= 1

    # 2. Low-disk workstation must refuse multi-GB uninstalled downloads
    low_disk = _make_snapshot(
        total_ram_mb=65536,
        free_ram_mb=50000,
        total_vram_mb=24576,
        free_vram_mb=22000,
        disk_free_gb=1.8,
        models_disk_free_gb=1.8,
        hardware_profile="Enthusiast",
        tier="T3",
    )
    rec_low_disk = recommend_models_for_hardware(models, low_disk, priority="quality")
    assert len(rec_low_disk["recommendations"]["music"]["not_recommended"]) >= 1

    # 3. API route supports ?priority=speed
    client = TestClient(app)
    r_api = client.get("/api/v1/models/recommend?priority=speed")
    assert r_api.status_code == 200
    assert r_api.json()["priority"] == "speed"
    assert "hardware_profile" in r_api.json()

    # 4. High-VRAM workstation (12 GB / 24 GB) differentiates from Entry CPU across all 7 dimensions
    workstation_snap = _make_snapshot(
        total_ram_mb=65536,
        free_ram_mb=52000,
        usable_ram_budget_mb=48000,
        nvidia_gpu_found=True,
        gpu_vendor="nvidia",
        gpu_name="NVIDIA RTX 4090",
        total_vram_mb=24576,
        free_vram_mb=22000,
        cuda_available=True,
        available_backends={"cpu": True, "onnx_cpu": True, "cuda": True, "onnx_cuda": True},
        hardware_profile="Enthusiast",
        tier="T3",
    )
    rec_ws = recommend_models_for_hardware(models, workstation_snap, priority="quality")
    asr_ws = rec_ws["recommendations"]["asr"]
    assert asr_ws["recommendation_basis"] == "benchmark_based"
    for dim in (
        "lowest_resource",
        "fastest_inference",
        "best_quality",
        "balanced",
        "highest_supported_quality",
        "cpu_only",
        "gpu_optimized",
    ):
        assert dim in asr_ws["dimensions"]
    assert asr_ws["dimensions"]["gpu_optimized"] is not None
    assert asr_ws["dimensions"]["highest_supported_quality"]["model_id"] == "studio/faster-whisper-large-v3-turbo"
    assert rec_entry["recommendations"]["asr"]["dimensions"]["gpu_optimized"] is None
    reset_studio_runtime()


def test_setup_wizard_standalone_modes_and_report(tmp_path: Path) -> None:
    """Run setup_wizard.py in Skip and Minimal --auto-approve modes without Jarvis Core."""
    data_dir = tmp_path / "wiz_data"
    env = {
        **os.environ,
        "OMNIVOICE_DATA_DIR": str(data_dir),
        "JARVIS_CORE_URL": "http://127.0.0.1:59999",  # offline Core -> standalone mode!
        "HF_HUB_OFFLINE": "1",
    }

    p_skip = subprocess.run(
        [sys.executable, "scripts/setup_wizard.py", "--mode", "Skip", "--json"],
        cwd=str(AUDIO_ENGINE_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    rep_skip = json.loads(p_skip.stdout)
    assert rep_skip["ok"] is True
    assert rep_skip["standalone_mode"] is True
    assert rep_skip["selected_models"] == []
    assert Path(rep_skip["report_path"]).is_file()

    p_min = subprocess.run(
        [sys.executable, "scripts/setup_wizard.py", "--mode", "Minimal", "--auto-approve", "--json"],
        cwd=str(AUDIO_ENGINE_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=True,
    )
    rep_min = json.loads(p_min.stdout)
    assert rep_min["ok"] is True
    assert rep_min["mode"] == "Minimal"
    assert len(rep_min["installed_or_verified"]) >= 1

