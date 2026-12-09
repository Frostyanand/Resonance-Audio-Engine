"""Hardware discovery, live memory/disk telemetry, and T0-T4 tier classification."""

from __future__ import annotations

import ctypes
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from .paths import StudioPaths, get_core_url, resolve_studio_paths


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


@dataclass(frozen=True)
class HardwareSnapshot:
    """Measured runtime hardware state (never assumes all installed RAM is free)."""

    os: str
    arch: str
    cpu_count: int
    total_ram_mb: int
    free_ram_mb: int
    total_pagefile_mb: int
    free_pagefile_mb: int
    usable_ram_budget_mb: int
    disk_free_gb: float
    disk_total_gb: float
    nvidia_gpu_found: bool
    gpu_name: str
    driver_version: str
    total_vram_mb: int
    free_vram_mb: int
    compute_processes: list[dict[str, Any]]
    tier: str
    tier_policy: str
    core_broker_online: bool
    core_active_leases: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize hardware snapshot to JSON-friendly dictionary."""
        return asdict(self)


def classify_hardware_tier(
    *,
    total_ram_mb: int,
    total_vram_mb: int,
    nvidia_gpu_found: bool,
) -> tuple[str, str]:
    """Classify host hardware into T0-T4 per Section 5 of the specification."""
    if not nvidia_gpu_found or total_vram_mb < 4000 or total_ram_mb <= 8192:
        return (
            "T0",
            "CPU-only or <=4 GB VRAM / <=8 GB RAM: tiny CPU models; no concurrent heavy inference.",
        )
    if total_vram_mb < 8000 or total_ram_mb < 24000:
        return (
            "T1",
            "4-6 GB VRAM / 16 GB RAM target laptop: quantized/offloaded models; one heavy GPU job at a time.",
        )
    if total_vram_mb < 16000 or total_ram_mb < 32000:
        return (
            "T2",
            "8-12 GB VRAM / 24-32 GB RAM: more resident speech models; limited concurrency.",
        )
    if total_vram_mb < 24000 or total_ram_mb < 60000:
        return (
            "T3",
            "16-24 GB VRAM / 32-64 GB RAM: larger speech/music models.",
        )
    return (
        "T4",
        ">=24 GB VRAM / >=64 GB RAM: high-end TTS/music and concurrent workloads.",
    )


def _read_windows_memory() -> tuple[int, int, int, int]:
    if platform.system() != "Windows":
        import psutil

        vm = psutil.virtual_memory()
        sm = psutil.swap_memory()
        return (
            int(vm.total // (1024 * 1024)),
            int(vm.available // (1024 * 1024)),
            int(sm.total // (1024 * 1024)),
            int(sm.free // (1024 * 1024)),
        )
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return 0, 0, 0, 0
    ok = windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    if not ok:
        return 0, 0, 0, 0
    mb = 1024 * 1024
    return (
        int(status.ullTotalPhys // mb),
        int(status.ullAvailPhys // mb),
        int(status.ullTotalPageFile // mb),
        int(status.ullAvailPageFile // mb),
    )


def _find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    for candidate in (
        r"C:\Windows\System32\nvidia-smi.exe",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
    ):
        if Path(candidate).is_file():
            return candidate
    return None


def _probe_nvidia_gpu() -> tuple[bool, str, str, int, int, list[dict[str, Any]]]:
    smi = _find_nvidia_smi()
    if not smi:
        return False, "None", "N/A", 0, 0, []
    try:
        out = subprocess.check_output(
            [
                smi,
                "--query-gpu=name,driver_version,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
            stderr=subprocess.DEVNULL,
        )
        first = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
        parts = [p.strip() for p in first.split(",")]
        if len(parts) < 4:
            return False, "None", "N/A", 0, 0, []
        gpu_name = parts[0]
        driver = parts[1]
        total_vram = int(float(parts[2]))
        free_vram = int(float(parts[3]))
    except Exception:
        return False, "None", "N/A", 0, 0, []

    procs: list[dict[str, Any]] = []
    try:
        proc_out = subprocess.check_output(
            [
                smi,
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
            stderr=subprocess.DEVNULL,
        )
        for line in proc_out.splitlines():
            line = line.strip()
            if not line or "No running processes" in line:
                continue
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 3:
                try:
                    procs.append(
                        {
                            "pid": int(p[0]),
                            "process_name": p[1],
                            "used_vram_mb": int(float(p[2])),
                        }
                    )
                except ValueError:
                    continue
    except Exception:
        pass
    return True, gpu_name, driver, total_vram, free_vram, procs


def _probe_core_broker(core_url: str) -> tuple[bool, int]:
    try:
        with httpx.Client(trust_env=False, timeout=1.5) as client:
            resp = client.get(f"{core_url}/v1/leases")
            if resp.status_code == 200:
                leases = resp.json().get("leases") or []
                return True, len(leases)
    except Exception:
        pass
    return False, 0


def probe_hardware(paths: StudioPaths | None = None) -> HardwareSnapshot:
    """Collect a fresh hardware, disk, pagefile, GPU, and Core-broker snapshot."""
    sp = paths or resolve_studio_paths(ensure_dirs=False)
    total_ram_mb, free_ram_mb, total_pf_mb, free_pf_mb = _read_windows_memory()
    gpu_found, gpu_name, driver, total_vram_mb, free_vram_mb, procs = _probe_nvidia_gpu()

    target_drive = sp.data_dir if sp.data_dir.exists() else sp.module_root
    usage = shutil.disk_usage(str(target_drive))
    disk_free_gb = round(usage.free / (1024**3), 2)
    disk_total_gb = round(usage.total / (1024**3), 2)

    tier, policy = classify_hardware_tier(
        total_ram_mb=total_ram_mb,
        total_vram_mb=total_vram_mb,
        nvidia_gpu_found=gpu_found,
    )

    # Conservative RAM budget: on 16 GB Windows systems, assume 6-7 GB usable max
    if total_ram_mb <= 18000:
        usable_ram_budget_mb = max(0, min(free_ram_mb, 6656))
    else:
        usable_ram_budget_mb = max(0, free_ram_mb - 2048)

    core_online, lease_count = _probe_core_broker(get_core_url())

    return HardwareSnapshot(
        os=f"{platform.system()} {platform.release()}",
        arch=platform.machine(),
        cpu_count=int(os_cpu_count()),
        total_ram_mb=total_ram_mb,
        free_ram_mb=free_ram_mb,
        total_pagefile_mb=total_pf_mb,
        free_pagefile_mb=free_pf_mb,
        usable_ram_budget_mb=usable_ram_budget_mb,
        disk_free_gb=disk_free_gb,
        disk_total_gb=disk_total_gb,
        nvidia_gpu_found=gpu_found,
        gpu_name=gpu_name,
        driver_version=driver,
        total_vram_mb=total_vram_mb,
        free_vram_mb=free_vram_mb,
        compute_processes=procs,
        tier=tier,
        tier_policy=policy,
        core_broker_online=core_online,
        core_active_leases=lease_count,
    )


def os_cpu_count() -> int:
    import os

    return os.cpu_count() or 1
