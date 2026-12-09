"""Hardware discovery, live memory/disk telemetry, and T0-T4 tier classification."""

from __future__ import annotations

import ctypes
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .capabilities import probe_available_runtime_backends
from .paths import StudioPaths, get_core_url, resolve_studio_paths

HARDWARE_PROFILES: tuple[str, ...] = (
    "Entry",
    "Low",
    "Mid",
    "High",
    "Enthusiast",
    "Workstation",
    "Distributed",
)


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
    cpu_name: str = ""
    physical_cores: int = 1
    isa_flags: list[str] = field(default_factory=list)
    memory_pressure: str = "low"
    gpu_vendor: str = "none"
    gpus: list[dict[str, Any]] = field(default_factory=list)
    cuda_available: bool = False
    cuda_version: str = ""
    compute_capability: str = ""
    available_backends: dict[str, bool] = field(default_factory=dict)
    models_storage_path: str = ""
    models_disk_free_gb: float = 0.0
    models_disk_writable: bool = True
    audio_devices_count: int = 0
    core_policy_tier: str = ""
    hardware_profile: str = "Low"
    hardware_profile_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize hardware snapshot to JSON-friendly dictionary."""
        return asdict(self)


def classify_hardware_profile(
    *,
    total_ram_mb: int,
    free_ram_mb: int,
    total_vram_mb: int,
    free_vram_mb: int,
    physical_cores: int = 4,
    gpu_count: int = 0,
    distributed_nodes: int = 1,
) -> tuple[str, str]:
    """Classify host into 7 configurable hardware profiles based on live capacity & headroom."""
    if distributed_nodes > 1:
        return ("Distributed", f"{distributed_nodes} heterogeneous compute nodes online.")
    eff_ram_gb = total_ram_mb / 1024.0
    eff_vram_gb = total_vram_mb / 1024.0
    free_ram_gb = free_ram_mb / 1024.0
    free_vram_gb = free_vram_mb / 1024.0
    if gpu_count >= 2 or eff_vram_gb >= 32.0 or eff_ram_gb >= 96.0:
        return (
            "Workstation",
            f"{gpu_count} GPU(s) / {eff_vram_gb:.1f} GB VRAM / {eff_ram_gb:.0f} GB RAM supports high-concurrency heavy models.",
        )
    if eff_vram_gb >= 15.0 and eff_ram_gb >= 32.0:
        return (
            "Enthusiast",
            f"{eff_vram_gb:.1f} GB VRAM & {eff_ram_gb:.0f} GB RAM fits larger TTS, voice cloning & ACE-Step comfortably.",
        )
    if eff_vram_gb >= 8.0 and eff_ram_gb >= 24.0 and free_vram_gb >= 5.0:
        return (
            "High",
            f"{eff_vram_gb:.1f} GB VRAM ({free_vram_gb:.1f} GB free) & {eff_ram_gb:.0f} GB RAM fits parallel GPU workloads.",
        )
    if (eff_vram_gb >= 4.0 and eff_ram_gb >= 14.0) or (eff_ram_gb >= 22.0 and physical_cores >= 6):
        return (
            "Mid",
            f"{eff_vram_gb:.1f} GB VRAM ({free_vram_gb:.1f} GB free), {eff_ram_gb:.0f} GB RAM ({free_ram_gb:.1f} GB free): balanced quantized/offloaded execution.",
        )
    if eff_ram_gb >= 10.0 and physical_cores >= 4:
        return (
            "Low",
            f"{eff_ram_gb:.0f} GB RAM ({free_ram_gb:.1f} GB free), {eff_vram_gb:.1f} GB VRAM: CPU-first INT8/ONNX inference.",
        )
    return (
        "Entry",
        f"Constrained host ({eff_ram_gb:.0f} GB RAM, {physical_cores} cores, {eff_vram_gb:.1f} GB VRAM): lightweight CPU speech models only.",
    )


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
    return (
        False,
        "None",
        "N/A",
        0,
        0,
        [],
    ) if False else (True, gpu_name, driver, total_vram, free_vram, procs)


def _probe_cpu_info() -> tuple[str, int, list[str]]:
    cpu_name = platform.processor() or platform.machine() or "Unknown CPU"
    phys_cores = os_cpu_count()
    isa_flags: list[str] = []
    try:
        import psutil

        pc = psutil.cpu_count(logical=False)
        if pc:
            phys_cores = int(pc)
    except Exception:
        pass
    if platform.system() == "Windows":
        try:
            import winreg

            open_key = getattr(winreg, "OpenKey", None)
            hklm = getattr(winreg, "HKEY_LOCAL_MACHINE", None)
            query_val = getattr(winreg, "QueryValueEx", None)
            if callable(open_key) and hklm is not None and callable(query_val):
                with open_key(hklm, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                    val, _ = query_val(k, "ProcessorNameString")
                    if str(val).strip():
                        cpu_name = str(val).strip()
        except Exception:
            pass
    elif Path("/proc/cpuinfo").is_file():
        try:
            txt = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            for ln in txt.splitlines():
                if ln.lower().startswith("model name") and ":" in ln:
                    cpu_name = ln.split(":", 1)[1].strip()
                elif ln.lower().startswith("flags") and ":" in ln:
                    raw_flags = set(ln.split(":", 1)[1].strip().split())
                    isa_flags = [f for f in ("avx2", "avx512f", "fma", "neon") if f in raw_flags]
                    break
        except Exception:
            pass
    if not isa_flags and platform.machine().lower() in {"amd64", "x86_64"}:
        isa_flags = ["x86_64", "sse2"]
    elif not isa_flags and "arm" in platform.machine().lower():
        isa_flags = ["neon"]
    return cpu_name, int(phys_cores), isa_flags


def _probe_all_gpus() -> dict[str, Any]:
    gpu_found, gpu_name, driver, total_vram, free_vram, procs = _probe_nvidia_gpu()
    gpus: list[dict[str, Any]] = []
    vendor = "none"
    cuda_avail = False
    cuda_ver = ""
    compute_cap = ""

    if gpu_found:
        vendor = "nvidia"
        smi = _find_nvidia_smi()
        if smi:
            try:
                out = subprocess.check_output(
                    [smi, "--query-gpu=index,name,driver_version,memory.total,memory.free", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=4,
                    stderr=subprocess.DEVNULL,
                )
                for ln in out.splitlines():
                    pts = [p.strip() for p in ln.split(",")]
                    if len(pts) >= 5:
                        gpus.append(
                            {
                                "index": int(pts[0]),
                                "vendor": "nvidia",
                                "name": pts[1],
                                "driver_version": pts[2],
                                "total_vram_mb": int(float(pts[3])),
                                "free_vram_mb": int(float(pts[4])),
                            }
                        )
            except Exception:
                pass
        if not gpus:
            gpus.append(
                {
                    "index": 0,
                    "vendor": "nvidia",
                    "name": gpu_name,
                    "driver_version": driver,
                    "total_vram_mb": total_vram,
                    "free_vram_mb": free_vram,
                }
            )

    try:
        import torch

        if torch.cuda.is_available():
            cuda_avail = True
            cuda_ver = str(getattr(torch.version, "cuda", "") or "")
            maj, min_v = torch.cuda.get_device_capability(0)
            compute_cap = f"{maj}.{min_v}"
            if getattr(torch.version, "hip", None):
                vendor = "amd"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            vendor = "apple"
            gpu_name = "Apple Silicon GPU (MPS)"
            gpus.append({"index": 0, "vendor": "apple", "name": gpu_name, "driver_version": "macOS", "total_vram_mb": 0, "free_vram_mb": 0})
    except Exception:
        pass

    return {
        "nvidia_gpu_found": gpu_found,
        "gpu_name": gpu_name,
        "gpu_vendor": vendor,
        "driver_version": driver,
        "total_vram_mb": total_vram,
        "free_vram_mb": free_vram,
        "compute_processes": procs,
        "gpus": gpus,
        "cuda_available": cuda_avail,
        "cuda_version": cuda_ver,
        "compute_capability": compute_cap,
    }


def _probe_core_broker(core_url: str) -> tuple[bool, int, str]:
    try:
        with httpx.Client(trust_env=False, timeout=1.5) as client:
            resp = client.get(f"{core_url}/v1/leases")
            if resp.status_code == 200:
                data = resp.json()
                leases = data.get("leases") or []
                return True, len(leases), str(data.get("tier") or "")
    except Exception:
        pass
    return False, 0, ""


def probe_hardware(paths: StudioPaths | None = None) -> HardwareSnapshot:
    """Collect a fresh hardware, disk, pagefile, GPU, backend, and Core-broker snapshot."""
    sp = paths or resolve_studio_paths(ensure_dirs=False)
    total_ram_mb, free_ram_mb, total_pf_mb, free_pf_mb = _read_windows_memory()
    cpu_name, phys_cores, isa_flags = _probe_cpu_info()
    gpu_info = _probe_all_gpus()

    gpu_found = bool(gpu_info["nvidia_gpu_found"])
    gpu_name = str(gpu_info["gpu_name"])
    driver = str(gpu_info["driver_version"])
    total_vram_mb = int(gpu_info["total_vram_mb"])
    free_vram_mb = int(gpu_info["free_vram_mb"])
    procs = list(gpu_info["compute_processes"])

    target_drive = sp.data_dir if sp.data_dir.exists() else sp.module_root
    usage = shutil.disk_usage(str(target_drive))
    disk_free_gb = round(usage.free / (1024**3), 2)
    disk_total_gb = round(usage.total / (1024**3), 2)

    models_target = sp.models_dir if sp.models_dir.exists() else sp.module_root
    m_usage = shutil.disk_usage(str(models_target))
    models_disk_free_gb = round(m_usage.free / (1024**3), 2)
    writable = True
    try:
        models_target.mkdir(parents=True, exist_ok=True)
        probe_file = models_target / ".write_probe.tmp"
        probe_file.write_bytes(b"ok")
        probe_file.unlink(missing_ok=True)
    except Exception:
        writable = False

    tier, policy = classify_hardware_tier(
        total_ram_mb=total_ram_mb,
        total_vram_mb=total_vram_mb,
        nvidia_gpu_found=gpu_found,
    )
    hw_profile, hw_reason = classify_hardware_profile(
        total_ram_mb=total_ram_mb,
        free_ram_mb=free_ram_mb,
        total_vram_mb=total_vram_mb,
        free_vram_mb=free_vram_mb,
        physical_cores=phys_cores,
        gpu_count=len(gpu_info["gpus"]),
    )

    if total_ram_mb <= 0:
        pressure = "unknown"
    else:
        used_ratio = 1.0 - (free_ram_mb / float(total_ram_mb))
        if used_ratio >= 0.90:
            pressure = "critical"
        elif used_ratio >= 0.80:
            pressure = "high"
        elif used_ratio >= 0.65:
            pressure = "moderate"
        else:
            pressure = "low"

    # Conservative RAM budget: on 16 GB Windows systems, assume 6-7 GB usable max
    if total_ram_mb <= 18000:
        usable_ram_budget_mb = max(0, min(free_ram_mb, 6656))
    else:
        usable_ram_budget_mb = max(0, free_ram_mb - 2048)

    core_online, lease_count, core_tier = _probe_core_broker(get_core_url())
    avail_backends = probe_available_runtime_backends()
    audio_cnt = 0
    try:
        import sounddevice as sd

        audio_cnt = len(sd.query_devices())
    except Exception:
        audio_cnt = 0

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
        cpu_name=cpu_name,
        physical_cores=phys_cores,
        isa_flags=isa_flags,
        memory_pressure=pressure,
        gpu_vendor=str(gpu_info["gpu_vendor"]),
        gpus=list(gpu_info["gpus"]),
        cuda_available=bool(gpu_info["cuda_available"]),
        cuda_version=str(gpu_info["cuda_version"]),
        compute_capability=str(gpu_info["compute_capability"]),
        available_backends=avail_backends,
        models_storage_path=str(sp.models_dir),
        models_disk_free_gb=models_disk_free_gb,
        models_disk_writable=writable,
        audio_devices_count=audio_cnt,
        core_policy_tier=core_tier or tier,
        hardware_profile=hw_profile,
        hardware_profile_reason=hw_reason,
    )


def os_cpu_count() -> int:
    import os

    return os.cpu_count() or 1
