"""Explainable Hardware-Adaptive Model Recommendation Engine."""

from __future__ import annotations

from typing import Any

from .capabilities import (
    ExecutionCombination,
    probe_available_runtime_backends,
    select_execution_backend,
)
from .hardware import HardwareSnapshot, probe_hardware

_TIER_ORDER: dict[str, int] = {"T0": 0, "T1": 1, "T2": 2, "T3": 3, "T4": 4}

# Relative quality priors (0-100) calibrated by empirical benchmarks / architecture size
_QUALITY_PRIORS: dict[str, int] = {
    "studio/faster-whisper-large-v3-turbo": 94,
    "studio/qwen3-asr-0.6b-int8": 86,
    "studio/faster-whisper-small": 80,
    "k2-fsa/OmniVoice": 92,
    "studio/kokoro-int8-en": 87,
    "studio/indic-tiny-tts-english": 84,
    "studio/moss-tts-nano-100m": 78,
    "studio/neural-diarizer": 88,
    "studio/pyannote-diarization-3.1": 94,
    "studio/gtcrn-denoise": 85,
    "studio/deepfilternet3": 90,
    "studio/silero-vad-v5": 95,
    "studio/ace-step-1.5-turbo": 88,
}

# Measured local certification benchmarks (models absent here are marked compatibility_based)
_MEASURED_BENCHMARKS: dict[str, dict[str, Any]] = {
    "studio/qwen3-asr-0.6b-int8": {"quality": 87, "rtf": 0.08, "vram_mb": 0, "notes": "Verified Indian English WER benchmark & low CPU RAM"},
    "studio/faster-whisper-small": {"quality": 82, "rtf": 0.14, "vram_mb": 1000, "notes": "Verified CUDA/CPU ASR benchmark"},
    "studio/faster-whisper-large-v3-turbo": {"quality": 95, "rtf": 0.11, "vram_mb": 3200, "notes": "Verified highest ASR accuracy on >=6GB CUDA GPUs"},
    "studio/kokoro-int8-en": {"quality": 88, "rtf": 0.16, "vram_mb": 0, "notes": "Verified fast natural English ONNX CPU TTS"},
    "studio/indic-tiny-tts-english": {"quality": 84, "rtf": 0.12, "vram_mb": 450, "notes": "Verified fast Indian-English VITS TTS"},
    "k2-fsa/OmniVoice": {"quality": 93, "rtf": 0.35, "vram_mb": 2600, "notes": "Verified expressive zero-shot cloning & GPU synthesis"},
    "studio/moss-tts-nano-100m": {"quality": 78, "rtf": 0.25, "vram_mb": 0, "notes": "Verified ultra-low-RAM 100M CPU TTS"},
    "studio/neural-diarizer": {"quality": 86, "rtf": 0.18, "vram_mb": 0, "notes": "Verified Silero+WeSpeaker ResNet34 neural diarization"},
    "studio/gtcrn-denoise": {"quality": 85, "rtf": 0.03, "vram_mb": 0, "notes": "Verified +8.7 to +10.3 dB SNR improvement on raw speech"},
    "studio/silero-vad-v5": {"quality": 95, "rtf": 0.01, "vram_mb": 0, "notes": "Verified 16 kHz Silero VAD v5"},
    "studio/ace-step-1.5-turbo": {"quality": 88, "rtf": 0.90, "vram_mb": 4800, "notes": "Verified INT8 + CPU/DiT offload music generation"},
}


def evaluate_model_fit(
    item: dict[str, Any],
    snap: HardwareSnapshot,
    *,
    runtime_backends: dict[str, bool],
    priority: str = "balanced",
) -> dict[str, Any]:
    """Evaluate compatibility, resource headroom, disk capacity, backend selection, and explainable score."""
    mid = str(item.get("model_id") or "")
    role = str(item.get("role") or "asr").lower()
    vram_req = int(item.get("vram_est_mb") or 0)
    ram_req = int(item.get("ram_est_mb") or 512)
    disk_mb = int(item.get("disk_mb") or 256)
    disk_gb = round(disk_mb / 1024.0, 2)
    min_tier = str(item.get("min_tier") or "T1").upper()

    combos_raw = item.get("execution_combinations") or []
    combos = [
        ExecutionCombination(
            backend=str(c.get("backend") or "cpu"),
            device=str(c.get("device") or "cpu"),
            precision=str(c.get("precision") or "fp32"),
            supported=bool(c.get("supported", True)),
            notes=str(c.get("notes") or ""),
        )
        for c in combos_raw
        if isinstance(c, dict)
    ]

    free_vram = snap.free_vram_mb if snap.nvidia_gpu_found else 0
    total_vram = snap.total_vram_mb if snap.nvidia_gpu_found else 0
    ram_budget = max(snap.usable_ram_budget_mb, snap.free_ram_mb)

    pref_dev = "cpu" if priority == "low_memory" else "auto"
    bsel = select_execution_backend(
        combos,
        preferred_device=pref_dev,
        available_vram_mb=free_vram or total_vram,
        min_vram_mb=vram_req,
        runtime_backends=runtime_backends,
    )

    reasons: list[str] = []
    blockers: list[str] = []

    if bsel.selected_backend == "none":
        blockers.append(f"No compatible runtime backend on host ({bsel.reason})")
    else:
        reasons.append(bsel.reason)

    # VRAM / GPU memory check
    if vram_req > 0 and bsel.selected_device == "cuda":
        if total_vram < int(vram_req * 0.85):
            blockers.append(f"Total VRAM {total_vram} MB below model minimum ~{vram_req} MB")
        elif free_vram > 0 and free_vram < int(vram_req * 0.75):
            blockers.append(f"Current free VRAM {free_vram} MB insufficient for {vram_req} MB (other apps active)")
        else:
            reasons.append(f"Fits GPU VRAM ({free_vram}/{total_vram} MB available vs ~{vram_req} MB required)")
    elif vram_req == 0 or bsel.selected_device == "cpu":
        reasons.append(f"CPU/RAM capable (~{ram_req} MB RAM required vs {ram_budget} MB budget)")

    # RAM budget check (account for generous total RAM even when CPU-only)
    if ram_req > max(ram_budget, snap.total_ram_mb - 2048):
        blockers.append(f"RAM requirement ~{ram_req} MB exceeds usable host budget ({ram_budget} MB)")

    # Disk space guardrail (never exhaust storage on uninstalled model)
    is_installed = str(item.get("state") or "") in {"READY", "LOADED", "BUSY", "UNLOADED"}
    avail_disk_gb = float(snap.models_disk_free_gb or snap.disk_free_gb)
    if not is_installed and (disk_gb + 1.5) > avail_disk_gb:
        blockers.append(f"Insufficient free disk ({avail_disk_gb:.2f} GB free, needs {disk_gb:.2f} GB + 1.5 GB buffer)")

    # Exclusive heavy music warning when VRAM tight (6 GB class)
    if role == "music" and vram_req >= 4000 and total_vram <= 6500:
        if total_vram >= 5500 and snap.nvidia_gpu_found:
            reasons.append("Requires exclusive GPU slot (INT8 + CPU/DiT offloading) on 6 GB VRAM hosts")
        else:
            blockers.append("Local neural music generation exceeds available VRAM; use remote/distributed worker")

    feasible = len(blockers) == 0
    bench = _MEASURED_BENCHMARKS.get(mid)
    rec_basis = "benchmark_based" if bench is not None else "compatibility_based"
    quality = int(bench["quality"]) if bench is not None else _QUALITY_PRIORS.get(mid, 72)
    rtf_est = float(bench["rtf"]) if bench is not None else (0.45 if vram_req > 1500 else 0.25)
    cold_ms = int(item.get("estimated_cold_start_ms") or (4500 if vram_req > 1500 else 1200))

    # Composite utility score for ranking candidates within capability
    score = float(quality)
    # On high-VRAM workstations (>=10 GB), do not let an already-installed lightweight model
    # eclipse substantially higher-quality GPU models when quality/balanced is requested.
    high_vram_host = snap.nvidia_gpu_found and total_vram >= 10000 and free_vram >= 4000
    install_bonus = 4.0 if (high_vram_host and priority in {"balanced", "quality"}) else 18.0
    if is_installed:
        score += install_bonus
        reasons.append("Already installed locally")
    elif item.get("staged_available"):
        score += 10.0 if not high_vram_host else 4.0
        reasons.append("Staged weights locally verified")
    if bench is not None:
        reasons.append(f"Benchmark-verified ({bench['notes']})")
    else:
        reasons.append("Compatibility-based estimate (no local benchmark yet)")

    if priority == "speed":
        score -= (cold_ms / 250.0) + (ram_req / 300.0) + (rtf_est * 12.0)
        if bsel.selected_device in {"cuda", "onnx_cuda", "onnx_cpu"}:
            score += 8.0
    elif priority == "quality":
        score += quality * 0.45
        if bsel.selected_device == "cuda" and high_vram_host:
            score += 6.0
    elif priority == "low_memory":
        score -= (vram_req + ram_req) / 180.0
    else:  # balanced
        score -= (cold_ms / 600.0) if not high_vram_host else (cold_ms / 1800.0)
        if high_vram_host and bsel.selected_device == "cuda":
            score += 8.0
        if bsel.fallback_used:
            score -= 6.0

    if not feasible:
        score -= 1000.0

    return {
        "model_id": mid,
        "label": item.get("label") or mid,
        "role": role,
        "capabilities": list(item.get("capabilities") or [role]),
        "min_tier": min_tier,
        "vram_est_mb": vram_req,
        "ram_est_mb": ram_req,
        "disk_mb": disk_mb,
        "disk_gb": disk_gb,
        "quantization": item.get("quantization") or "fp16",
        "state": item.get("state") or "NOT_INSTALLED",
        "staged_available": bool(item.get("staged_available")),
        "backend_selection": bsel.to_dict(),
        "execution_combinations": combos_raw,
        "estimated_cold_start_ms": cold_ms,
        "rtf_est": rtf_est,
        "quality_score": quality,
        "recommendation_basis": rec_basis,
        "rank_score": round(score, 2),
        "feasible": feasible,
        "reason": "; ".join(blockers if blockers else reasons),
        "blockers": blockers,
        "advantages": reasons,
    }


def recommend_models_for_hardware(
    models: list[dict[str, Any]],
    snap: HardwareSnapshot,
    *,
    priority: str = "balanced",
) -> dict[str, Any]:
    """Produce explainable per-role/capability recommendations, storage estimates, and warnings."""
    prio = (priority or "balanced").strip().lower()
    if prio not in {"balanced", "quality", "speed", "low_memory"}:
        prio = "balanced"
    backends = snap.available_backends or probe_available_runtime_backends()

    evaluated = [
        evaluate_model_fit(m, snap, runtime_backends=backends, priority=prio)
        for m in models
    ]
    by_role: dict[str, list[dict[str, Any]]] = {}
    for entry in evaluated:
        by_role.setdefault(entry["role"], []).append(entry)

    recommendations: dict[str, Any] = {}
    total_download_mb = 0
    for role, cands in sorted(by_role.items()):
        ranked = sorted(
            cands,
            key=lambda c: (-float(c["rank_score"]), int(c["vram_est_mb"]), int(c["ram_est_mb"])),
        )
        feasible = [c for c in ranked if c["feasible"]]
        incompatible = [c for c in ranked if not c["feasible"]]
        primary = feasible[0] if feasible else None
        if primary and primary["state"] not in {"READY", "LOADED", "BUSY", "UNLOADED"}:
            total_download_mb += int(primary["disk_mb"])

        def _pick(cands_list: list[dict[str, Any]], key_fn: Any) -> dict[str, Any] | None:
            if not cands_list:
                return None
            chosen = min(cands_list, key=key_fn)
            return {
                "model_id": chosen["model_id"],
                "quality_score": chosen["quality_score"],
                "recommendation_basis": chosen["recommendation_basis"],
                "device": chosen["backend_selection"]["selected_device"],
                "vram_est_mb": chosen["vram_est_mb"],
                "ram_est_mb": chosen["ram_est_mb"],
            }

        bench_feasible = [c for c in feasible if c["recommendation_basis"] == "benchmark_based"]
        cpu_feasible = [
            c
            for c in feasible
            if c["backend_selection"]["selected_device"] == "cpu"
            or any(
                isinstance(ec, dict) and str(ec.get("device") or "") == "cpu" and bool(ec.get("supported", True))
                for ec in (c.get("execution_combinations") or [])
            )
        ]
        gpu_feasible = [
            c
            for c in feasible
            if c["backend_selection"]["selected_device"] in {"cuda", "onnx_cuda", "dml", "mps"}
        ]
        dimensions = {
            "lowest_resource": _pick(feasible, lambda c: (int(c["vram_est_mb"]), int(c["ram_est_mb"]), int(c["disk_mb"]))),
            "fastest_inference": _pick(feasible, lambda c: (float(c["rtf_est"]), int(c["estimated_cold_start_ms"]), int(c["ram_est_mb"]))),
            "best_quality": _pick(bench_feasible or feasible, lambda c: (-int(c["quality_score"]), int(c["vram_est_mb"]))),
            "balanced": _pick([primary] if primary else [], lambda c: 0),
            "highest_supported_quality": _pick(feasible, lambda c: (-int(c["quality_score"]), int(c["vram_est_mb"]))),
            "cpu_only": _pick(cpu_feasible, lambda c: (-int(c["quality_score"]), int(c["ram_est_mb"]))),
            "gpu_optimized": _pick(gpu_feasible, lambda c: (-int(c["quality_score"]), int(c["vram_est_mb"]))),
        }

        recommendations[role] = {
            "primary": primary,
            "recommendation_basis": primary["recommendation_basis"] if primary else "compatibility_based",
            "dimensions": dimensions,
            "alternatives": feasible[1:4] if feasible else ranked[:2],
            "not_recommended": [
                {"model_id": x["model_id"], "reason": x["reason"], "disk_gb": x["disk_gb"]}
                for x in incompatible[:4]
            ],
            "reason": (
                primary["reason"]
                if primary
                else (incompatible[0]["reason"] if incompatible else "No models registered for this role")
            ),
        }

    return {
        "ok": True,
        "priority": prio,
        "tier": snap.tier,
        "tier_policy": snap.tier_policy,
        "hardware_profile": snap.hardware_profile,
        "hardware_profile_reason": snap.hardware_profile_reason,
        "nvidia_gpu_found": snap.nvidia_gpu_found,
        "gpu_vendor": snap.gpu_vendor,
        "total_vram_mb": snap.total_vram_mb if snap.nvidia_gpu_found else 0,
        "free_vram_mb": snap.free_vram_mb if snap.nvidia_gpu_found else 0,
        "usable_ram_budget_mb": max(snap.usable_ram_budget_mb, snap.free_ram_mb),
        "models_disk_free_gb": float(snap.models_disk_free_gb or snap.disk_free_gb),
        "estimated_recommended_download_gb": round(total_download_mb / 1024.0, 2),
        "recommendations": recommendations,
    }

