"""Interactive & scriptable Audio Studio hardware-adaptive setup wizard.

Runs standalone (Core optional) or alongside Jarvis Core:
1. Detects CPU, RAM, GPU, VRAM, storage, runtime backends, audio devices & Core status.
2. Classifies 7-tier Hardware Profile & explains per-capability model recommendations.
3. Displays download size, disk headroom & compatibility blockers.
4. Supports Minimal / Recommended / Full / Custom / Skip installation modes.
5. Verifies installs, runs quick load/health checks, and writes `setup_installation_report.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_MODULE_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _MODULE_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from studio.artifacts import utc_now_iso  # noqa: E402
from studio.db import StudioDatabase  # noqa: E402
from studio.hardware import probe_hardware  # noqa: E402
from studio.model_registry import ModelRegistry  # noqa: E402
from studio.paths import resolve_studio_paths  # noqa: E402


def _select_models_for_mode(
    mode: str,
    rec_report: dict[str, Any],
    all_models: list[dict[str, Any]],
    *,
    custom_models: list[str] | None = None,
) -> tuple[list[str], list[dict[str, str]]]:
    clean_mode = (mode or "Recommended").strip().lower()
    skipped: list[dict[str, str]] = []
    selected: list[str] = []

    if clean_mode == "skip":
        return [], [{"model_id": "all", "reason": "User chose Skip downloads"}]

    if clean_mode == "custom" and custom_models:
        model_map = {m["model_id"]: m for m in all_models}
        for mid in custom_models:
            if mid in model_map:
                selected.append(mid)
            else:
                skipped.append({"model_id": mid, "reason": "Unknown model_id"})
        return selected, skipped

    recs = rec_report.get("recommendations") or {}
    minimal_roles = {"vad", "asr", "tts"}

    for role, rinfo in sorted(recs.items()):
        if clean_mode == "minimal" and role not in minimal_roles:
            continue
        primary = rinfo.get("primary")
        if primary and primary.get("feasible"):
            selected.append(str(primary["model_id"]))
        elif primary:
            skipped.append({"model_id": str(primary["model_id"]), "reason": str(primary.get("reason") or "incompatible")})
        if clean_mode == "full":
            for alt in rinfo.get("alternatives") or []:
                if alt.get("feasible") and alt["model_id"] not in selected:
                    selected.append(str(alt["model_id"]))
        for nr in rinfo.get("not_recommended") or []:
            skipped.append({"model_id": str(nr["model_id"]), "reason": str(nr.get("reason") or "exceeds host limits")})

    return selected, skipped


def run_setup_wizard(
    *,
    mode: str = "Recommended",
    priority: str = "balanced",
    auto_approve: bool = False,
    custom_models: list[str] | None = None,
    emit_json: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    paths = resolve_studio_paths(ensure_dirs=True)
    hw = probe_hardware(paths)
    db = StudioDatabase(paths.db_path)
    reg = ModelRegistry(db, paths)
    all_models = reg.list_models()
    rec = reg.recommend_models(hw, priority=priority)

    chosen_mode = mode
    if not auto_approve and sys.stdin.isatty() and (mode or "").lower() == "interactive":
        print("\n=== Adaptive Local AI Audio Studio Setup Wizard ===")
        print(f"CPU: {hw.cpu_name} ({hw.physical_cores} physical / {hw.cpu_count} logical cores)")
        print(f"RAM: {hw.free_ram_mb}/{hw.total_ram_mb} MB free (pressure={hw.memory_pressure})")
        print(f"GPU: {hw.gpu_name} ({hw.free_vram_mb}/{hw.total_vram_mb} MB VRAM free, vendor={hw.gpu_vendor})")
        print(f"Disk: {hw.models_disk_free_gb} GB free at {hw.models_storage_path}")
        print(f"Profile: {hw.hardware_profile} (Tier {hw.tier}) — {hw.hardware_profile_reason}")
        print(f"Jarvis Core: {'ONLINE' if hw.core_broker_online else 'OFFLINE (standalone mode supported)'}\n")
        print("Recommendations by capability:")
        for role, info in sorted((rec.get("recommendations") or {}).items()):
            prim = info.get("primary")
            print(f"  - {role}: {prim['model_id'] if prim else 'NONE'} ({info.get('reason', '')})")
        print("\nModes: [1] Minimal  [2] Recommended  [3] Full  [4] Custom  [5] Skip downloads")
        ans = input("Select installation mode [2]: ").strip() or "2"
        chosen_mode = {"1": "Minimal", "2": "Recommended", "3": "Full", "4": "Custom", "5": "Skip"}.get(ans, "Recommended")
        if chosen_mode == "Custom":
            raw_ids = input("Enter comma-separated model IDs: ").strip()
            custom_models = [x.strip() for x in raw_ids.split(",") if x.strip()]

    selected_ids, skipped_items = _select_models_for_mode(
        chosen_mode,
        rec,
        all_models,
        custom_models=custom_models,
    )

    installed_results: list[dict[str, Any]] = []
    failed_results: list[dict[str, Any]] = []

    avail_gb = float(hw.models_disk_free_gb or hw.disk_free_gb)
    est_need_gb = sum(
        int((reg.get_model(mid) or {}).get("disk_mb") or 0)
        for mid in selected_ids
        if (reg.get_model(mid) or {}).get("state") not in {"READY", "LOADED"}
    ) / 1024.0

    if est_need_gb > 0 and (est_need_gb + 1.0) > avail_gb:
        skipped_items.append(
            {
                "model_id": "batch_download",
                "reason": f"Requested download ({est_need_gb:.2f} GB) exceeds free disk ({avail_gb:.2f} GB)",
            }
        )
    elif chosen_mode.lower() != "skip":
        for mid in selected_ids:
            info = reg.get_model(mid)
            if info is None:
                failed_results.append({"model_id": mid, "error": "Unknown model_id"})
                continue
            if info["state"] in {"READY", "LOADED"} and info.get("local_path") and Path(info["local_path"]).exists():
                installed_results.append({"model_id": mid, "status": "already_installed", "local_path": info["local_path"]})
                continue
            # Install locally staged / file / URL models safely; skip remote hub downloads if offline or missing repo
            if info.get("staged_available") or str(info.get("repo_or_url") or "").startswith(("http://", "https://", "file://")):
                try:
                    res = reg.install_model(mid)
                    installed_results.append({"model_id": mid, "status": "installed_verified", "local_path": res.get("local_path", "")})
                except Exception as exc:
                    failed_results.append({"model_id": mid, "error": str(exc)})
            else:
                skipped_items.append({"model_id": mid, "reason": "Requires online HuggingFace download (skip in auto mode unless explicitly installed)"})

    report = {
        "ok": len(failed_results) == 0,
        "timestamp_utc": utc_now_iso(),
        "mode": chosen_mode,
        "priority": priority,
        "standalone_mode": not hw.core_broker_online,
        "hardware": hw.to_dict(),
        "recommendations": rec,
        "selected_models": selected_ids,
        "installed_or_verified": installed_results,
        "skipped": skipped_items,
        "failed": failed_results,
        "estimated_download_gb": round(est_need_gb, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    rep_path = paths.data_dir / "setup_installation_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(rep_path)

    if emit_json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Setup complete ({chosen_mode}): {len(installed_results)} verified, {len(skipped_items)} skipped, {len(failed_results)} failed.")
        print(f"Report written to: {rep_path}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Adaptive Local AI Audio Studio Setup Wizard")
    ap.add_argument("--mode", default="Recommended", choices=["Minimal", "Recommended", "Full", "Custom", "Skip", "interactive"])
    ap.add_argument("--priority", default="balanced", choices=["balanced", "quality", "speed", "low_memory"])
    ap.add_argument("--models", default="", help="Comma-separated model IDs for Custom mode")
    ap.add_argument("--auto-approve", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    custom_list = [x.strip() for x in args.models.split(",") if x.strip()] if args.models else None
    rep = run_setup_wizard(
        mode=args.mode,
        priority=args.priority,
        auto_approve=args.auto_approve,
        custom_models=custom_list,
        emit_json=args.json,
    )
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

