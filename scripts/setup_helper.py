import argparse
import json
import os
import shutil
import sys
import tarfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def model_target_dir(models_audio_root: Path, model_entry: dict) -> Path:
    return models_audio_root / model_entry["category"] / model_entry["id"]


def is_model_installed(models_audio_root: Path, model_entry: dict) -> bool:
    tdir = model_target_dir(models_audio_root, model_entry)
    if not tdir.exists():
        return False
    stype = model_entry["source_type"]
    if stype == "github_file":
        return (tdir / model_entry["filename"]).is_file() and (tdir / model_entry["filename"]).stat().st_size > 1024
    return (tdir / ".installed.json").is_file()


def dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024.0 * 1024.0), 1)


def download_file_resumable(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.exists() else 0

    headers = {"User-Agent": "JarvisAudioSetup/1.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        mode = "ab" if (existing > 0 and status == 206) else "wb"
        if mode == "wb":
            existing = 0
        total_len = resp.headers.get("Content-Length")
        expected_total = (int(total_len) + existing) if total_len else None

        downloaded = existing
        last_pct = -5
        with open(part, mode) as f:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if expected_total:
                    pct = int((downloaded * 100) / expected_total)
                    if pct >= last_pct + 10:
                        last_pct = pct
                        mb_done = downloaded / (1024.0 * 1024.0)
                        mb_tot = expected_total / (1024.0 * 1024.0)
                        print(f"    {pct:3d}% ({mb_done:.1f} / {mb_tot:.1f} MB)", flush=True)
    if dest.exists():
        dest.unlink()
    part.replace(dest)


def install_model(models_audio_root: Path, cache_tmp_root: Path, model_entry: dict) -> Path:
    tdir = model_target_dir(models_audio_root, model_entry)
    tdir.mkdir(parents=True, exist_ok=True)
    stype = model_entry["source_type"]

    if is_model_installed(models_audio_root, model_entry):
        print(f"  [SKIP] {model_entry['id']} already present at {tdir}")
        return tdir

    print(f"  [GET]  {model_entry['id']} (~{model_entry['size_mb']} MB) -> {tdir}")
    if stype == "github_file":
        dest = tdir / model_entry["filename"]
        download_file_resumable(model_entry["url"], dest)
    elif stype == "github_files":
        for fentry in model_entry["files"]:
            dest = tdir / fentry["filename"]
            if dest.is_file() and dest.stat().st_size > 1024:
                continue
            download_file_resumable(fentry["url"], dest)
    elif stype == "github_tar_bz2":
        archive = cache_tmp_root / f"{model_entry['id']}.tar.bz2"
        download_file_resumable(model_entry["url"], archive)
        extract_tmp = cache_tmp_root / f"extract_{model_entry['id']}"
        if extract_tmp.exists():
            shutil.rmtree(extract_tmp, ignore_errors=True)
        extract_tmp.mkdir(parents=True, exist_ok=True)
        print(f"    Extracting {archive.name}...")
        with tarfile.open(archive, "r:bz2") as tf:
            tf.extractall(extract_tmp)
        hint = model_entry.get("extracted_dir_hint", "")
        src_dir = (extract_tmp / hint) if (hint and (extract_tmp / hint).is_dir()) else extract_tmp
        entries = list(src_dir.iterdir())
        if len(entries) == 1 and entries[0].is_dir() and not hint:
            src_dir = entries[0]
        for item in src_dir.iterdir():
            dst = tdir / item.name
            if dst.exists():
                if dst.is_dir():
                    shutil.rmtree(dst)
                else:
                    dst.unlink()
            shutil.move(str(item), str(dst))
        shutil.rmtree(extract_tmp, ignore_errors=True)
        archive.unlink(missing_ok=True)
    elif stype == "huggingface_repo":
        from huggingface_hub import snapshot_download

        repo_id = model_entry["repo_id"]
        revision = model_entry.get("revision") or None
        print(f"    Downloading HuggingFace snapshot {repo_id}@{revision or 'main'}...")
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(tdir),
        )
    else:
        raise ValueError(f"Unsupported source_type: {stype}")

    save_json(
        tdir / ".installed.json",
        {
            "id": model_entry["id"],
            "installed_utc": datetime.now(timezone.utc).isoformat(),
            "source_type": stype,
            "size_mb": dir_size_mb(tdir),
        },
    )
    print(f"  [OK]   {model_entry['id']} ready ({dir_size_mb(tdir)} MB).")
    return tdir


def recommend_tier(hw: dict, profiles: dict) -> str:
    rec = (hw.get("recommendations") or {}).get("audio_tier")
    if rec in profiles:
        return rec
    gpu_found = bool(hw.get("nvidia_gpu_found"))
    vram_mb = int(hw.get("total_vram_mb") or 0)
    if gpu_found and vram_mb >= 20000:
        return "workstation_24gb"
    if gpu_found and vram_mb >= 10000:
        return "mid_12gb"
    if gpu_found and vram_mb >= 4000:
        return "laptop_6gb"
    return "cpu_only"


def build_plan_summary(hw: dict, profiles_doc: dict, catalog_doc: dict, models_audio_root: Path, requested_profile: str, include_optional: bool) -> dict:
    profiles = profiles_doc["profiles"]
    catalog_map = {m["id"]: m for m in catalog_doc["models"]}
    recommended = recommend_tier(hw, profiles)
    selected = requested_profile if (requested_profile and requested_profile in profiles) else recommended
    prof = profiles[selected]

    target_ids = list(prof.get("recommended_core_models", []))
    if include_optional:
        for mid in prof.get("optional_upgrade_models", []):
            if mid not in target_ids:
                target_ids.append(mid)

    models_plan = []
    download_mb = 0.0
    for mid in target_ids:
        if mid not in catalog_map:
            continue
        m = catalog_map[mid]
        installed = is_model_installed(models_audio_root, m)
        if not installed:
            download_mb += float(m["size_mb"])
        models_plan.append(
            {
                "id": m["id"],
                "category": m["category"],
                "display_name": m["display_name"],
                "runtime": m["runtime"],
                "size_mb": m["size_mb"],
                "vram_est_mb": m["vram_est_mb"],
                "ram_est_mb": m["ram_est_mb"],
                "installed": installed,
                "target_dir": str(model_target_dir(models_audio_root, m)),
            }
        )

    return {
        "recommended_profile": recommended,
        "selected_profile": selected,
        "profile_label": prof["label"],
        "profile_description": prof["description"],
        "live_voice": prof["live_voice"],
        "models_plan": models_plan,
        "total_download_mb": round(download_mb, 1),
    }


def write_active_profile(module_root: Path, models_audio_root: Path, hw: dict, profiles_doc: dict, catalog_doc: dict, selected_profile: str) -> Path:
    prof = profiles_doc["profiles"][selected_profile]
    catalog_map = {m["id"]: m for m in catalog_doc["models"]}

    resolved_paths = {}
    for m in catalog_doc["models"]:
        tdir = model_target_dir(models_audio_root, m)
        resolved_paths[m["id"]] = {
            "installed": is_model_installed(models_audio_root, m),
            "category": m["category"],
            "runtime": m["runtime"],
            "path": str(tdir / m["filename"]) if m["source_type"] == "github_file" else str(tdir),
            "vram_est_mb": m["vram_est_mb"],
            "ram_est_mb": m["ram_est_mb"],
        }

    active = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "selected_profile": selected_profile,
        "profile_label": prof["label"],
        "host_hardware_snapshot": {
            "cpu": hw.get("cpu"),
            "logical_processors": hw.get("logical_processors"),
            "total_ram_mb": hw.get("total_ram_mb"),
            "nvidia_gpu_found": hw.get("nvidia_gpu_found"),
            "nvidia_gpu_name": hw.get("nvidia_gpu_name"),
            "total_vram_mb": hw.get("total_vram_mb"),
            "tier": hw.get("tier"),
        },
        "live_voice": prof["live_voice"],
        "expressive_tts": prof.get("expressive_tts"),
        "meeting_diarization": prof.get("meeting_diarization"),
        "music_generation": prof.get("music_generation"),
        "models": resolved_paths,
    }
    out_path = module_root / "config" / "active_profile.json"
    save_json(out_path, active)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module-root", required=True)
    parser.add_argument("--jarvis-root", required=True)
    parser.add_argument("--hardware-json", required=True)
    parser.add_argument("--action", choices=["plan", "install", "lock"], required=True)
    parser.add_argument("--profile", default="")
    parser.add_argument("--include-optional", action="store_true")
    parser.add_argument("--model-ids", default="")
    args = parser.parse_args()

    module_root = Path(args.module_root).resolve()
    jarvis_root = Path(args.jarvis_root).resolve()
    models_audio_root = module_root / "models"
    ws_base = (jarvis_root / "workspaces" / "audio-engine") if (jarvis_root / "modules").is_dir() else (module_root / "workspace")
    cache_tmp_root = ws_base / "_setup_tmp"
    cache_tmp_root.mkdir(parents=True, exist_ok=True)

    hw = load_json(Path(args.hardware_json))
    profiles_doc = load_json(module_root / "config" / "resource_profiles.json")
    catalog_doc = load_json(module_root / "config" / "models_catalog.json")
    catalog_map = {m["id"]: m for m in catalog_doc["models"]}

    plan = build_plan_summary(hw, profiles_doc, catalog_doc, models_audio_root, args.profile, args.include_optional)

    if args.action == "plan":
        print(json.dumps(plan, indent=2))
        return 0

    if args.action == "install":
        ids = [x.strip() for x in args.model_ids.split(",") if x.strip()] if args.model_ids else [m["id"] for m in plan["models_plan"]]
        for mid in ids:
            if mid not in catalog_map:
                print(f"  [WARN] Unknown model id skipped: {mid}", file=sys.stderr)
                continue
            install_model(models_audio_root, cache_tmp_root, catalog_map[mid])

    active_path = write_active_profile(module_root, models_audio_root, hw, profiles_doc, catalog_doc, plan["selected_profile"])
    print(f"Active profile locked at: {active_path} (tier={plan['selected_profile']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
