"""Agent-friendly `audio-studio` CLI with JSON output."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx

from .artifacts import ArtifactStore
from .asr import AudioTranscriber
from .audio_devices import (
    acoustic_mic_validation,
    enumerate_audio_devices,
    loopback_validation,
    playback_diagnostic,
    record_mic_diagnostic,
)
from .benchmark import run_asr_indian_english_benchmark
from .cache import StudioCacheManager
from .db import StudioDatabase
from .diarization import MeetingDiarizationService
from .dsp import StudioDspService
from .hardware import probe_hardware
from .headless_host import serve_headless
from .jobs import StudioJobManager
from .model_registry import ModelRegistry
from .music import MusicAndSfxService
from .paths import get_core_url, get_studio_host, get_studio_port, resolve_studio_paths
from .master_brain import BrainInvokeRequestV1, export_brain_contract, invoke_brain_capability
from .resource_adapter import CoreResourceAdapter, create_resource_manager
from .tts import SpeechSynthesizer, benchmark_tts_engines
from .voice_profiles import VoiceProfileRegistry
from .worker_supervisor import WorkerSupervisor


def _server_base_url() -> str:
    host = get_studio_host()
    if host == "0.0.0.0":
        host = "127.0.0.1"
    return f"http://{host}:{get_studio_port()}"


def _try_server_get(path: str) -> dict[str, Any] | None:
    try:
        with httpx.Client(trust_env=False, timeout=2.0) as client:
            r = client.get(f"{_server_base_url()}{path}")
            if r.status_code < 500:
                return r.json()
    except Exception:
        return None
    return None


def _try_server_post(path: str, payload: dict[str, Any] | None = None) -> dict[str, Any] | None:
    try:
        with httpx.Client(trust_env=False, timeout=5.0) as client:
            r = client.post(f"{_server_base_url()}{path}", json=payload or {})
            if r.status_code < 500:
                return r.json()
    except Exception:
        return None
    return None


def _print_result(data: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        for key, value in data.items():
            print(f"{key}: {value}")


def _cmd_doctor(as_json: bool) -> int:
    paths = resolve_studio_paths(ensure_dirs=True)
    hw = probe_hardware(paths)
    db = StudioDatabase(paths.db_path)
    _ = db
    server_health = _try_server_get("/api/v1/health")
    checks = {
        "python": sys.version.split()[0],
        "data_dir": str(paths.data_dir),
        "db_exists": paths.db_path.is_file(),
        "core_exe_exists": paths.core_exe.is_file(),
        "core_url": get_core_url(),
        "core_broker_online": hw.core_broker_online,
        "studio_server_online": bool(server_health and server_health.get("ok")),
        "tier": hw.tier,
        "free_ram_mb": hw.free_ram_mb,
        "usable_ram_budget_mb": hw.usable_ram_budget_mb,
        "free_vram_mb": hw.free_vram_mb,
        "disk_free_gb": hw.disk_free_gb,
    }
    ok = checks["db_exists"] and checks["disk_free_gb"] > 1.0
    payload = {"ok": ok, "checks": checks, "hardware": hw.to_dict()}
    _print_result(payload, as_json=as_json)
    return 0 if ok else 1


def _cmd_hardware(as_json: bool) -> int:
    hw = probe_hardware(resolve_studio_paths(ensure_dirs=False))
    payload = {"ok": True, "hardware": hw.to_dict()}
    _print_result(payload, as_json=as_json)
    return 0


def _cmd_models_list(as_json: bool) -> int:
    remote = _try_server_get("/api/v1/models")
    if remote is not None:
        _print_result(remote, as_json=as_json)
        return 0
    paths = resolve_studio_paths(ensure_dirs=True)
    reg = ModelRegistry(StudioDatabase(paths.db_path), paths)
    models = reg.list_models()
    _print_result({"ok": True, "count": len(models), "models": models}, as_json=as_json)
    return 0


def _cmd_models_recommend(as_json: bool) -> int:
    remote = _try_server_get("/api/v1/models/recommend")
    if remote is not None:
        _print_result(remote, as_json=as_json)
        return 0
    paths = resolve_studio_paths(ensure_dirs=True)
    hw = probe_hardware(paths)
    reg = ModelRegistry(StudioDatabase(paths.db_path), paths)
    _print_result(reg.recommend_models(hw), as_json=as_json)
    return 0


def _cmd_models_install(model_id: str, source_path: str, as_json: bool) -> int:
    paths = resolve_studio_paths(ensure_dirs=True)
    reg = ModelRegistry(StudioDatabase(paths.db_path), paths)
    src = Path(source_path) if source_path else None
    try:
        info = reg.install_model(model_id, source_path=src)
        _print_result({"ok": True, "model": info}, as_json=as_json)
        return 0
    except Exception as exc:
        _print_result({"ok": False, "model_id": model_id, "error": str(exc)}, as_json=as_json)
        return 1


def _cmd_models_unload(model_id: str, as_json: bool) -> int:
    remote = _try_server_post(f"/api/v1/models/{model_id}/unload")
    if remote is not None:
        _print_result(remote, as_json=as_json)
        return 0 if remote.get("ok") else 1
    _print_result({"ok": True, "unloaded": False, "reason": "server_offline", "model_id": model_id}, as_json=as_json)
    return 0


def _cmd_cache_stats(as_json: bool) -> int:
    remote = _try_server_get("/api/v1/cache/stats")
    if remote is not None:
        _print_result(remote, as_json=as_json)
        return 0
    paths = resolve_studio_paths(ensure_dirs=True)
    cache = StudioCacheManager(StudioDatabase(paths.db_path), paths)
    _print_result(cache.stats(), as_json=as_json)
    return 0


def _cmd_cache_clear(namespace: str | None, include_pinned: bool, as_json: bool) -> int:
    remote = _try_server_post("/api/v1/cache/clear", {"namespace": namespace, "include_pinned": include_pinned})
    if remote is not None:
        _print_result(remote, as_json=as_json)
        return 0
    paths = resolve_studio_paths(ensure_dirs=True)
    cache = StudioCacheManager(StudioDatabase(paths.db_path), paths)
    _print_result(cache.clear_namespace(namespace, include_pinned=include_pinned), as_json=as_json)
    return 0


def _cmd_transcribe(audio_path: str, model_id: str, device: str, language: str, hotwords: str, as_json: bool) -> int:
    paths = resolve_studio_paths(ensure_dirs=True)
    db = StudioDatabase(paths.db_path)
    reg = ModelRegistry(db, paths)
    cache = StudioCacheManager(db, paths)
    resources = CoreResourceAdapter(core_url=get_core_url())
    workers = WorkerSupervisor(reg, resources, paths)
    asr = AudioTranscriber(paths, reg, cache, workers, ArtifactStore(db, paths))
    try:
        out = asr.transcribe_file(
            Path(audio_path),
            model_id=model_id,
            device=device,
            language=language,
            hotwords=hotwords,
        )
        _print_result(out, as_json=as_json)
        return 0 if out.get("ok") else 1
    except Exception as exc:
        _print_result({"ok": False, "error": str(exc)}, as_json=as_json)
        return 1
    finally:
        workers.shutdown_all()
        resources.release_all_local(unload=False)


def _cmd_tts(
    text: str,
    voice_id: str,
    emotion: str,
    rate: float,
    model_id: str,
    as_json: bool,
) -> int:
    paths = resolve_studio_paths(ensure_dirs=True)
    db = StudioDatabase(paths.db_path)
    reg = ModelRegistry(db, paths)
    cache = StudioCacheManager(db, paths)
    artifacts = ArtifactStore(db, paths)
    voices = VoiceProfileRegistry(db, paths, cache, artifacts)
    resources = CoreResourceAdapter(core_url=get_core_url())
    workers = WorkerSupervisor(reg, resources, paths)
    tts = SpeechSynthesizer(paths, reg, cache, workers, artifacts, voices)
    try:
        out = tts.synthesize(text, voice_id=voice_id, emotion=emotion, rate=rate, model_id=model_id)
        _print_result(out, as_json=as_json)
        return 0 if out.get("ok") else 1
    except Exception as exc:
        _print_result({"ok": False, "error": str(exc)}, as_json=as_json)
        return 1
    finally:
        workers.shutdown_all()
        resources.release_all_local(unload=False)


def _cmd_enhance(audio_path: str, profile: str, bypass: bool, tempo: float, as_json: bool) -> int:
    paths = resolve_studio_paths(ensure_dirs=True)
    db = StudioDatabase(paths.db_path)
    cache = StudioCacheManager(db, paths)
    artifacts = ArtifactStore(db, paths)
    resources = CoreResourceAdapter(core_url=get_core_url())
    dsp = StudioDspService(paths, cache, artifacts, resources)
    try:
        out = dsp.process_audio(
            audio_path=audio_path,
            profile=profile,
            bypass=bypass,
            params={"tempo_ratio": tempo} if abs(tempo - 1.0) >= 0.005 else {},
        )
        _print_result(out, as_json=as_json)
        return 0 if out.get("ok") else 1
    except Exception as exc:
        _print_result({"ok": False, "error": str(exc)}, as_json=as_json)
        return 1


def _cmd_diarize(
    audio_path: str,
    asr_model_id: str,
    num_speakers: int | None,
    channel_mode: str,
    speaker_pairs: list[str],
    as_json: bool,
) -> int:
    paths = resolve_studio_paths(ensure_dirs=True)
    db = StudioDatabase(paths.db_path)
    reg = ModelRegistry(db, paths)
    cache = StudioCacheManager(db, paths)
    artifacts = ArtifactStore(db, paths)
    resources = CoreResourceAdapter(core_url=get_core_url())
    workers = WorkerSupervisor(reg, resources, paths)
    asr = AudioTranscriber(paths, reg, cache, workers, artifacts)
    diar = MeetingDiarizationService(paths, db, artifacts, cache, asr, resources)
    s_map: dict[str, str] = {}
    for raw_pair in speaker_pairs:
        if "=" in raw_pair:
            k, v = raw_pair.split("=", 1)
            s_map[k.strip()] = v.strip()
    try:
        out = diar.diarize(
            audio_path=audio_path,
            asr_model_id=asr_model_id,
            num_speakers=num_speakers,
            channel_mode=channel_mode,
            speaker_map=s_map,
        )
        _print_result(out, as_json=as_json)
        return 0 if out.get("ok") else 1
    except Exception as exc:
        _print_result({"ok": False, "error": str(exc)}, as_json=as_json)
        return 1
    finally:
        workers.shutdown_all()
        resources.release_all_local(unload=False)


def _cmd_music_generate(
    prompt: str,
    duration_s: float,
    bpm: float,
    style: str,
    seed: int,
    as_json: bool,
) -> int:
    paths = resolve_studio_paths(ensure_dirs=True)
    db = StudioDatabase(paths.db_path)
    reg = ModelRegistry(db, paths)
    cache = StudioCacheManager(db, paths)
    artifacts = ArtifactStore(db, paths)
    resources = CoreResourceAdapter(core_url=get_core_url())
    workers = WorkerSupervisor(reg, resources, paths)
    dsp = StudioDspService(paths, cache, artifacts, resources)
    svc = MusicAndSfxService(paths, reg, cache, dsp, artifacts, resources, workers=workers)
    try:
        out = svc.generate_music(prompt, duration_s=duration_s, bpm=bpm, style=style, seed=seed)
        _print_result(out, as_json=as_json)
        return 0 if out.get("ok") else 1
    except Exception as exc:
        _print_result({"ok": False, "error": str(exc)}, as_json=as_json)
        return 1
    finally:
        workers.shutdown_all()
        resources.release_all_local(unload=False)


def _cmd_benchmark_run(suite: str, as_json: bool) -> int:
    if suite not in {"asr_indian_english", "tts_engines"}:
        _print_result(
            {"ok": False, "error_code": "unsupported_benchmark_suite", "suite": suite},
            as_json=as_json,
        )
        return 2
    paths = resolve_studio_paths(ensure_dirs=True)
    db = StudioDatabase(paths.db_path)
    reg = ModelRegistry(db, paths)
    cache = StudioCacheManager(db, paths)
    artifacts = ArtifactStore(db, paths)
    resources = CoreResourceAdapter(core_url=get_core_url())
    workers = WorkerSupervisor(reg, resources, paths)
    asr = AudioTranscriber(paths, reg, cache, workers, artifacts)
    voices = VoiceProfileRegistry(db, paths, cache, artifacts)
    tts = SpeechSynthesizer(paths, reg, cache, workers, artifacts, voices)
    try:
        if suite == "tts_engines":
            report = benchmark_tts_engines(paths, tts, resources)
        else:
            report = run_asr_indian_english_benchmark(paths, asr, resources, test_coresidency=True)
        _print_result(report, as_json=as_json)
        return 0 if report.get("ok") else 1
    finally:
        workers.shutdown_all()
        resources.release_all_local(unload=False)


def _cmd_models_status(as_json: bool) -> int:
    from .api_v1 import load_catalog_summary

    paths = resolve_studio_paths(ensure_dirs=False)
    hw = probe_hardware(paths)
    models = load_catalog_summary(paths)
    payload = {
        "ok": True,
        "tier": hw.tier,
        "catalog_count": len(models),
        "models_dir": str(paths.models_dir),
        "models_dir_exists": paths.models_dir.is_dir(),
    }
    _print_result(payload, as_json=as_json)
    return 0


def _cmd_job_status(job_id: str, as_json: bool) -> int:
    remote = _try_server_get(f"/api/v1/jobs/{job_id}")
    if remote is not None:
        _print_result(remote, as_json=as_json)
        return 0 if remote.get("ok") else 1
    db = StudioDatabase(resolve_studio_paths().db_path)
    mgr = StudioJobManager(db)
    job = mgr.get_job(job_id)
    if not job:
        _print_result({"ok": False, "error_code": "job_not_found", "job_id": job_id}, as_json=as_json)
        return 1
    _print_result({"ok": True, "job": job}, as_json=as_json)
    return 0


def _cmd_job_cancel(job_id: str, as_json: bool) -> int:
    remote = _try_server_post(f"/api/v1/jobs/{job_id}/cancel")
    if remote is not None:
        _print_result(remote, as_json=as_json)
        return 0 if remote.get("ok") else 1
    db = StudioDatabase(resolve_studio_paths().db_path)
    mgr = StudioJobManager(db)
    try:
        job = mgr.cancel_job(job_id)
        _print_result({"ok": True, "job": job}, as_json=as_json)
        return 0
    except Exception as exc:
        _print_result({"ok": False, "error": str(exc)}, as_json=as_json)
        return 1


def _cmd_diarize(
    audio_path: str,
    asr_model_id: str,
    num_speakers: int | None,
    channel_mode: str,
    speaker_pairs: list[str],
    as_json: bool,
) -> int:
    paths = resolve_studio_paths(ensure_dirs=True)
    db = StudioDatabase(paths.db_path)
    reg = ModelRegistry(db, paths)
    cache = StudioCacheManager(db, paths)
    artifacts = ArtifactStore(db, paths)
    resources = CoreResourceAdapter(core_url=get_core_url())
    workers = WorkerSupervisor(reg, resources, paths)
    asr = AudioTranscriber(paths, reg, cache, workers, artifacts)
    diar = MeetingDiarizationService(paths, db, artifacts, cache, asr, resources)
    s_map: dict[str, str] = {}
    for raw_pair in speaker_pairs:
        if "=" in raw_pair:
            k, v = raw_pair.split("=", 1)
            s_map[k.strip()] = v.strip()
    try:
        out = diar.diarize(
            audio_path=audio_path,
            asr_model_id=asr_model_id,
            num_speakers=num_speakers,
            channel_mode=channel_mode,
            speaker_map=s_map,
        )
        _print_result(out, as_json=as_json)
        return 0 if out.get("ok") else 1
    except Exception as exc:
        _print_result({"ok": False, "error": str(exc)}, as_json=as_json)
        return 1
    finally:
        workers.shutdown_all()
        resources.release_all_local(unload=False)


def _cmd_artifacts_inspect(artifact_id: str, as_json: bool) -> int:
    remote = _try_server_get(f"/api/v1/artifacts/{artifact_id}")
    if remote is not None:
        _print_result(remote, as_json=as_json)
        return 0 if remote.get("ok") else 1
    paths = resolve_studio_paths()
    store = ArtifactStore(StudioDatabase(paths.db_path), paths)
    art = store.get_artifact(artifact_id)
    if not art:
        _print_result({"ok": False, "error_code": "artifact_not_found", "artifact_id": artifact_id}, as_json=as_json)
        return 1
    _print_result({"ok": True, "artifact": art}, as_json=as_json)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="audio-studio", description="Adaptive Local AI Audio Studio CLI")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect runtime, hardware, storage, and Core broker health")
    p_doc.add_argument("--json", action="store_true", dest="json_flag")

    p_hw = sub.add_parser("hardware", help="Inspect measured host RAM/VRAM/disk/tier")
    p_hw.add_argument("--json", action="store_true", dest="json_flag")

    p_models = sub.add_parser("models", help="Inspect or manage audio models")
    models_sub = p_models.add_subparsers(dest="models_cmd", required=True)
    for m_cmd in ("list", "status", "recommend"):
        pm = models_sub.add_parser(m_cmd)
        pm.add_argument("--json", action="store_true", dest="json_flag")
    pm_inst = models_sub.add_parser("install")
    pm_inst.add_argument("model_id")
    pm_inst.add_argument("--source", default="")
    pm_inst.add_argument("--json", action="store_true", dest="json_flag")
    pm_un = models_sub.add_parser("unload")
    pm_un.add_argument("model_id")
    pm_un.add_argument("--json", action="store_true", dest="json_flag")
    pm_sw = models_sub.add_parser("swap")
    pm_sw.add_argument("capability")
    pm_sw.add_argument("model_id")
    pm_sw.add_argument("--device", default="auto")
    pm_sw.add_argument("--no-load", action="store_true")
    pm_sw.add_argument("--json", action="store_true", dest="json_flag")

    p_caps = sub.add_parser("capabilities", help="Inspect abstract capabilities and active model bindings")
    p_caps.add_argument("--resolve", default="")
    p_caps.add_argument("--json", action="store_true", dest="json_flag")

    p_prof = sub.add_parser("profiles", help="Inspect or switch model configuration profiles")
    prof_sub = p_prof.add_subparsers(dest="prof_cmd", required=True)
    pp_ls = prof_sub.add_parser("list")
    pp_ls.add_argument("--json", action="store_true", dest="json_flag")
    pp_sel = prof_sub.add_parser("select")
    pp_sel.add_argument("profile")
    pp_sel.add_argument("--json", action="store_true", dest="json_flag")

    p_cache = sub.add_parser("cache", help="Inspect or clear Audio Studio LRU caches")
    cache_sub = p_cache.add_subparsers(dest="cache_cmd", required=True)
    pc_st = cache_sub.add_parser("stats")
    pc_st.add_argument("--json", action="store_true", dest="json_flag")
    pc_cl = cache_sub.add_parser("clear")
    pc_cl.add_argument("--namespace", default=None)
    pc_cl.add_argument("--include-pinned", action="store_true")
    pc_cl.add_argument("--json", action="store_true", dest="json_flag")

    p_serve = sub.add_parser("serve", help="Run headless HTTP/WebSocket backend")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--log-level", default="info")

    p_mcp = sub.add_parser("mcp", help="Run MCP server")
    mcp_sub = p_mcp.add_subparsers(dest="mcp_cmd", required=True)
    pmcp_s = mcp_sub.add_parser("serve")
    pmcp_s.add_argument("--json", action="store_true", dest="json_flag")

    p_job = sub.add_parser("job", help="Inspect or cancel studio jobs")
    job_sub = p_job.add_subparsers(dest="job_cmd", required=True)
    pj_st = job_sub.add_parser("status")
    pj_st.add_argument("job_id")
    pj_st.add_argument("--json", action="store_true", dest="json_flag")
    pj_ca = job_sub.add_parser("cancel")
    pj_ca.add_argument("job_id")
    pj_ca.add_argument("--json", action="store_true", dest="json_flag")

    p_art = sub.add_parser("artifacts", help="Inspect studio artifacts")
    art_sub = p_art.add_subparsers(dest="art_cmd", required=True)
    pa_ins = art_sub.add_parser("inspect")
    pa_ins.add_argument("artifact_id")
    pa_ins.add_argument("--json", action="store_true", dest="json_flag")

    p_tr = sub.add_parser("transcribe", help="Transcribe audio or video file with VAD and ASR")
    p_tr.add_argument("--audio", required=True)
    p_tr.add_argument("--model", default="auto")
    p_tr.add_argument("--device", default="auto")
    p_tr.add_argument("--language", default="")
    p_tr.add_argument("--hotwords", default="")
    p_tr.add_argument("--json", action="store_true", dest="json_flag")

    p_tts = sub.add_parser("tts", help="Synthesize speech using managed voice profiles and prosody plans")
    p_tts.add_argument("--text", required=True)
    p_tts.add_argument("--voice", default="jarvis_warm_en")
    p_tts.add_argument("--emotion", default="auto")
    p_tts.add_argument("--rate", type=float, default=1.0)
    p_tts.add_argument("--model", default="")
    p_tts.add_argument("--json", action="store_true", dest="json_flag")

    p_enh = sub.add_parser("enhance", help="Apply non-destructive float32 DSP mastering")
    p_enh.add_argument("--audio", required=True)
    p_enh.add_argument("--profile", default="narration")
    p_enh.add_argument("--bypass", action="store_true")
    p_enh.add_argument("--tempo", type=float, default=1.0)
    p_enh.add_argument("--json", action="store_true", dest="json_flag")

    p_diar = sub.add_parser("diarize", help="Run multi-speaker meeting diarization and exports")
    p_diar.add_argument("--audio", required=True)
    p_diar.add_argument("--model", default="auto")
    p_diar.add_argument("--num-speakers", type=int, default=None)
    p_diar.add_argument("--channel-mode", default="auto", choices=["auto", "stereo", "mono"])
    p_diar.add_argument("--map", action="append", default=[], help="Speaker rename e.g. 'Speaker 1=Anurag'")
    p_diar.add_argument("--json", action="store_true", dest="json_flag")

    p_music = sub.add_parser("music", help="Music generation commands")
    music_sub = p_music.add_subparsers(dest="music_cmd", required=True)
    pm_gen = music_sub.add_parser("generate")
    pm_gen.add_argument("--prompt", default="Warm ambient lo-fi synth pad")
    pm_gen.add_argument("--duration", type=float, default=4.0)
    pm_gen.add_argument("--bpm", type=float, default=96.0)
    pm_gen.add_argument("--style", default="ambient")
    pm_gen.add_argument("--seed", type=int, default=123)
    pm_gen.add_argument("--json", action="store_true", dest="json_flag")

    p_bench = sub.add_parser("benchmark", help="Run evaluation benchmark suites")
    bench_sub = p_bench.add_subparsers(dest="bench_cmd", required=True)
    pb_run = bench_sub.add_parser("run")
    pb_run.add_argument("suite")
    pb_run.add_argument("--json", action="store_true", dest="json_flag")

    p_dev = sub.add_parser("devices", help="Inspect and test Windows audio input/output/loopback devices")
    dev_sub = p_dev.add_subparsers(dest="dev_cmd", required=True)
    pdl = dev_sub.add_parser("list")
    pdl.add_argument("--json", action="store_true", dest="json_flag")
    pdm = dev_sub.add_parser("mic-test")
    pdm.add_argument("--device-index", type=int, default=None)
    pdm.add_argument("--duration", type=float, default=0.8)
    pdm.add_argument("--json", action="store_true", dest="json_flag")
    pdp = dev_sub.add_parser("playback-test")
    pdp.add_argument("--device-index", type=int, default=None)
    pdp.add_argument("--duration", type=float, default=0.25)
    pdp.add_argument("--json", action="store_true", dest="json_flag")
    pdw = dev_sub.add_parser("loopback-test")
    pdw.add_argument("--wav", required=True)
    pdw.add_argument("--json", action="store_true", dest="json_flag")
    pda = dev_sub.add_parser("acoustic-test")
    pda.add_argument("--wav", required=True)
    pda.add_argument("--expected-text", default="")
    pda.add_argument("--mic-device-index", type=int, default=None)
    pda.add_argument("--output-device-index", type=int, default=None)
    pda.add_argument("--amplitude-scale", type=float, default=0.22)
    pda.add_argument("--asr-model", default="auto")
    pda.add_argument("--json", action="store_true", dest="json_flag")

    p_pipe = sub.add_parser("pipelines", help="List, plan, and run first-class DAG audio pipelines")
    pipe_sub = p_pipe.add_subparsers(dest="pipe_cmd", required=True)
    ppl = pipe_sub.add_parser("list")
    ppl.add_argument("--templates-only", action="store_true")
    ppl.add_argument("--json", action="store_true", dest="json_flag")
    ppp = pipe_sub.add_parser("plan")
    ppp.add_argument("--id", required=True)
    ppp.add_argument("--json", action="store_true", dest="json_flag")
    ppr = pipe_sub.add_parser("run")
    ppr.add_argument("--id", required=True)
    ppr.add_argument("--input-json", default="{}")
    ppr.add_argument("--json", action="store_true", dest="json_flag")

    p_brain = sub.add_parser("brain", help="Master Brain decoupled capability contract CLI")
    br_sub = p_brain.add_subparsers(dest="brain_cmd", required=True)
    pbc = br_sub.add_parser("contract")
    pbc.add_argument("--json", action="store_true", dest="json_flag")
    pbi = br_sub.add_parser("invoke")
    pbi.add_argument("--capability", required=True)
    pbi.add_argument("--input-json", default="{}")
    pbi.add_argument("--parameters-json", default="{}")
    pbi.add_argument("--model-id", default="")
    pbi.add_argument("--device", default="auto")
    pbi.add_argument("--execution-mode", default="sync")
    pbi.add_argument("--json", action="store_true", dest="json_flag")

    p_nodes = sub.add_parser("nodes", help="Distributed worker node registry commands")
    n_sub = p_nodes.add_subparsers(dest="nodes_cmd", required=True)
    pnl = n_sub.add_parser("list")
    pnl.add_argument("--json", action="store_true", dest="json_flag")
    pnr = n_sub.add_parser("register")
    pnr.add_argument("--id", required=True)
    pnr.add_argument("--url", required=True)
    pnr.add_argument("--caps", default="asr,tts,speech_enhancement")
    pnr.add_argument("--json", action="store_true", dest="json_flag")
    pnv = n_sub.add_parser("revoke")
    pnv.add_argument("--id", required=True)
    pnv.add_argument("--json", action="store_true", dest="json_flag")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(getattr(args, "json", False) or getattr(args, "json_flag", False))

    if args.command == "doctor":
        return _cmd_doctor(as_json)
    if args.command == "hardware":
        return _cmd_hardware(as_json)
    if args.command == "models":
        if args.models_cmd == "list":
            return _cmd_models_list(as_json)
        if args.models_cmd == "status":
            return _cmd_models_status(as_json)
        if args.models_cmd == "recommend":
            return _cmd_models_recommend(as_json)
        if args.models_cmd == "install":
            return _cmd_models_install(args.model_id, args.source, as_json)
        if args.models_cmd == "unload":
            return _cmd_models_unload(args.model_id, as_json)
        if args.models_cmd == "swap":
            paths = resolve_studio_paths(ensure_dirs=True)
            db = StudioDatabase(paths.db_path)
            reg = ModelRegistry(db, paths)
            res_core = create_resource_manager(core_url=get_core_url())
            workers = WorkerSupervisor(reg, res_core, paths) if not args.no_load else None
            try:
                out = reg.swap_capability_model(
                    args.capability,
                    args.model_id,
                    worker_supervisor=workers,
                    device=args.device,
                    test_load=not bool(args.no_load),
                )
                _print_result(out, as_json=as_json)
                return 0
            except Exception as exc:
                _print_result({"ok": False, "error": str(exc)}, as_json=as_json)
                return 1
            finally:
                if workers is not None:
                    workers.shutdown_all()
        _print_result(
            {"ok": False, "error_code": "not_implemented_in_phase", "command": f"models {args.models_cmd}"},
            as_json=as_json,
        )
        return 2
    if args.command == "capabilities":
        paths = resolve_studio_paths(ensure_dirs=True)
        reg = ModelRegistry(StudioDatabase(paths.db_path), paths)
        if args.resolve:
            _print_result(reg.resolve_capability(args.resolve), as_json=as_json)
        else:
            from .capabilities import SUPPORTED_CAPABILITIES, probe_available_runtime_backends

            _print_result(
                {
                    "ok": True,
                    "capabilities": list(SUPPORTED_CAPABILITIES),
                    "runtime_backends": probe_available_runtime_backends(),
                    "active_selections": reg.get_active_selections(),
                },
                as_json=as_json,
            )
        return 0
    if args.command == "profiles":
        paths = resolve_studio_paths(ensure_dirs=True)
        reg = ModelRegistry(StudioDatabase(paths.db_path), paths)
        if args.prof_cmd == "select":
            _print_result(reg.set_configuration_profile(args.profile), as_json=as_json)
        else:
            _print_result(reg.get_configuration_profile(), as_json=as_json)
        return 0
    if args.command == "cache":
        if args.cache_cmd == "stats":
            return _cmd_cache_stats(as_json)
        return _cmd_cache_clear(args.namespace, bool(args.include_pinned), as_json)
    if args.command == "serve":
        return serve_headless(host=args.host, port=args.port, log_level=args.log_level)
    if args.command == "job":
        if args.job_cmd == "status":
            return _cmd_job_status(args.job_id, as_json)
        return _cmd_job_cancel(args.job_id, as_json)
    if args.command == "artifacts":
        return _cmd_artifacts_inspect(args.artifact_id, as_json)
    if args.command == "transcribe":
        return _cmd_transcribe(args.audio, args.model, args.device, args.language, args.hotwords, as_json)
    if args.command == "tts":
        return _cmd_tts(args.text, args.voice, args.emotion, args.rate, args.model, as_json)
    if args.command == "enhance":
        return _cmd_enhance(args.audio, args.profile, bool(args.bypass), float(args.tempo), as_json)
    if args.command == "diarize":
        return _cmd_diarize(
            args.audio,
            args.model,
            args.num_speakers,
            args.channel_mode,
            list(args.map or []),
            as_json,
        )
    if args.command == "music":
        return _cmd_music_generate(
            args.prompt,
            float(args.duration),
            float(args.bpm),
            args.style,
            int(args.seed),
            as_json,
        )
    if args.command == "benchmark":
        return _cmd_benchmark_run(args.suite, as_json)
    if args.command == "devices":
        try:
            if args.dev_cmd == "list":
                res = enumerate_audio_devices()
            elif args.dev_cmd == "mic-test":
                paths = resolve_studio_paths(ensure_dirs=False)
                silero = paths.models_dir / "studio_silero-vad-v5" / "silero_vad_v5.onnx"
                res = record_mic_diagnostic(
                    device_index=args.device_index,
                    duration_s=float(args.duration),
                    silero_onnx_path=silero if silero.is_file() else None,
                )
            elif args.dev_cmd == "playback-test":
                res = playback_diagnostic(device_index=args.device_index, duration_s=float(args.duration))
            elif args.dev_cmd == "acoustic-test":
                paths = resolve_studio_paths(ensure_dirs=True)
                silero = paths.models_dir / "studio_silero-vad-v5" / "silero_vad_v5.onnx"
                db = StudioDatabase(paths.db_path)
                reg = ModelRegistry(db, paths)
                cache = StudioCacheManager(db, paths)
                res_mgr = create_resource_manager(core_url=get_core_url())
                workers = WorkerSupervisor(reg, res_mgr, paths)
                art = ArtifactStore(db, paths)
                asr_svc = AudioTranscriber(paths, reg, cache, workers, art)
                try:
                    res = acoustic_mic_validation(
                        Path(args.wav),
                        expected_text=args.expected_text,
                        mic_device_index=args.mic_device_index,
                        output_device_index=args.output_device_index,
                        amplitude_scale=float(args.amplitude_scale),
                        silero_onnx_path=silero if silero.is_file() else None,
                        asr_service=asr_svc,
                        asr_model_id=args.asr_model,
                    )
                finally:
                    workers.shutdown_all()
                    res_mgr.release_all_local(unload=False)
            else:
                res = loopback_validation(Path(args.wav))
            _print_result(res, as_json=as_json)
            return 0 if res.get("ok", True) else 1
        except Exception as exc:
            _print_result({"ok": False, "error": str(exc)}, as_json=as_json)
            return 1
    if args.command == "pipelines":
        from .pipeline_engine import PipelineEngine

        paths = resolve_studio_paths(ensure_dirs=True)
        db = StudioDatabase(paths.db_path)
        reg = ModelRegistry(db, paths)
        cache = StudioCacheManager(db, paths)
        res_core = create_resource_manager(core_url=get_core_url())
        workers = WorkerSupervisor(reg, res_core, paths)
        art = ArtifactStore(db, paths)
        asr_s = AudioTranscriber(paths, reg, cache, workers, art)
        voices = VoiceProfileRegistry(db, paths, cache, art)
        tts_s = SpeechSynthesizer(paths, reg, cache, workers, art, voices)
        dsp_s = StudioDspService(paths, cache, art, res_core)
        eng = PipelineEngine(db, reg, asr_service=asr_s, tts_service=tts_s, dsp_service=dsp_s)
        try:
            if args.pipe_cmd == "list":
                items = eng.list_pipelines(templates_only=bool(args.templates_only))
                _print_result({"ok": True, "count": len(items), "pipelines": items}, as_json=as_json)
                return 0
            if args.pipe_cmd == "plan":
                pl = eng.plan_pipeline(args.id)
                _print_result({"ok": True, "plan": pl.to_dict()}, as_json=as_json)
                return 0
            in_dict = json.loads(args.input_json or "{}")
            out_run = eng.execute_pipeline(args.id, inputs=in_dict)
            _print_result(out_run, as_json=as_json)
            return 0 if out_run["status"] == "COMPLETED" else 1
        except Exception as exc:
            _print_result({"ok": False, "error": str(exc)}, as_json=as_json)
            return 1
        finally:
            workers.shutdown_all()
            res_core.release_all_local(unload=False)
    if args.command == "brain":
        from .api_v1 import StudioRuntime

        rt = StudioRuntime(resolve_studio_paths(ensure_dirs=True))
        try:
            if args.brain_cmd == "contract":
                _print_result(export_brain_contract(rt), as_json=as_json)
                return 0
            req = BrainInvokeRequestV1(
                capability=args.capability,
                input_data=json.loads(args.input_json or "{}"),
                parameters=json.loads(args.parameters_json or "{}"),
                model_id=args.model_id,
                device=args.device,
                execution_mode=args.execution_mode,
            )
            _print_result(invoke_brain_capability(rt, req).to_dict(), as_json=as_json)
            return 0
        except Exception as exc:
            _print_result({"ok": False, "error": str(exc)}, as_json=as_json)
            return 1
        finally:
            rt.workers.shutdown_all()
            rt.resources.release_all_local(unload=False)
    if args.command == "nodes":
        from .api_v1 import StudioRuntime
        from .distributed import local_node_advertisement

        rt = StudioRuntime(resolve_studio_paths(ensure_dirs=True))
        try:
            if args.nodes_cmd == "list":
                _print_result(
                    {
                        "ok": True,
                        "nodes": rt.node_registry.list_nodes(),
                        "local_node": local_node_advertisement(rt.paths, rt.registry),
                    },
                    as_json=as_json,
                )
                return 0
            if args.nodes_cmd == "register":
                adv = rt.node_registry.register(
                    {
                        "node_id": args.id,
                        "endpoint_url": args.url,
                        "supported_capabilities": [c.strip() for c in str(args.caps).split(",") if c.strip()],
                    }
                )
                _print_result({"ok": True, "node": adv.to_dict()}, as_json=as_json)
                return 0
            _print_result(rt.node_registry.revoke(args.id), as_json=as_json)
            return 0
        finally:
            rt.workers.shutdown_all()
            rt.resources.release_all_local(unload=False)

    _print_result(
        {"ok": False, "error_code": "not_implemented_in_phase", "command": args.command},
        as_json=as_json,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
