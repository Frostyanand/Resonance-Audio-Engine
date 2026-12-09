"""Post-certification comprehensive real-hardware & simulated-matrix benchmark runner."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

_MODULE_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _MODULE_ROOT / "backend"
_JARVIS_ROOT = _MODULE_ROOT.parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from studio.api_v1 import StudioRuntime, reset_studio_runtime  # noqa: E402
from studio.diarization import evaluate_diarization  # noqa: E402
from studio.dsp import compute_enhancement_metrics  # noqa: E402
from studio.hardware import HardwareSnapshot, classify_hardware_profile, classify_hardware_tier, probe_hardware  # noqa: E402
from studio.paths import resolve_studio_paths  # noqa: E402
from studio.recommender import recommend_models_for_hardware  # noqa: E402


def _sim_matrix(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases = [
        ("Entry CPU 8GB", 8192, 3500, 0, 0, False, 2, 0, 1, {"cpu": True, "onnx_cpu": True}),
        ("Low 12GB + 2GB", 12288, 6000, 2048, 1800, False, 4, 1, 1, {"cpu": True, "onnx_cpu": True}),
        ("Mid CPU Workstation 24GB", 24576, 16000, 0, 0, False, 8, 0, 1, {"cpu": True, "onnx_cpu": True}),
        ("Mid RTX4050 6GB (Active Host)", 16104, 4800, 6141, 4500, True, 8, 1, 1, {"cpu": True, "cuda": True, "onnx_cpu": True}),
        ("Mid AMD/DML 8GB", 16384, 10000, 8192, 7200, False, 6, 1, 1, {"cpu": True, "onnx_cpu": True, "onnx_dml": True}),
        ("High 32GB + 12GB", 32768, 22000, 12288, 11000, True, 12, 1, 1, {"cpu": True, "cuda": True, "onnx_cpu": True}),
        ("Enthusiast 64GB + 24GB", 65536, 50000, 24576, 22000, True, 16, 1, 1, {"cpu": True, "cuda": True, "onnx_cpu": True}),
        ("Workstation 128GB + 2xGPU", 131072, 100000, 49152, 45000, True, 32, 2, 1, {"cpu": True, "cuda": True, "onnx_cpu": True}),
        ("Distributed 3-Node Cluster", 16384, 9000, 6141, 5000, True, 8, 1, 3, {"cpu": True, "cuda": True, "onnx_cpu": True}),
    ]
    out: list[dict[str, Any]] = []
    for name, ram_t, ram_f, vram_t, vram_f, cuda_ok, phys_c, gpus_n, nodes_n, backends in cases:
        prof, reason = classify_hardware_profile(
            total_ram_mb=ram_t,
            free_ram_mb=ram_f,
            total_vram_mb=vram_t,
            free_vram_mb=vram_f,
            physical_cores=phys_c,
            gpu_count=gpus_n,
            distributed_nodes=nodes_n,
        )
        tier, policy = classify_hardware_tier(total_ram_mb=ram_t, total_vram_mb=vram_t, nvidia_gpu_found=cuda_ok)
        snap = HardwareSnapshot(
            os="Simulated",
            arch="AMD64",
            cpu_count=phys_c * 2,
            physical_cores=phys_c,
            total_ram_mb=ram_t,
            free_ram_mb=ram_f,
            total_pagefile_mb=ram_t,
            free_pagefile_mb=ram_f,
            usable_ram_budget_mb=max(2048, ram_f),
            disk_free_gb=250.0,
            disk_total_gb=1000.0,
            models_disk_free_gb=250.0,
            nvidia_gpu_found=cuda_ok,
            gpu_vendor="nvidia" if cuda_ok else "none",
            gpu_name=name if cuda_ok else "None",
            driver_version="621.47" if cuda_ok else "none",
            cuda_available=cuda_ok,
            total_vram_mb=vram_t,
            free_vram_mb=vram_f,
            compute_processes=[],
            available_backends=backends,
            tier=tier,
            tier_policy=policy,
            hardware_profile=prof,
            hardware_profile_reason=reason,
            core_broker_online=False,
            core_active_leases=0,
        )
        rec = recommend_models_for_hardware(models, snap, priority="balanced")
        asr_rec = rec["recommendations"].get("asr", {})
        tts_rec = rec["recommendations"].get("tts", {})
        out.append(
            {
                "host_case": name,
                "classified_profile": prof,
                "tier": tier,
                "asr_primary": (asr_rec.get("primary") or {}).get("model_id"),
                "asr_reason": asr_rec.get("reason", ""),
                "asr_basis": asr_rec.get("recommendation_basis", "compatibility_based"),
                "asr_dimensions": asr_rec.get("dimensions", {}),
                "tts_primary": (tts_rec.get("primary") or {}).get("model_id"),
                "tts_reason": tts_rec.get("reason", ""),
                "tts_basis": tts_rec.get("recommendation_basis", "compatibility_based"),
                "tts_dimensions": tts_rec.get("dimensions", {}),
                "music_feasible": bool(rec["recommendations"].get("music", {}).get("primary")),
                "music_reason": rec["recommendations"].get("music", {}).get("reason", ""),
                "est_download_gb": rec["estimated_recommended_download_gb"],
            }
        )
    return out


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(k, None)

    out_path = _JARVIS_ROOT / "workspaces" / "audio-engine" / "reports" / "post-certification" / "POST_CERT_BENCHMARKS.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nptel_wav = _JARVIS_ROOT / "workspaces" / "audio-engine" / "test_corpus" / "indian_english" / "nptel_000.wav"
    nptel2_wav = _JARVIS_ROOT / "workspaces" / "audio-engine" / "test_corpus" / "indian_english" / "nptel_001.wav"
    nptel3_wav = _JARVIS_ROOT / "workspaces" / "audio-engine" / "test_corpus" / "indian_english" / "nptel_002.wav"

    with tempfile.TemporaryDirectory(prefix="post_cert_bench_") as tmp:
        os.environ["OMNIVOICE_DATA_DIR"] = tmp
        reset_studio_runtime()
        rt = StudioRuntime(resolve_studio_paths(ensure_dirs=True))
        try:
            hw = probe_hardware(rt.paths).to_dict()
            matrix = _sim_matrix(rt.registry.list_models())

            # 1. GTCRN Raw vs Clean vs Mastered Enhancement Benchmark (multi-noise, multi-SNR, multi-speaker)
            clean_pcm, sr = sf.read(str(nptel_wav), dtype="float32")
            if clean_pcm.ndim > 1:
                clean_pcm = clean_pcm[:, 0]
            clean_pcm = clean_pcm[: min(len(clean_pcm), sr * 5)]
            clean_path = Path(tmp) / "clean.wav"
            sf.write(str(clean_path), clean_pcm, sr, subtype="FLOAT")

            clean2_pcm, sr2 = sf.read(str(nptel2_wav), dtype="float32")
            if clean2_pcm.ndim > 1:
                clean2_pcm = clean2_pcm[:, 0]
            clean2_pcm = clean2_pcm[: min(len(clean2_pcm), sr2 * 5)]

            def _make_noise(kind: str, length: int, rng_obj: np.random.Generator) -> np.ndarray:
                w = rng_obj.standard_normal(length).astype(np.float32)
                if kind == "pink":
                    # Simple 1/f spectral shaping
                    spec = np.fft.rfft(w)
                    freqs = np.fft.rfftfreq(length, d=1.0 / sr)
                    freqs[0] = 1.0
                    shaped = spec / np.sqrt(freqs)
                    return np.fft.irfft(shaped, n=length).astype(np.float32)
                if kind == "fan_hum":
                    t = np.arange(length, dtype=np.float32) / float(sr)
                    return (0.5 * np.sin(2 * np.pi * 120.0 * t) + 0.35 * np.sin(2 * np.pi * 240.0 * t) + 0.25 * w).astype(np.float32)
                if kind == "keyboard_clicks":
                    sig = 0.15 * w
                    for pos in range(800, length - 200, max(1200, length // 14)):
                        sig[pos : pos + 120] += (rng_obj.standard_normal(120).astype(np.float32) * 2.5)
                    return sig.astype(np.float32)
                if kind == "babble_speech":
                    b = np.resize(clean2_pcm, length).astype(np.float32)
                    return (0.85 * b + 0.15 * w).astype(np.float32)
                return w

            rng = np.random.default_rng(7)
            gtcrn_results: list[dict[str, Any]] = []
            for noise_kind in ("white", "pink", "fan_hum", "keyboard_clicks", "babble_speech"):
                for snr_db in (5.0, 10.0):
                    noise = _make_noise(noise_kind, len(clean_pcm), rng)
                    sig_rms = float(np.sqrt(np.mean(clean_pcm**2) + 1e-12))
                    noise = noise * (sig_rms / (10.0 ** (snr_db / 20.0)) / float(np.sqrt(np.mean(noise**2) + 1e-12)))
                    noisy_path = Path(tmp) / f"noisy_{noise_kind}_{int(snr_db)}db.wav"
                    sf.write(str(noisy_path), np.clip(clean_pcm + noise, -0.99, 0.99), sr, subtype="FLOAT")
                    raw_res = rt.dsp.process_audio(audio_path=str(noisy_path), profile="denoise_raw")
                    vcl_res = rt.dsp.process_audio(audio_path=str(noisy_path), profile="meeting")
                    mas_res = rt.dsp.process_audio(audio_path=str(noisy_path), profile="conversation")
                    raw_pcm, _ = sf.read(str(raw_res["raw_denoised_path"]), dtype="float32")
                    vcl_pcm, _ = sf.read(str(vcl_res["output_path"]), dtype="float32")
                    mas_pcm, _ = sf.read(str(mas_res["output_path"]), dtype="float32")
                    noisy_pcm, _ = sf.read(str(noisy_path), dtype="float32")
                    m_raw = compute_enhancement_metrics(clean_pcm, noisy_pcm, raw_pcm, sr)
                    m_vcl = compute_enhancement_metrics(clean_pcm, noisy_pcm, vcl_pcm, sr)
                    m_mas = compute_enhancement_metrics(clean_pcm, noisy_pcm, mas_pcm, sr)
                    gtcrn_results.append(
                        {
                            "noise_type": noise_kind,
                            "input_snr_db": snr_db,
                            "raw_denoise": m_raw,
                            "gtcrn_plus_hpf": m_vcl,
                            "mastered": m_mas,
                        }
                    )

            # 2. Diarization Benchmark on 3-speaker Indian English Mix (0.25s close-gap) + Multi-Scenario Suite
            mix_parts: list[np.ndarray] = []
            ref_turns: list[tuple[float, float, str]] = []
            cur = 0.0
            for idx, wp in enumerate((nptel_wav, nptel2_wav, nptel3_wav)):
                seg, seg_sr = sf.read(str(wp), dtype="float32")
                if seg.ndim > 1:
                    seg = seg[:, 0]
                seg = seg[: min(len(seg), seg_sr * 3)]
                dur = len(seg) / float(seg_sr)
                mix_parts.append(seg)
                mix_parts.append(np.zeros(int(seg_sr * 0.25), dtype=np.float32))
                ref_turns.append((round(cur, 3), round(cur + dur, 3), f"Ref_{idx+1}"))
                cur += dur + 0.25
            mix_wav = Path(tmp) / "diar_3spk.wav"
            sf.write(str(mix_wav), np.concatenate(mix_parts), sr, subtype="PCM_16")
            d_neural = rt.diarization.diarize(audio_path=str(mix_wav), diarization_backend="sherpa_pyannote_neural")
            d_cluster = rt.diarization.diarize(audio_path=str(mix_wav), diarization_backend="acoustic_cluster")
            eval_neural = evaluate_diarization(ref_turns, d_neural["turns"])
            eval_cluster = evaluate_diarization(ref_turns, d_cluster["turns"])

            # Controlled 2-speaker & 4-speaker scenarios comparing neural vs acoustic
            nptel4_wav = _JARVIS_ROOT / "workspaces" / "audio-engine" / "test_corpus" / "indian_english" / "nptel_004.wav"
            diar_scenarios: dict[str, Any] = {"close_gap_3spk_0_25s": {"neural": eval_neural, "acoustic": eval_cluster}}
            for sc_name, sc_files, sc_gap in (
                ("long_turns_2spk", (nptel_wav, nptel2_wav), 0.5),
                ("four_speakers_indian_en", (nptel_wav, nptel2_wav, nptel3_wav, nptel4_wav), 0.35),
            ):
                sc_parts: list[np.ndarray] = []
                sc_refs: list[tuple[float, float, str]] = []
                sc_cur = 0.0
                for idx_s, wp_s in enumerate(sc_files):
                    seg_s, sr_s = sf.read(str(wp_s), dtype="float32")
                    if seg_s.ndim > 1:
                        seg_s = seg_s[:, 0]
                    seg_s = seg_s[: min(len(seg_s), sr_s * 3)]
                    d_s = len(seg_s) / float(sr_s)
                    sc_parts.append(seg_s)
                    sc_parts.append(np.zeros(int(sr_s * sc_gap), dtype=np.float32))
                    sc_refs.append((round(sc_cur, 3), round(sc_cur + d_s, 3), f"Ref_{idx_s+1}"))
                    sc_cur += d_s + sc_gap
                sc_wav = Path(tmp) / f"diar_{sc_name}.wav"
                sf.write(str(sc_wav), np.concatenate(sc_parts), sr, subtype="PCM_16")
                dn_s = rt.diarization.diarize(audio_path=str(sc_wav), diarization_backend="sherpa_pyannote_neural")
                da_s = rt.diarization.diarize(audio_path=str(sc_wav), diarization_backend="acoustic_cluster")
                diar_scenarios[sc_name] = {
                    "neural": evaluate_diarization(sc_refs, dn_s["turns"]),
                    "acoustic": evaluate_diarization(sc_refs, da_s["turns"]),
                }

            # 3. Portable DAG Pipeline End-to-End Timing & Execution
            p_res = rt.pipelines.execute_pipeline(
                "tpl_enhance_transcription",
                inputs={"audio_path": str(clean_path), "language": "en"},
            )

            report = {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "live_host_hardware": hw,
                "simulated_9host_profile_matrix": matrix,
                "gtcrn_enhancement_raw_vs_mastered": gtcrn_results,
                "diarization_3spk_benchmark": {
                    "neural_wespeaker": {
                        "detected_speakers": eval_neural.get("hyp_speaker_count"),
                        "eval": eval_neural,
                        "latency_ms": d_neural.get("latency_ms"),
                    },
                    "acoustic_cluster": {
                        "detected_speakers": eval_cluster.get("hyp_speaker_count"),
                        "eval": eval_cluster,
                        "latency_ms": d_cluster.get("latency_ms"),
                    },
                },
                "diarization_controlled_scenarios": diar_scenarios,
                "dag_enhance_transcribe_pipeline": {
                    "status": p_res["status"],
                    "run_id": p_res["run_id"],
                    "stage_states": p_res["stage_states"],
                    "transcript": (p_res["outputs"].get("transcribe") or {}).get("text", ""),
                },
            }
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"Wrote {out_path}")
            return 0
        finally:
            rt.conversations.stop_all()
            rt.workers.shutdown_all()
            rt.jobs.shutdown_pool(wait=True)
            rt.resources.release_all_local(unload=False)


if __name__ == "__main__":
    raise SystemExit(main())
