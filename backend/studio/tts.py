"""Expressive TTS orchestrator with delivery plans, conditioning cache, boundary stitching, and soak testing."""

from __future__ import annotations

import base64
import io
import math
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .artifacts import ArtifactStore
from .cache import StudioCacheManager
from .errors import StudioError
from .model_registry import ModelRegistry
from .paths import StudioPaths
from .prosody import (
    DeliveryPlan,
    build_delivery_plan,
    map_segment_for_adapter,
    parse_delivery_plan,
)
from .resource_adapter import ResourceManager
from .vad import _find_ffmpeg_exe
from .voice_profiles import VoiceProfileRegistry
from .worker_supervisor import WorkerSupervisor

TARGET_TTS_SAMPLE_RATE = 24000


def _decode_wav_b64(wav_b64: str) -> tuple[np.ndarray, int]:
    raw = base64.b64decode(wav_b64)
    samples, sr = sf.read(io.BytesIO(raw), dtype="float32")
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32)
    return arr, int(sr)


def stitch_audio_segments(
    chunks: list[tuple[np.ndarray, int, int]],
    *,
    target_sr: int = TARGET_TTS_SAMPLE_RATE,
    fade_ms: float = 12.0,
) -> np.ndarray:
    """Stitch clause waveforms with cosine edge ramps and calibrated silence gaps (`chunks` = (pcm, sr, pause_after_ms))."""
    if not chunks:
        return np.zeros(0, dtype=np.float32)

    pieces: list[np.ndarray] = []
    fade_samples = max(1, int(round((fade_ms / 1000.0) * target_sr)))

    for idx, (pcm, sr, pause_ms) in enumerate(chunks):
        arr = np.asarray(pcm, dtype=np.float32)
        if sr != target_sr and len(arr) > 0:
            g = math.gcd(int(sr), target_sr)
            arr = resample_poly(arr, target_sr // g, int(sr) // g).astype(np.float32)

        if len(arr) > 2 * fade_samples:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_samples, dtype=np.float32)))
            arr = arr.copy()
            arr[:fade_samples] *= ramp
            arr[-fade_samples:] *= ramp[::-1]

        pieces.append(arr)
        if pause_ms > 0 and idx < len(chunks) - 1:
            gap_n = int(round((max(0, pause_ms) / 1000.0) * target_sr))
            if gap_n > 0:
                pieces.append(np.zeros(gap_n, dtype=np.float32))

    merged = np.concatenate(pieces).astype(np.float32) if pieces else np.zeros(0, dtype=np.float32)
    merged = np.nan_to_num(merged, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
    peak = float(np.max(np.abs(merged))) if len(merged) > 0 else 0.0
    if peak > 0.99:
        merged = (merged * (0.96 / peak)).astype(np.float32)
    return merged


class SpeechSynthesizer:
    """Expressive speech synthesis pipeline using managed voice profiles, Core leases, and warm workers."""

    def __init__(
        self,
        paths: StudioPaths,
        registry: ModelRegistry,
        cache: StudioCacheManager,
        workers: WorkerSupervisor,
        artifacts: ArtifactStore,
        voices: VoiceProfileRegistry,
    ) -> None:
        self.paths = paths
        self.registry = registry
        self.cache = cache
        self.workers = workers
        self.artifacts = artifacts
        self.voices = voices

    def _ensure_installed(self, model_id: str) -> dict[str, Any]:
        info = self.registry.get_model(model_id)
        if info is None:
            raise StudioError(
                f"Unknown TTS model_id '{model_id}'",
                error_code="model_not_found",
                stage="tts",
                retryable=False,
                status_code=404,
            )
        if info["state"] == "NOT_INSTALLED" or not info.get("local_path") or not Path(info["local_path"]).exists():
            if info.get("staged_available") or info.get("repo_or_url", "").startswith(("http://", "https://", "file://")):
                return self.registry.install_model(model_id)
            raise StudioError(
                f"Model '{model_id}' is not installed",
                error_code="model_not_installed",
                stage="tts",
                retryable=True,
                status_code=409,
            )
        return info

    def synthesize(
        self,
        text: str = "",
        *,
        voice_id: str = "jarvis_warm_en",
        language: str = "en-US",
        emotion: str = "auto",
        intensity: float = 0.35,
        rate: float = 1.0,
        pause_after_ms: int | None = None,
        delivery_plan: dict[str, Any] | None = None,
        model_id: str = "",
        device: str = "auto",
        output_format: str = "wav",
        context: str = "studio",
        job_id: str = "",
        save_artifact: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        profile = self.voices.resolve_voice(voice_id, context=context)
        active_tts = ""
        if not model_id and profile.get("kind") == "preset":
            try:
                sel = self.registry.get_active_selections().get("tts") or {}
                if sel.get("source") == "user_selection" and sel.get("model_id"):
                    active_tts = str(sel["model_id"])
            except Exception:
                active_tts = ""
        chosen_model = (model_id or profile["backend_model"] or active_tts or "studio/kokoro-int8-en").strip()
        self._ensure_installed(chosen_model)
        resolved_device = device
        backend_selection: dict[str, Any] | None = None
        try:
            cap_name = "voice_cloning" if profile.get("kind") == "cloned" else "tts"
            cap_res = self.registry.resolve_capability(cap_name, preferred_model_id=chosen_model, preferred_device=device)
            backend_selection = cap_res.get("backend_selection")
            if resolved_device == "auto" and backend_selection and backend_selection.get("selected_device") not in {None, "", "none"}:
                resolved_device = str(backend_selection["selected_device"])
        except Exception:
            backend_selection = None

        conditioning, cond_cache_hit = self.voices.get_or_warm_conditioning(profile)

        plan: DeliveryPlan
        if delivery_plan is not None:
            plan = parse_delivery_plan(delivery_plan, default_voice_id=profile["voice_id"])
        else:
            try:
                plan = build_delivery_plan(
                    text,
                    voice_id=profile["voice_id"],
                    language=language or profile.get("language", "en-US"),
                    emotion=emotion,
                    intensity=intensity,
                    rate=rate,
                    pause_after_ms=pause_after_ms,
                )
            except ValueError as exc:
                raise StudioError(
                    str(exc),
                    error_code="invalid_tts_input",
                    stage="validation",
                    retryable=False,
                    status_code=400,
                ) from exc

        # Ensure isolated warm worker loaded cleanly under Jarvis Core
        self.workers.load_model(chosen_model, device=resolved_device, task_type="tts")

        chunks_pcm: list[tuple[np.ndarray, int, int]] = []
        control_mappings: list[dict[str, Any]] = []
        first_audio_ms: float | None = None
        ref_audio_path = str((conditioning or {}).get("reference_audio_path") or profile.get("reference_audio_path") or "")
        ref_text = str((conditioning or {}).get("reference_text") or profile.get("reference_text") or "")
        speaker_name = str(profile.get("speaker_name") or "af_heart")

        for seg in plan.segments:
            if cancel_event is not None and cancel_event.is_set():
                raise StudioError(
                    "TTS synthesis cancelled",
                    error_code="cancelled",
                    stage="tts",
                    retryable=False,
                    status_code=499,
                )
            mapped = map_segment_for_adapter(seg, chosen_model)
            control_mappings.append(mapped)

            inf = self.workers.infer(
                chosen_model,
                {
                    "text": seg.text,
                    "speaker_name": speaker_name,
                    "language": plan.language,
                    "speed": mapped["speed"],
                    "instruct": mapped["instruct"],
                    "reference_audio_path": ref_audio_path,
                    "reference_text": ref_text,
                },
                auto_load=True,
            )
            res = inf.get("result") or {}
            pcm, sr = _decode_wav_b64(str(res["wav_b64"]))
            if first_audio_ms is None:
                first_audio_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            chunks_pcm.append((pcm, sr, mapped["pause_after_ms"]))

        stitched = stitch_audio_segments(chunks_pcm, target_sr=TARGET_TTS_SAMPLE_RATE, fade_ms=12.0)
        total_s = max(1e-4, time.perf_counter() - t0)
        audio_dur_s = round(len(stitched) / float(TARGET_TTS_SAMPLE_RATE), 3)
        rtf = round(total_s / audio_dur_s, 4) if audio_dur_s > 0 else 0.0

        artifact_uris: list[str] = []
        out_path_str = ""
        if save_artifact:
            tts_dir = self.paths.artifacts_dir / "tts"
            tts_dir.mkdir(parents=True, exist_ok=True)
            stem = f"tts_{profile['voice_id']}_{int(time.time() * 1000)}"
            wav_path = tts_dir / f"{stem}.wav"
            sf.write(str(wav_path), stitched, TARGET_TTS_SAMPLE_RATE, subtype="FLOAT")

            fmt = (output_format or "wav").strip().lower()
            final_path = wav_path
            media_type = "audio/wav"
            if fmt in {"mp3", "ogg", "flac"}:
                ff = _find_ffmpeg_exe()
                if ff:
                    conv_path = tts_dir / f"{stem}.{fmt}"
                    proc = subprocess.run([ff, "-y", "-i", str(wav_path), str(conv_path)], capture_output=True)
                    if proc.returncode == 0 and conv_path.is_file():
                        final_path = conv_path
                        media_type = f"audio/{'mpeg' if fmt == 'mp3' else fmt}"
                        wav_path.unlink(missing_ok=True)

            parent_ids = [str(profile["reference_artifact_id"])] if profile.get("reference_artifact_id") else []
            art = self.artifacts.register_file(
                final_path,
                kind="generated_speech",
                media_type=media_type,
                sample_rate=TARGET_TTS_SAMPLE_RATE,
                channels=1,
                duration_s=audio_dur_s,
                parent_ids=parent_ids,
                job_id=job_id,
                task="tts",
                model_id=chosen_model,
                parameters={"voice_id": profile["voice_id"], "language": plan.language, "rate": rate},
                synthetic=True,
                consent_id=str(profile.get("consent_id") or ""),
            )
            artifact_uris.append(art["uri"])
            out_path_str = str(final_path)

        return {
            "ok": True,
            "voice_id": profile["voice_id"],
            "voice_kind": profile["kind"],
            "model_id": chosen_model,
            "selected_model": chosen_model,
            "backend_selection": backend_selection,
            "sample_rate": TARGET_TTS_SAMPLE_RATE,
            "duration_s": audio_dur_s,
            "first_audio_ms": first_audio_ms or round(total_s * 1000.0, 2),
            "total_ms": round(total_s * 1000.0, 2),
            "rtf": rtf,
            "chunks_count": len(plan.segments),
            "conditioning_cache_hit": cond_cache_hit,
            "synthetic": True,
            "consent_id": str(profile.get("consent_id") or ""),
            "control_mappings": control_mappings,
            "audio_path": out_path_str,
            "artifact_uris": artifact_uris,
        }


def benchmark_tts_engines(
    paths: StudioPaths,
    tts: SpeechSynthesizer,
    resources: ResourceManager,
    *,
    cycles: int = 3,
) -> dict[str, Any]:
    """Benchmark staged TTS engines (`kokoro-int8-en`, `indic-tiny-tts-english`) on cold load, RTF, and soak stability."""
    candidates = [
        ("studio/kokoro-int8-en", "jarvis_warm_en", "Hello! Jarvis Audio Studio Kokoro synthesis is ready for interactive dialogue."),
        ("studio/indic-tiny-tts-english", "jarvis_indian_en", "Welcome to Bengaluru! Jarvis Indic Tiny TTS runs cleanly on CPU with low latency."),
    ]
    rows: list[dict[str, Any]] = []
    for model_id, voice_id, prompt in candidates:
        try:
            tts.workers.unload_model(model_id)
        except Exception:
            pass
        tts._ensure_installed(model_id)
        t0 = time.perf_counter()
        load_res = tts.workers.load_model(model_id, device="cpu", task_type="tts")
        cold_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        rtfs: list[float] = []
        first_ms: list[float] = []
        total_audio_s = 0.0
        for _ in range(max(1, cycles)):
            out = tts.synthesize(
                prompt,
                voice_id=voice_id,
                model_id=model_id,
                save_artifact=False,
            )
            rtfs.append(float(out["rtf"]))
            first_ms.append(float(out["first_audio_ms"]))
            total_audio_s += float(out["duration_s"])

        tts.workers.unload_model(model_id)
        rows.append(
            {
                "ok": True,
                "model_id": model_id,
                "voice_id": voice_id,
                "cold_load_ms": cold_load_ms,
                "avg_first_audio_ms": round(sum(first_ms) / len(first_ms), 2),
                "avg_rtf": round(sum(rtfs) / len(rtfs), 4),
                "total_audio_generated_s": round(total_audio_s, 2),
                "device": load_res.get("device", "cpu"),
                "core_online": resources.is_core_online(),
            }
        )

    out_dir = paths.data_dir / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"ok": True, "suite": "tts_engines", "cycles": cycles, "results": rows}
    (out_dir / "tts_benchmark_results.json").write_text(json_dumps(report), encoding="utf-8")
    return report


def json_dumps(obj: Any) -> str:
    import json

    return json.dumps(obj, indent=2)
