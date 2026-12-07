from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

from .config import EnginePaths, load_active_profile
from .core_client import JarvisCoreClient
from .prosody import (
    DeliveryPlan,
    DeliverySegment,
    build_delivery_plan,
    map_segment_for_adapter,
    split_clauses,
)
from .storage import AudioStorage
from .voices import VoiceRegistry


@dataclass
class TtsAudio:
    samples: np.ndarray
    sample_rate: int
    duration_s: float
    model_id: str
    voice_id: str
    latency_ms: float
    artifact_uri: str = ""
    cache_hit: bool = False
    adapter_used: str = ""
    fallback_reason: str = ""
    delivery_report: list[dict[str, Any]] = field(default_factory=list)


class TtsManager:
    """Thread-safe TTS manager supporting fast CPU ONNX voices + isolated expressive/cloning adapters."""

    def __init__(
        self,
        paths: EnginePaths,
        storage: AudioStorage,
        voices: VoiceRegistry | None = None,
        core: JarvisCoreClient | None = None,
    ) -> None:
        self.paths = paths
        self.storage = storage
        self.voices = voices or VoiceRegistry(paths, storage)
        self.core = core
        self._lock = threading.Lock()
        self._kokoro: Kokoro | None = None
        self._indic: Any = None

    def default_model_id(self) -> str:
        prof = load_active_profile(self.paths)
        return (prof.get("live_voice") or {}).get("tts_model", "kokoro-int8-en")

    def _expressive_python(self) -> Path:
        return self.paths.module_root / ".venv-expressive" / "Scripts" / "python.exe"

    def expressive_backend_status(self) -> dict[str, Any]:
        exp_py = self._expressive_python()
        env_ready = exp_py.is_file()
        models_status: dict[str, bool] = {}
        for mid in ("qwen3-tts-0.6b-custom", "qwen3-tts-0.6b-base", "moss-tts-nano-100m"):
            mdir = self.paths.models_audio_root / "tts" / mid
            models_status[mid] = bool(mdir.is_dir() and (mdir / ".installed.json").is_file() and env_ready)
        return {"env_expressive_installed": env_ready, "models_ready": models_status}

    def is_expressive_backend_ready(self, model_id: str) -> bool:
        if model_id in {"kokoro-int8-en", "indic-tiny-tts-english"}:
            return True
        st = self.expressive_backend_status()
        return bool(st["models_ready"].get(model_id, False))

    def _get_kokoro(self) -> Kokoro:
        if self._kokoro is None:
            kdir = self.paths.models_audio_root / "tts" / "kokoro-int8-en"
            model_path = kdir / "kokoro-v1.0.int8.onnx"
            voices_path = kdir / "voices-v1.0.bin"
            if not model_path.is_file() or not voices_path.is_file():
                raise FileNotFoundError(f"Kokoro ONNX files missing under {kdir}")
            self._kokoro = Kokoro(str(model_path), str(voices_path))
        return self._kokoro

    def _get_indic(self) -> Any:
        if self._indic is None:
            idir = self.paths.models_audio_root / "tts" / "indic-tiny-tts-english"
            if not idir.is_dir():
                raise FileNotFoundError(f"Indic Tiny TTS directory missing: {idir}")
            if str(idir) not in sys.path:
                sys.path.insert(0, str(idir))
            from indic_tiny_tts.export.onnx_infer import TinyTTSOnnx

            self._indic = TinyTTSOnnx(str(idir), threads=4, providers=["CPUExecutionProvider"])
        return self._indic

    def list_voices(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        try:
            out["kokoro-int8-en"] = list(self._get_kokoro().get_voices())
        except Exception:
            out["kokoro-int8-en"] = ["af_heart", "af_bella", "af_sarah", "am_adam", "am_michael", "bf_emma", "bm_george"]
        out["indic-tiny-tts-english"] = ["female", "male"]
        out["managed_profiles"] = self.voices.list_profiles()
        out["expressive_backend"] = self.expressive_backend_status()
        return out

    def warmup(self, model_id: str | None = None) -> str:
        mid = model_id or self.default_model_id()
        with self._lock:
            if mid == "indic-tiny-tts-english":
                ind = self._get_indic()
                _ = ind.synthesize("Ready.")
            else:
                kok = self._get_kokoro()
                _ = kok.create("Ready.", voice="af_heart", speed=1.0, lang="en-us")
        return mid

    def _run_expressive_worker(
        self,
        *,
        text: str,
        model_id: str,
        profile: dict[str, Any],
        mapped: dict[str, Any],
        language: str,
    ) -> tuple[np.ndarray, int]:
        exp_py = self._expressive_python()
        if not exp_py.is_file():
            raise RuntimeError(f"Isolated expressive runtime missing at {exp_py}")
        mdir = self.paths.models_audio_root / "tts" / model_id
        if not (mdir / ".installed.json").is_file():
            raise FileNotFoundError(f"Expressive model weights missing at {mdir}")

        ref_path = ""
        if profile.get("reference_audio_uri"):
            ref_path = str(self.storage.resolve_uri_to_path(profile["reference_audio_uri"]))

        lang_name = "English"
        if language.lower().startswith("zh"):
            lang_name = "Chinese"
        elif language.lower().startswith("ja"):
            lang_name = "Japanese"
        elif language.lower().startswith("ko"):
            lang_name = "Korean"

        prof = load_active_profile(self.paths)
        exp_cfg = prof.get("expressive_tts") or {}
        need_gpu = model_id.startswith("qwen3-tts")
        lease_id = ""
        if need_gpu and self.core and self.core.health():
            lease = self.core.acquire(
                module="audio-expressive-tts",
                engine="gpu-slot",
                model=model_id,
                domain="audio",
                vram_est_mb=2200,
                ram_est_mb=2200,
                priority=80,
                exclusive=bool(exp_cfg.get("exclusive_if_master_loaded", True)),
                ttl_sec=180,
            )
            lease_id = lease.get("lease_id", "")

        try:
            with tempfile.TemporaryDirectory(prefix="jarvis_exp_") as tmp:
                req_file = Path(tmp) / "req.json"
                wav_file = Path(tmp) / "out.wav"
                req_file.write_text(
                    json.dumps(
                        {
                            "text": text,
                            "model_id": model_id,
                            "model_dir": str(mdir),
                            "speaker_name": profile.get("speaker_name") or "Vivian",
                            "instruct": mapped.get("instruct", ""),
                            "language_name": lang_name,
                            "reference_audio_path": ref_path,
                            "reference_transcript": profile.get("reference_transcript", ""),
                            "device": "cuda" if need_gpu else "cpu",
                        }
                    ),
                    encoding="utf-8",
                )
                proc = subprocess.run(
                    [str(exp_py), "-m", "app.expressive_worker", "--request", str(req_file), "--output", str(wav_file)],
                    cwd=str(self.paths.module_root),
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                if proc.returncode != 0 or not wav_file.is_file():
                    raise RuntimeError(f"Expressive worker failed: {proc.stderr or proc.stdout}")
                audio, sr = sf.read(str(wav_file), dtype="float32")
                if audio.ndim > 1:
                    audio = np.mean(audio, axis=1)
                return np.asarray(audio, dtype=np.float32), int(sr)
        finally:
            if lease_id and self.core:
                self.core.release(lease_id=lease_id, unload=False)

    def _synthesize_builtin_onnx(
        self,
        text: str,
        *,
        model_id: str,
        speaker_name: str,
        speed: float,
        lang: str,
    ) -> tuple[np.ndarray, int, str, str]:
        with self._lock:
            if model_id == "indic-tiny-tts-english":
                ind = self._get_indic()
                sid = speaker_name if speaker_name in ind.voices else ind.default_voice
                wav = ind.synthesize(text, voice=sid, speed=speed)
                pad = np.zeros(int(ind.sample_rate * 0.06), dtype=np.float32)
                samples = np.concatenate([pad, np.asarray(wav, dtype=np.float32)])
                return samples, int(ind.sample_rate), "indic-tiny-tts-english", sid

            kok = self._get_kokoro()
            available = set(kok.get_voices())
            sid = speaker_name if speaker_name in available else "af_heart"
            kok_lang = "en-gb" if lang.lower().startswith("en-gb") or sid.startswith(("bf_", "bm_")) else "en-us"
            wav, sr = kok.create(text, voice=sid, speed=speed, lang=kok_lang)
            return np.asarray(wav, dtype=np.float32), int(sr), "kokoro-int8-en", sid

    def _resolve_target_adapter(
        self,
        *,
        explicit_model: str | None,
        profile: dict[str, Any],
        allow_fallback: bool,
    ) -> tuple[str, str, str]:
        """Return (actual_model_id, speaker_name, fallback_reason)."""
        target_model = (explicit_model or profile.get("backend_model") or self.default_model_id()).strip()
        target_speaker = (profile.get("speaker_name") or "").strip()

        if target_model in {"kokoro-int8-en", "indic-tiny-tts-english"}:
            return target_model, target_speaker, ""

        if self.is_expressive_backend_ready(target_model):
            return target_model, target_speaker, ""

        if not allow_fallback:
            raise RuntimeError(
                f"Backend '{target_model}' for voice '{profile.get('voice_id')}' is not installed "
                "and allow_fallback=False"
            )

        fb_vid = (profile.get("fallback_voice_id") or "jarvis_warm_en").strip()
        try:
            fb_prof = self.voices.resolve_voice(fb_vid, context="conversation")
            fb_model = fb_prof.get("backend_model", "kokoro-int8-en")
            fb_speaker = fb_prof.get("speaker_name", "af_heart")
            if fb_model not in {"kokoro-int8-en", "indic-tiny-tts-english"}:
                fb_model, fb_speaker = "kokoro-int8-en", "af_heart"
        except Exception:
            fb_model, fb_speaker = "kokoro-int8-en", "af_heart"
        return fb_model, fb_speaker, f"{target_model}_not_installed"

    def synthesize_array(
        self,
        text: str,
        *,
        model_id: str | None = None,
        voice_id: str = "",
        speed: float = 1.0,
        lang: str = "en-us",
        context: str = "conversation",
        allow_fallback: bool = True,
    ) -> TtsAudio:
        prof = self.voices.resolve_voice(voice_id or None, context=context)
        actual_model, speaker, fb_reason = self._resolve_target_adapter(
            explicit_model=model_id,
            profile=prof,
            allow_fallback=allow_fallback,
        )
        t0 = time.perf_counter()
        if actual_model in {"kokoro-int8-en", "indic-tiny-tts-english"}:
            samples, sr, used_model, used_speaker = self._synthesize_builtin_onnx(
                text,
                model_id=actual_model,
                speaker_name=speaker,
                speed=speed,
                lang=lang or prof.get("language", "en-us"),
            )
        else:
            mapped = map_segment_for_adapter(DeliverySegment(text=text, rate=speed), actual_model)
            samples, sr = self._run_expressive_worker(
                text=text,
                model_id=actual_model,
                profile=prof,
                mapped=mapped,
                language=lang or prof.get("language", "en-us"),
            )
            used_model = actual_model
            used_speaker = speaker or prof["voice_id"]

        dur_s = round(len(samples) / float(sr), 3)
        lat_ms = round((time.perf_counter() - t0) * 1000, 1)
        return TtsAudio(
            samples=samples,
            sample_rate=sr,
            duration_s=dur_s,
            model_id=used_model,
            voice_id=prof["voice_id"],
            latency_ms=lat_ms,
            adapter_used=used_model,
            fallback_reason=fb_reason,
        )

    def synthesize_stream_delivery_plan(
        self,
        plan: DeliveryPlan,
        *,
        model_id: str | None = None,
        context: str = "conversation",
        allow_fallback: bool = True,
    ) -> Iterator[tuple[DeliverySegment, TtsAudio, dict[str, Any]]]:
        """Stream synthesized audio segments honoring mapped prosody + exact pause_after_ms silence."""
        prof = self.voices.resolve_voice(plan.voice_id or None, context=context)
        actual_model, speaker, fb_reason = self._resolve_target_adapter(
            explicit_model=model_id,
            profile=prof,
            allow_fallback=allow_fallback,
        )

        for seg in plan.segments:
            mapped = map_segment_for_adapter(seg, actual_model)
            t0 = time.perf_counter()
            if actual_model in {"kokoro-int8-en", "indic-tiny-tts-english"}:
                samples, sr, used_model, _ = self._synthesize_builtin_onnx(
                    seg.text,
                    model_id=actual_model,
                    speaker_name=speaker,
                    speed=mapped["speed"],
                    lang=plan.language or prof.get("language", "en-US"),
                )
            else:
                samples, sr = self._run_expressive_worker(
                    text=seg.text,
                    model_id=actual_model,
                    profile=prof,
                    mapped=mapped,
                    language=plan.language or prof.get("language", "en-US"),
                )
                used_model = actual_model

            if seg.pause_after_ms > 0:
                pause_samples = np.zeros(int(sr * (seg.pause_after_ms / 1000.0)), dtype=np.float32)
                samples = np.concatenate([samples, pause_samples])

            dur_s = round(len(samples) / float(sr), 3)
            lat_ms = round((time.perf_counter() - t0) * 1000, 1)
            report_entry = {
                "text": seg.text,
                "requested_emotion": seg.emotion,
                "requested_intensity": seg.intensity,
                "requested_rate": seg.rate,
                "pause_after_ms": seg.pause_after_ms,
                "fallback_reason": fb_reason,
                **mapped,
            }
            chunk_audio = TtsAudio(
                samples=samples,
                sample_rate=sr,
                duration_s=dur_s,
                model_id=used_model,
                voice_id=prof["voice_id"],
                latency_ms=lat_ms,
                adapter_used=used_model,
                fallback_reason=fb_reason,
                delivery_report=[report_entry],
            )
            yield seg, chunk_audio, report_entry

    def synthesize_stream_clauses(
        self,
        text: str,
        *,
        model_id: str | None = None,
        voice_id: str = "",
        speed: float = 1.0,
        lang: str = "en-us",
        emotion: str = "auto",
        intensity: float = 0.35,
    ) -> Iterator[tuple[str, TtsAudio]]:
        plan = build_delivery_plan(
            text,
            voice_id=voice_id,
            language=lang,
            emotion=emotion,
            intensity=intensity,
            rate=speed,
        )
        for seg, audio, _ in self.synthesize_stream_delivery_plan(plan, model_id=model_id):
            yield seg.text, audio

    def synthesize_delivery_plan(
        self,
        plan: DeliveryPlan,
        *,
        model_id: str | None = None,
        context: str = "conversation",
        allow_fallback: bool = True,
        use_cache: bool = True,
    ) -> TtsAudio:
        """Synthesize full DeliveryPlan into an audio:// artifact with prosody telemetry."""
        prof = self.voices.resolve_voice(plan.voice_id or None, context=context)
        vid = prof["voice_id"]
        is_cloned = prof.get("kind") == "cloned"
        effective_cache = use_cache and not is_cloned  # Guardrail: never pool cloned speech in shared cache

        actual_model, _, fb_reason = self._resolve_target_adapter(
            explicit_model=model_id,
            profile=prof,
            allow_fallback=allow_fallback,
        )
        norm_text = plan.full_text()
        if not norm_text:
            raise ValueError("DeliveryPlan contains no speakable text")

        cache_raw = json.dumps(
            {
                "plan": plan.to_dict(),
                "voice_id": vid,
                "model": actual_model,
                "prof_created": prof.get("created_utc", ""),
            },
            sort_keys=True,
        )
        cache_key = hashlib.sha256(cache_raw.encode("utf-8")).hexdigest()
        if effective_cache:
            hit = self.storage.get_tts_cache(cache_key)
            if hit:
                fpath = self.storage.resolve_uri_to_path(hit["artifact_uri"])
                samples, sr = sf.read(str(fpath), dtype="float32")
                cached_reports = [
                    {
                        "text": seg.text,
                        "requested_emotion": seg.emotion,
                        "requested_intensity": seg.intensity,
                        "requested_rate": seg.rate,
                        "pause_after_ms": seg.pause_after_ms,
                        "fallback_reason": fb_reason,
                        **map_segment_for_adapter(seg, actual_model),
                    }
                    for seg in plan.segments
                ]
                return TtsAudio(
                    samples=samples,
                    sample_rate=sr,
                    duration_s=float(hit["duration_s"] or round(len(samples) / float(sr), 3)),
                    model_id=actual_model,
                    voice_id=vid,
                    latency_ms=0.5,
                    artifact_uri=hit["artifact_uri"],
                    cache_hit=True,
                    adapter_used=actual_model,
                    fallback_reason=fb_reason,
                    delivery_report=cached_reports,
                )

        t0 = time.perf_counter()
        chunks: list[np.ndarray] = []
        reports: list[dict[str, Any]] = []
        target_sr = 24000
        used_model = actual_model
        for _, audio, rep in self.synthesize_stream_delivery_plan(
            plan,
            model_id=model_id,
            context=context,
            allow_fallback=allow_fallback,
        ):
            target_sr = audio.sample_rate
            chunks.append(audio.samples)
            reports.append(rep)
            used_model = audio.adapter_used

        all_samples = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
        dur_s = round(len(all_samples) / float(target_sr), 3)
        lat_ms = round((time.perf_counter() - t0) * 1000, 1)

        aid = f"tts_{uuid.uuid4().hex[:12]}"
        out_path = self.paths.artifacts_dir / f"{aid}.wav"
        sf.write(str(out_path), all_samples, target_sr)
        art = self.storage.register_artifact(
            out_path,
            kind="tts_cloned_audio" if is_cloned else "tts_audio",
            sample_rate=target_sr,
            channels=1,
            duration_s=dur_s,
            metadata={
                "model_id": used_model,
                "voice_id": vid,
                "cloned": is_cloned,
                "text_chars": len(norm_text),
                "segments": len(reports),
                "fallback_reason": fb_reason,
            },
            artifact_id=aid,
        )
        if effective_cache:
            self.storage.put_tts_cache(cache_key, used_model, vid, art["uri"], dur_s)

        return TtsAudio(
            samples=all_samples,
            sample_rate=target_sr,
            duration_s=dur_s,
            model_id=used_model,
            voice_id=vid,
            latency_ms=lat_ms,
            artifact_uri=art["uri"],
            cache_hit=False,
            adapter_used=used_model,
            fallback_reason=fb_reason,
            delivery_report=reports,
        )

    def synthesize_to_artifact(
        self,
        text: str,
        *,
        model_id: str | None = None,
        voice_id: str = "",
        speed: float = 1.0,
        lang: str = "en-us",
        emotion: str = "auto",
        intensity: float = 0.35,
        pause_after_ms: int | None = None,
        context: str = "conversation",
        allow_fallback: bool = True,
        use_cache: bool = True,
    ) -> TtsAudio:
        plan = build_delivery_plan(
            text,
            voice_id=voice_id,
            language=lang,
            emotion=emotion,
            intensity=intensity,
            rate=speed,
            pause_after_ms=pause_after_ms,
        )
        return self.synthesize_delivery_plan(
            plan,
            model_id=model_id,
            context=context,
            allow_fallback=allow_fallback,
            use_cache=use_cache,
        )
