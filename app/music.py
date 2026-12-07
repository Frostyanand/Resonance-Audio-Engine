from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .config import EnginePaths, load_active_profile
from .core_client import CoreClientError, JarvisCoreClient
from .jobs import JobManager, JobStateError
from .storage import AudioStorage, utc_now


ALLOWED_MUSIC_MODES = frozenset({"song", "instrumental", "sfx"})
ALLOWED_SFX_EVENTS = frozenset({"success", "warning", "error", "hover", "transition", "notification"})
ALLOWED_FORMATS = frozenset({"wav", "ogg", "mp3"})

_ARTIST_IMPERSONATION_RE = re.compile(
    r"\b(sound\s+(just\s+)?like|clone\s+(the\s+)?voice\s+of|imitate\s+(the\s+)?(voice|singer)|in\s+the\s+exact\s+voice\s+of)\b",
    re.IGNORECASE,
)


@dataclass
class CompositionBrief:
    mode: str = "instrumental"
    prompt: str = ""
    genre: list[str] = field(default_factory=list)
    mood: list[str] = field(default_factory=list)
    duration_seconds: float = 15.0
    tempo_bpm: int | None = 112
    key: str | None = None
    vocals: bool = False
    language: str = "en"
    lyrics_source: str = ""
    lyrics_text: str = ""
    structure: list[str] = field(default_factory=list)
    reference_audio_uri: str | None = None
    output_format: str = "wav"
    quality_profile: str = "local_music_exclusive"
    normalize: bool = True
    seed: int = 42
    sfx_event: str = "success"
    sfx_unobtrusive: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_composition_brief(raw: dict[str, Any]) -> CompositionBrief:
    if not isinstance(raw, dict):
        raise ValueError("Composition brief must be a JSON object")

    mode = str(raw.get("mode") or "instrumental").strip().lower()
    if mode not in ALLOWED_MUSIC_MODES:
        raise ValueError(f"Unsupported music mode '{mode}'. Allowed: {sorted(ALLOWED_MUSIC_MODES)}")

    sfx_spec = raw.get("sfx_spec") or {}
    sfx_event = str(sfx_spec.get("event") or raw.get("sfx_event") or "success").strip().lower()
    prompt = re.sub(r"\s+", " ", str(raw.get("prompt") or "").strip())

    if mode == "sfx":
        if sfx_event not in ALLOWED_SFX_EVENTS:
            raise ValueError(f"Unsupported sfx event '{sfx_event}'. Allowed: {sorted(ALLOWED_SFX_EVENTS)}")
        if not prompt:
            prompt = f"UI {sfx_event} sound effect"
    else:
        if not prompt or len(prompt) < 4:
            raise ValueError("prompt describing genre, mood, instrumentation, or theme is required")

    if _ARTIST_IMPERSONATION_RE.search(prompt) or raw.get("imitate_artist_voice") is True:
        raise PermissionError(
            "Prompts requesting voice imitation or cloning of a copyrighted artist's voice are prohibited by policy."
        )

    default_dur = 0.65 if mode == "sfx" else 15.0
    try:
        dur = float(raw.get("duration_seconds", default_dur))
    except (TypeError, ValueError) as exc:
        raise ValueError("duration_seconds must be numeric") from exc

    if mode == "sfx":
        if dur < 0.15 or dur > 15.0:
            raise ValueError("SFX duration_seconds must be between 0.15 and 15.0")
    else:
        if dur < 1.0 or dur > 300.0:
            raise ValueError("Music duration_seconds must be between 1.0 and 300.0")

    tempo_raw = raw.get("tempo_bpm", 112 if mode != "sfx" else None)
    tempo = None
    if tempo_raw is not None:
        try:
            tempo = int(tempo_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("tempo_bpm must be an integer") from exc
        if tempo < 40 or tempo > 220:
            raise ValueError("tempo_bpm must be between 40 and 220")

    fmt = str(raw.get("output_format") or "wav").strip().lower()
    if fmt not in ALLOWED_FORMATS:
        raise ValueError(f"Unsupported output_format '{fmt}'. Allowed: {sorted(ALLOWED_FORMATS)}")

    lyrics_raw = raw.get("lyrics")
    l_src, l_txt = "", ""
    if isinstance(lyrics_raw, dict):
        l_src = str(lyrics_raw.get("source") or "master_generated")
        l_txt = str(lyrics_raw.get("text") or "").strip()
    elif isinstance(lyrics_raw, str):
        l_src = "caller_supplied"
        l_txt = lyrics_raw.strip()

    seed = int(raw.get("seed", 42))
    return CompositionBrief(
        mode=mode,
        prompt=prompt,
        genre=[str(x).strip() for x in (raw.get("genre") or []) if str(x).strip()],
        mood=[str(x).strip() for x in (raw.get("mood") or []) if str(x).strip()],
        duration_seconds=dur,
        tempo_bpm=tempo,
        key=str(raw.get("key")).strip() if raw.get("key") else None,
        vocals=bool(raw.get("vocals", mode == "song")),
        language=str(raw.get("language") or "en").strip(),
        lyrics_source=l_src,
        lyrics_text=l_txt,
        structure=[str(x).strip() for x in (raw.get("structure") or ["intro", "main", "outro"]) if str(x).strip()],
        reference_audio_uri=str(raw.get("reference_audio_uri")).strip() if raw.get("reference_audio_uri") else None,
        output_format=fmt,
        quality_profile=str(raw.get("quality_profile") or ("sfx_fast" if mode == "sfx" else "local_music_exclusive")).strip(),
        normalize=bool(raw.get("normalize", True)),
        seed=seed,
        sfx_event=sfx_event,
        sfx_unobtrusive=bool(sfx_spec.get("unobtrusive", True)),
    )


def _synthesize_ui_sfx(brief: CompositionBrief, sr: int = 44100) -> np.ndarray:
    """Clean, unobtrusive stereo harmonic UI sound-effect generator (no GPU diffusion overhead)."""
    dur = brief.duration_seconds
    n = max(1600, int(round(dur * sr)))
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)

    presets = {
        "success": [(523.25, 0.0, 0.25), (659.25, 0.08, 0.28), (783.99, 0.16, 0.42)],
        "notification": [(587.33, 0.0, 0.25), (880.0, 0.10, 0.35)],
        "hover": [(660.0, 0.0, 0.14)],
        "transition": [(440.0, 0.0, 0.22), (554.37, 0.10, 0.28)],
        "warning": [(440.0, 0.0, 0.22), (415.30, 0.18, 0.28)],
        "error": [(311.13, 0.0, 0.22), (261.63, 0.16, 0.32)],
    }
    notes = presets.get(brief.sfx_event, presets["success"])
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)
    amp = 0.22 if brief.sfx_unobtrusive else 0.38

    for idx, (freq, start_s, len_s) in enumerate(notes):
        s_idx = int(start_s * sr)
        e_idx = min(n, int((start_s + len_s) * sr))
        if e_idx <= s_idx:
            continue
        seg_t = t[s_idx:e_idx] - start_s
        env = np.minimum(1.0, seg_t / 0.012) * np.exp(-5.0 * seg_t / max(0.05, len_s))
        tone = (0.75 * np.sin(2.0 * np.pi * freq * seg_t) + 0.25 * np.sin(2.0 * np.pi * freq * 2.0 * seg_t)) * env * amp
        pan = 0.42 + 0.16 * (idx % 2)
        left[s_idx:e_idx] += tone * (1.0 - pan * 0.25)
        right[s_idx:e_idx] += tone * (0.85 + pan * 0.25)

    return np.stack([left, right], axis=1).astype(np.float32)


def _synthesize_algorithmic_instrumental(brief: CompositionBrief, sr: int = 44100) -> np.ndarray:
    """Deterministic stereo harmonic arrangement fallback when ACE-Step 1.5 weights are not yet installed."""
    rng = np.random.default_rng(brief.seed)
    dur = brief.duration_seconds
    n = int(round(dur * sr))
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)

    bpm = float(brief.tempo_bpm or 112)
    beat_s = 60.0 / bpm
    chords = [
        [220.0, 261.63, 329.63, 440.0],  # Am
        [174.61, 220.0, 261.63, 349.23],  # Fmaj7
        [261.63, 329.63, 392.0, 523.25],  # C
        [196.0, 246.94, 293.66, 392.0],  # G
    ]
    if "energetic" in brief.mood or "uplifting" in brief.mood or "hopeful" in brief.mood:
        chords = [
            [261.63, 329.63, 392.0, 523.25],
            [196.0, 246.94, 293.66, 392.0],
            [220.0, 261.63, 329.63, 440.0],
            [174.61, 220.0, 261.63, 349.23],
        ]

    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)

    total_beats = max(1, int(math.ceil(dur / beat_s)))
    for b in range(total_beats):
        s_idx = int(b * beat_s * sr)
        e_idx = min(n, int((b + 1) * beat_s * sr))
        if e_idx <= s_idx:
            break
        chord = chords[(b // 4) % len(chords)]
        seg_t = t[s_idx:e_idx] - (b * beat_s)

        # Warm pad + gentle plucked arpeggio + subtle pulse
        arp_freq = chord[b % len(chord)] * (1.0 if rng.random() > 0.25 else 2.0)
        arp_env = np.minimum(1.0, seg_t / 0.015) * np.exp(-3.5 * seg_t / beat_s)
        pad_env = np.minimum(1.0, seg_t / 0.04) * np.exp(-0.5 * seg_t / beat_s)

        pad = (
            0.09 * np.sin(2.0 * np.pi * (chord[0] * 0.5) * t[s_idx:e_idx])
            + 0.06 * np.sin(2.0 * np.pi * chord[1] * t[s_idx:e_idx])
            + 0.05 * np.sin(2.0 * np.pi * chord[2] * t[s_idx:e_idx])
        ) * pad_env
        arp = (0.14 * np.sin(2.0 * np.pi * arp_freq * seg_t) + 0.04 * np.sin(2.0 * np.pi * arp_freq * 2.0 * seg_t)) * arp_env
        kick = 0.11 * np.sin(2.0 * np.pi * (55.0 + 70.0 * np.exp(-18.0 * seg_t)) * seg_t) * np.exp(-12.0 * seg_t) if b % 2 == 0 else 0.0

        pan = 0.18 * math.sin(b * 0.7)
        left[s_idx:e_idx] += pad + kick + arp * (0.55 - pan)
        right[s_idx:e_idx] += pad + kick + arp * (0.55 + pan)

    # Fade in & fade out smoothly
    fade_n = min(n // 10, int(0.25 * sr))
    if fade_n > 1:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        left[:fade_n] *= ramp
        right[:fade_n] *= ramp
        left[-fade_n:] *= ramp[::-1]
        right[-fade_n:] *= ramp[::-1]

    return np.clip(np.stack([left, right], axis=1), -0.95, 0.95).astype(np.float32)


class MusicGenerator:
    """Hardware-adaptive creative audio & ACE-Step 1.5 music generation orchestrator."""

    def __init__(
        self,
        paths: EnginePaths,
        storage: AudioStorage,
        core: JarvisCoreClient,
        jobs: JobManager,
    ) -> None:
        self.paths = paths
        self.storage = storage
        self.core = core
        self.jobs = jobs

    def _music_python(self) -> Path:
        return self.paths.module_root / ".venv-music" / "Scripts" / "python.exe"

    def is_acestep_ready(self) -> bool:
        mdir = self.paths.models_audio_root / "music" / "ace-step-1.5-turbo"
        return bool(self._music_python().is_file() and mdir.is_dir() and (mdir / ".installed.json").is_file())

    def _model_revision(self, model_id: str) -> str:
        if not self.paths.catalog_path.is_file():
            return "local"
        doc = json.loads(self.paths.catalog_path.read_text(encoding="utf-8"))
        for m in doc.get("models", []):
            if m.get("id") == model_id:
                return str(m.get("revision") or "local")
        return "local"

    def _postprocess_and_export(
        self,
        *,
        job_id: str,
        job_dir: Path,
        samples: np.ndarray,
        sr: int,
        brief: CompositionBrief,
        model_id: str,
        fallback_reason: str,
    ) -> dict[str, Any]:
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        channels = int(arr.shape[1])
        dur_s = round(len(arr) / float(sr), 3)
        raw_peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        clipping = bool(raw_peak >= 0.999)
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        peak_dbfs = round(20.0 * math.log10(max(1e-6, raw_peak)), 2)
        rms_dbfs = round(20.0 * math.log10(max(1e-6, rms)), 2)

        # Save untouched raw render artifact
        raw_path = job_dir / "raw_render.wav"
        sf.write(str(raw_path), arr, sr)
        raw_art = self.storage.register_artifact(
            raw_path,
            kind="music_raw_render",
            sample_rate=sr,
            channels=channels,
            duration_s=dur_s,
            metadata={"job_id": job_id, "peak_dbfs": peak_dbfs, "clipping": clipping},
            artifact_id=f"{job_id}_raw",
            uri_namespace="jobs",
        )

        # Safe peak loudness normalization (-1.0 dBFS ceiling = 0.8912)
        out_arr = arr.copy()
        if brief.normalize and raw_peak > 1e-4:
            target_peak = 0.8912
            gain = target_peak / raw_peak
            out_arr = np.clip(out_arr * gain, -0.98, 0.98).astype(np.float32)

        deliverable_uris = [raw_art["uri"]]
        export_ext = brief.output_format
        export_path = job_dir / f"master_output.{export_ext}"
        actual_fmt = export_ext
        try:
            if export_ext in {"wav", "ogg"}:
                sf.write(str(export_path), out_arr, sr)
            else:
                # Try PyAV MP3 encode cleanly, fallback to WAV if encoder absent
                try:
                    import av  # type: ignore

                    container = av.open(str(export_path), mode="w")
                    stream = container.add_stream("mp3", rate=sr)
                    layout = "stereo" if channels == 2 else "mono"
                    frame = av.AudioFrame.from_ndarray(
                        np.clip(out_arr.T * 32767.0, -32768, 32767).astype(np.int16),
                        format="s16p" if channels == 2 else "s16",
                        layout=layout,
                    )
                    frame.sample_rate = sr
                    for pkt in stream.encode(frame):
                        container.mux(pkt)
                    for pkt in stream.encode(None):
                        container.mux(pkt)
                    container.close()
                except Exception:
                    actual_fmt = "wav"
                    export_path = job_dir / "master_output.wav"
                    sf.write(str(export_path), out_arr, sr)
        except Exception:
            actual_fmt = "wav"
            export_path = job_dir / "master_output.wav"
            sf.write(str(export_path), out_arr, sr)

        norm_peak = float(np.max(np.abs(out_arr))) if out_arr.size else 0.0
        master_art = self.storage.register_artifact(
            export_path,
            kind=f"music_{brief.mode}_{actual_fmt}",
            sample_rate=sr,
            channels=channels,
            duration_s=dur_s,
            metadata={
                "job_id": job_id,
                "format": actual_fmt,
                "normalized": brief.normalize,
                "peak_dbfs": round(20.0 * math.log10(max(1e-6, norm_peak)), 2),
            },
            artifact_id=f"{job_id}_master",
            uri_namespace="jobs",
        )
        deliverable_uris.append(master_art["uri"])

        sidecar = {
            "job_id": job_id,
            "mode": brief.mode,
            "model_id": model_id,
            "model_revision": self._model_revision(model_id),
            "fallback_reason": fallback_reason,
            "brief": brief.to_dict(),
            "audio_validation": {
                "sample_rate": sr,
                "channels": channels,
                "duration_s": dur_s,
                "raw_peak_dbfs": peak_dbfs,
                "rms_dbfs": rms_dbfs,
                "clipping_detected": clipping,
                "exported_format": actual_fmt,
            },
            "raw_uri": raw_art["uri"],
            "master_uri": master_art["uri"],
            "created_utc": utc_now(),
        }
        meta_path = job_dir / "composition_meta.json"
        meta_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
        meta_art = self.storage.register_artifact(
            meta_path,
            kind="music_metadata_json",
            metadata={"job_id": job_id, "model_id": model_id},
            artifact_id=f"{job_id}_meta",
            uri_namespace="jobs",
        )
        deliverable_uris.append(meta_art["uri"])

        return {
            "model_id": model_id,
            "fallback_reason": fallback_reason,
            "mode": brief.mode,
            "duration_s": dur_s,
            "sample_rate": sr,
            "channels": channels,
            "clipping_detected": clipping,
            "exported_format": actual_fmt,
            "raw_uri": raw_art["uri"],
            "master_uri": master_art["uri"],
            "metadata_uri": meta_art["uri"],
            "artifact_uris": deliverable_uris,
        }

    def submit_music_job(
        self,
        raw_brief: dict[str, Any],
        *,
        allow_fallback: bool = True,
        require_core_lease: bool | None = None,
    ) -> dict[str, Any]:
        brief = validate_composition_brief(raw_brief)

        if brief.reference_audio_uri:
            self.storage.resolve_uri_to_path(brief.reference_audio_uri)

        prof = load_active_profile(self.paths)
        prof_name = prof.get("selected_profile", "laptop_6gb")
        mus_cfg = prof.get("music_generation") or {}

        # UI SFX fast-path: zero GPU diffusion weights, deterministic + cached by exact spec!
        if brief.mode == "sfx":
            cache_key = hashlib.sha256(
                json.dumps({"sfx": brief.to_dict()}, sort_keys=True).encode("utf-8")
            ).hexdigest()
            def _sfx_worker(job_id: str, cancel_ev: threading.Event) -> dict[str, Any]:
                job_dir = self.paths.jobs_dir / job_id
                job_dir.mkdir(parents=True, exist_ok=True)
                hit = self.storage.get_tts_cache(cache_key)
                if hit:
                    fpath = self.storage.resolve_uri_to_path(hit["artifact_uri"])
                    arr, sr = sf.read(str(fpath), dtype="float32")
                    return self._postprocess_and_export(
                        job_id=job_id,
                        job_dir=job_dir,
                        samples=arr,
                        sr=int(sr),
                        brief=brief,
                        model_id="ui-sfx-synth",
                        fallback_reason="",
                    )
                arr = _synthesize_ui_sfx(brief, 44100)
                res = self._postprocess_and_export(
                    job_id=job_id,
                    job_dir=job_dir,
                    samples=arr,
                    sr=44100,
                    brief=brief,
                    model_id="ui-sfx-synth",
                    fallback_reason="",
                )
                self.storage.put_tts_cache(cache_key, "ui-sfx-synth", brief.sfx_event, res["master_uri"], res["duration_s"])
                return res

            return self.jobs.submit(
                task_type="music_generate",
                resource_profile=prof_name,
                input_data={"brief": brief.to_dict()},
                fn=_sfx_worker,
            )

        # Song / Instrumental creative generation -> enforces exclusive Core lease on <= 12 GB GPUs!
        use_exclusive = bool(mus_cfg.get("exclusive", True))
        acestep_ready = self.is_acestep_ready()
        min_ram = int(mus_cfg.get("min_ram_mb", 4500)) if acestep_ready else 256
        check_lease = True if require_core_lease is None else bool(require_core_lease)

        def _music_worker(job_id: str, cancel_ev: threading.Event) -> dict[str, Any]:
            job_dir = self.paths.jobs_dir / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            lease_id = ""
            try:
                self.jobs.update_progress(job_id, status="waiting_for_resources", progress=0.05)
                if check_lease and self.core.health():
                    try:
                        lease = self.core.acquire(
                            module="audio-music-exclusive",
                            engine="gpu-slot",
                            model=mus_cfg.get("model", "ace-step-1.5-turbo"),
                            domain="audio",
                            vram_est_mb=5200 if self.is_acestep_ready() else 1200,
                            ram_est_mb=min_ram,
                            min_ram_mb=min_ram,
                            priority=50,
                            exclusive=use_exclusive,
                            ttl_sec=1200,
                        )
                        lease_id = lease.get("lease_id", "")
                    except CoreClientError as exc:
                        raise JobStateError("needs_user_action", f"{exc.code}: {exc}") from exc

                if cancel_ev.is_set():
                    raise JobStateError("cancelled", "Cancelled before loading music generator")

                if self.is_acestep_ready():
                    self.jobs.update_progress(job_id, status="loading_model", progress=0.20, selected_model="ace-step-1.5-turbo")
                    mdir = self.paths.models_audio_root / "music" / "ace-step-1.5-turbo"
                    with tempfile.TemporaryDirectory(prefix="jarvis_acestep_") as tmp:
                        req_f = Path(tmp) / "req.json"
                        out_f = Path(tmp) / "gen.wav"
                        req_f.write_text(
                            json.dumps(
                                {
                                    "model_dir": str(mdir),
                                    "prompt": brief.prompt,
                                    "lyrics_text": brief.lyrics_text,
                                    "duration_seconds": brief.duration_seconds,
                                    "seed": brief.seed,
                                }
                            ),
                            encoding="utf-8",
                        )
                        self.jobs.update_progress(job_id, status="running", progress=0.45)
                        proc = subprocess.run(
                            [str(self._music_python()), "-m", "app.music_worker", "--request", str(req_f), "--output", str(out_f)],
                            cwd=str(self.paths.module_root),
                            capture_output=True,
                            text=True,
                            timeout=600,
                        )
                        if proc.returncode != 0 or not out_f.is_file():
                            raise RuntimeError(f"ACE-Step worker failed: {proc.stderr or proc.stdout}")
                        arr, sr = sf.read(str(out_f), dtype="float32")
                        model_used = "ace-step-1.5-turbo"
                        fb_reason = ""
                else:
                    if not allow_fallback:
                        raise RuntimeError(
                            "ACE-Step 1.5 weights/.venv-music not installed and allow_fallback=False"
                        )
                    self.jobs.update_progress(job_id, status="running", progress=0.50, selected_model="algorithmic-synth-fallback")
                    sr = 44100
                    arr = _synthesize_algorithmic_instrumental(brief, sr)
                    model_used = "algorithmic-synth-fallback"
                    fb_reason = "ace_step_1.5_not_installed"

                if cancel_ev.is_set():
                    raise JobStateError("cancelled", "Cancelled before finalising music output")

                self.jobs.update_progress(job_id, status="finalising", progress=0.90)
                return self._postprocess_and_export(
                    job_id=job_id,
                    job_dir=job_dir,
                    samples=arr,
                    sr=int(sr),
                    brief=brief,
                    model_id=model_used,
                    fallback_reason=fb_reason,
                )
            finally:
                if lease_id and self.core.health():
                    self.core.release(lease_id=lease_id, unload=True)

        return self.jobs.submit(
            task_type="music_generate",
            resource_profile=prof_name,
            input_data={"brief": brief.to_dict(), "exclusive": use_exclusive},
            fn=_music_worker,
        )
