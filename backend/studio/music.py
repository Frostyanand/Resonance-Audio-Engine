"""Exclusive-mode music & curated SFX generation with Jarvis Core snapshot/restore orchestration."""

from __future__ import annotations

import hashlib
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .artifacts import ArtifactStore
from .cache import StudioCacheManager, build_cache_key
from .dsp import StudioDspService, measure_audio_qc
from .errors import StudioError
from .model_registry import ModelRegistry
from .paths import StudioPaths
from .resource_adapter import CoreResourceAdapter, LeaseRequest
from .worker_supervisor import WorkerSupervisor

MUSIC_SAMPLE_RATE = 44100


def _free_torch_vram() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _synthesize_sfx_waveform(prompt: str, duration_s: float, seed: int = 42, sr: int = MUSIC_SAMPLE_RATE) -> tuple[np.ndarray, str]:
    """Generate clean stereo SFX/Foley audio deterministically for curated categories."""
    rng = np.random.default_rng(seed)
    n = max(int(0.25 * sr), int(round(duration_s * sr)))
    t = np.linspace(0.0, n / float(sr), n, endpoint=False, dtype=np.float32)
    low = (prompt or "").lower()

    if any(k in low for k in ("chime", "bell", "notify", "alert", "ding", "ui")):
        category = "ui_chime"
        f1, f2, f3 = 587.33, 880.0, 1174.66
        env = np.exp(-3.8 * t) * (1.0 - np.exp(-120.0 * t))
        sig_l = env * (0.45 * np.sin(2 * np.pi * f1 * t) + 0.35 * np.sin(2 * np.pi * f2 * t) + 0.2 * np.sin(2 * np.pi * f3 * t))
        sig_r = env * (0.42 * np.sin(2 * np.pi * f1 * t + 0.2) + 0.38 * np.sin(2 * np.pi * f2 * t) + 0.2 * np.sin(2 * np.pi * f3 * t - 0.15))
    elif any(k in low for k in ("whoosh", "swoosh", "transition", "wind", "rain", "ambien")):
        category = "atmospheric_noise"
        noise = rng.normal(0.0, 0.25, size=(n, 2)).astype(np.float32)
        # Smooth spectral shape via leaky integrator low-pass + sweeping envelope
        lp = np.zeros_like(noise)
        alpha = 0.08 if "rain" in low else 0.16
        for idx in range(1, n):
            lp[idx] = lp[idx - 1] + alpha * (noise[idx] - lp[idx - 1])
        if "whoosh" in low or "transition" in low:
            swell = np.maximum(0.0, np.sin(np.pi * np.linspace(0.0, 1.0, n, dtype=np.float32))) ** 1.8
            lp *= swell[:, None]
        sig_l, sig_r = lp[:, 0], lp[:, 1]
    elif any(k in low for k in ("kick", "drum", "hit", "impact", "thud", "step")):
        category = "percussive_impact"
        env = np.exp(-9.5 * t)
        sweep_f = 135.0 * np.exp(-12.0 * t) + 48.0
        phase = 2.0 * np.pi * np.cumsum(sweep_f) / float(sr)
        click = np.exp(-85.0 * t) * rng.normal(0.0, 0.25, size=n).astype(np.float32)
        base = 0.75 * env * np.sin(phase) + click
        sig_l, sig_r = base, base * 0.96
    else:
        category = "harmonic_foley"
        env = np.maximum(0.0, np.sin(np.pi * np.linspace(0.0, 1.0, n, dtype=np.float32))) ** 0.6
        pad = 0.35 * np.sin(2 * np.pi * 220.0 * t) + 0.25 * np.sin(2 * np.pi * 329.63 * t) + 0.2 * np.sin(2 * np.pi * 440.0 * t)
        shimmer = 0.06 * rng.normal(0.0, 0.1, size=n).astype(np.float32)
        sig_l = env * (pad + shimmer)
        sig_r = env * (pad * 0.95 - shimmer)

    stereo = np.stack([sig_l, sig_r], axis=1).astype(np.float32)
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-6:
        stereo = (stereo / peak) * 0.72
    return stereo, category


def _synthesize_music_chunk(
    chunk_idx: int,
    total_chunks: int,
    chunk_samples: int,
    sr: int,
    *,
    bpm: float,
    root_hz: float,
    style: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render one cancellation-safe polyphonic stereo bar/phrase slice."""
    start_s = (chunk_idx * chunk_samples) / float(sr)
    t = start_s + np.linspace(0.0, chunk_samples / float(sr), chunk_samples, endpoint=False, dtype=np.float32)
    beat_hz = max(0.5, bpm / 60.0)

    # Chord progression steps cleanly across bars (I -> V -> vi -> IV)
    chord_ratios = ((1.0, 1.25, 1.5), (0.75, 0.9375, 1.125), (0.8333, 1.0, 1.25), (0.6667, 0.8333, 1.0))
    ratios = chord_ratios[chunk_idx % len(chord_ratios)]
    pad_l = np.zeros(chunk_samples, dtype=np.float32)
    pad_r = np.zeros(chunk_samples, dtype=np.float32)
    for idx, r in enumerate(ratios):
        freq = root_hz * r
        pad_l += (0.20 / (idx + 1)) * np.sin(2 * np.pi * freq * t)
        pad_r += (0.20 / (idx + 1)) * np.sin(2 * np.pi * (freq * 1.003) * t + 0.35)

    # Rhythmic pulse envelope
    beat_phase = (t * beat_hz) % 1.0
    pulse_env = np.exp(-5.0 * beat_phase).astype(np.float32)
    bass = 0.28 * pulse_env * np.sin(2 * np.pi * (root_hz * 0.5 * ratios[0]) * t)

    # Subtle arpeggio / texture matched to style
    arp_hz = root_hz * 2.0 * ratios[(chunk_idx + int(beat_phase[0] * 4)) % 3]
    arp = 0.14 * np.exp(-8.0 * ((t * beat_hz * 2.0) % 1.0)) * np.sin(2 * np.pi * arp_hz * t)
    dither = rng.normal(0.0, 0.002 if "lofi" not in style.lower() else 0.006, size=chunk_samples).astype(np.float32)

    left = pad_l + bass + arp + dither
    right = pad_r + bass + arp * 0.85 - dither

    # Smooth chunk fade-in on chunk 0 and fade-out on final chunk
    out = np.stack([left, right], axis=1).astype(np.float32)
    fade = min(int(0.05 * sr), chunk_samples // 4)
    if chunk_idx == 0 and fade > 0:
        out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
    if chunk_idx == total_chunks - 1 and fade > 0:
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
    return np.clip(out, -0.95, 0.95).astype(np.float32)


class MusicAndSfxService:
    """Exclusive Core-leased music synthesis & cached SFX library service."""

    def __init__(
        self,
        paths: StudioPaths,
        registry: ModelRegistry,
        cache: StudioCacheManager,
        dsp: StudioDspService,
        artifacts: ArtifactStore,
        resources: CoreResourceAdapter,
        workers: WorkerSupervisor | None = None,
    ) -> None:
        self.paths = paths
        self.registry = registry
        self.cache = cache
        self.dsp = dsp
        self.artifacts = artifacts
        self.resources = resources
        self.workers = workers
        self._lock = threading.RLock()

    def generate_sfx(
        self,
        prompt: str,
        *,
        duration_s: float = 2.0,
        seed: int = 42,
        master: bool = True,
        job_id: str = "",
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Generate or retrieve a cached stereo SFX asset mastered cleanly."""
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise StudioError("SFX prompt cannot be empty", error_code="invalid_sfx_prompt", stage="sfx", status_code=400)
        dur = max(0.25, min(30.0, float(duration_s)))
        cache_key = build_cache_key("sfx_v1", clean_prompt.lower(), round(dur, 2), int(seed), bool(master))

        cached = self.cache.get("sfx_library", cache_key)
        if cached is not None:
            pcm, sr = sf.read(str(cached.file_path), dtype="float32")
            qc = measure_audio_qc(pcm, sr)
            art = self.artifacts.register_file(
                cached.file_path,
                kind="sfx_audio",
                media_type="audio/wav",
                job_id=job_id,
                task="sfx_generate",
                model_id="studio/foley-sfx-v1",
                parameters={"prompt": clean_prompt, "duration_s": dur, "seed": seed, "cache_hit": True},
                synthetic=True,
            )
            return {
                "ok": True,
                "prompt": clean_prompt,
                "category": cached.metadata.get("category", "cached_sfx"),
                "cache_hit": True,
                "audio_path": str(cached.file_path),
                "artifact_uri": art["uri"],
                "artifact_uris": [art["uri"]],
                "qc": qc,
            }

        if cancel_event is not None and cancel_event.is_set():
            raise StudioError("Cancelled before SFX synthesis", error_code="cancelled", stage="sfx", status_code=499)

        stereo, category = _synthesize_sfx_waveform(clean_prompt, dur, seed=seed, sr=MUSIC_SAMPLE_RATE)
        out_dir = self.paths.artifacts_dir / "sfx"
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:12]
        raw_wav = out_dir / f"sfx_{tag}.wav"
        sf.write(str(raw_wav), stereo, MUSIC_SAMPLE_RATE, subtype="PCM_16")

        final_path = raw_wav
        if master:
            mastered = self.dsp.process_audio(audio_path=str(raw_wav), profile="music", job_id=job_id)
            final_path = Path(mastered["output_path"])

        final_bytes = final_path.read_bytes()
        entry = self.cache.put_bytes(
            "sfx_library",
            cache_key,
            final_bytes,
            ext=".wav",
            metadata={"prompt": clean_prompt, "category": category, "duration_s": dur},
        )
        pcm_f, sr_f = sf.read(str(entry.file_path), dtype="float32")
        qc = measure_audio_qc(pcm_f, sr_f)
        art = self.artifacts.register_file(
            entry.file_path,
            kind="sfx_audio",
            media_type="audio/wav",
            job_id=job_id,
            task="sfx_generate",
            model_id="studio/foley-sfx-v1",
            parameters={"prompt": clean_prompt, "duration_s": dur, "seed": seed, "category": category},
            synthetic=True,
        )
        return {
            "ok": True,
            "prompt": clean_prompt,
            "category": category,
            "cache_hit": False,
            "audio_path": str(entry.file_path),
            "artifact_uri": art["uri"],
            "artifact_uris": [art["uri"]],
            "qc": qc,
        }

    def generate_music(
        self,
        prompt: str,
        *,
        duration_s: float = 6.0,
        bpm: float = 96.0,
        style: str = "ambient",
        seed: int = 123,
        model_id: str = "studio/ace-step-1.5-turbo",
        vram_est_mb: int | None = None,
        exclusive: bool | None = None,
        auto_restore: bool = True,
        job_id: str = "",
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Generate music inside Core exclusive mode, evicting non-P0 workloads and restoring them afterward."""
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise StudioError("Music prompt cannot be empty", error_code="invalid_music_prompt", stage="music", status_code=400)

        dur = max(1.0, min(120.0, float(duration_s)))
        hw = self.resources.get_hardware()
        tier = str(hw.get("policy_tier") or "T1").upper()
        req_vram = int(vram_est_mb if vram_est_mb is not None else (500 if tier in {"T0", "T1"} else 1200))

        lease = self.resources.acquire_lease(
            LeaseRequest(
                task_type="music_generation",
                engine="gpu-slot",
                model=model_id,
                vram_est_mb=req_vram,
                ram_est_mb=2000,
                exclusive=exclusive,
                restorable=False,
            ),
            wait_timeout_sec=5.0,
            cancel_event=cancel_event,
        )

        evicted = list(lease.evicted_leases)
        snapshot_id = lease.snapshot_id
        t0 = time.perf_counter()
        cancelled = False

        try:
            # Determine backend mode: if full ACE-Step weights are locally ready use neural runner, else polyphonic synth
            m_info = self.registry.get_model(model_id)
            weights_ready = bool(
                m_info
                and m_info.get("state") == "READY"
                and m_info.get("local_path")
                and Path(str(m_info["local_path"])).exists()
                and self.workers is not None
            )

            out_dir = self.paths.artifacts_dir / "music"
            out_dir.mkdir(parents=True, exist_ok=True)
            tag = hashlib.sha256(f"{clean_prompt}:{dur}:{seed}:{time.time_ns()}".encode("utf-8")).hexdigest()[:12]
            raw_wav = out_dir / f"music_raw_{tag}.wav"

            neural_meta: dict[str, Any] = {}
            if weights_ready and self.workers is not None:
                import base64
                import io

                used_engine = model_id
                self.workers.load_model(
                    model_id,
                    device="cuda",
                    task_type="music_generation",
                    existing_lease_id=lease.lease_id,
                )
                inf = self.workers.infer(
                    model_id,
                    {
                        "prompt": f"{clean_prompt}, {style}" if style and style.lower() not in clean_prompt.lower() else clean_prompt,
                        "duration_s": dur,
                        "bpm": bpm,
                        "seed": seed,
                        "lyrics": "[Instrumental]",
                        "instrumental": True,
                    },
                    timeout_sec=300.0,
                    auto_load=True,
                )
                wres = inf.get("result") or {}
                pcm_raw, out_sr = sf.read(io.BytesIO(base64.b64decode(str(wres["wav_b64"]))), dtype="float32")
                pcm_arr = np.asarray(pcm_raw, dtype=np.float32)
                if pcm_arr.ndim == 1:
                    pcm_arr = np.stack([pcm_arr, pcm_arr], axis=1)
                sf.write(str(raw_wav), pcm_arr, int(out_sr), subtype="FLOAT")
                out_dur_s = round(pcm_arr.shape[0] / float(out_sr), 3)
                neural_meta = {
                    "fallback_used": False,
                    "sample_rate": int(out_sr),
                    "peak_vram_mb": int(wres.get("peak_vram_mb", 0)),
                    "quantization": wres.get("quantization"),
                    "offload_to_cpu": wres.get("offload_to_cpu"),
                    "offload_dit_to_cpu": wres.get("offload_dit_to_cpu"),
                }
            else:
                used_engine = "studio/harmonic-synth-fallback"
                rng = np.random.default_rng(seed)
                root_notes = (220.0, 246.94, 261.63, 293.66, 329.63)
                root_hz = root_notes[seed % len(root_notes)]

                chunk_sec = 0.5
                chunk_samples = int(round(chunk_sec * MUSIC_SAMPLE_RATE))
                total_chunks = max(2, int(math.ceil(dur / chunk_sec)))
                chunks: list[np.ndarray] = []

                for c_idx in range(total_chunks):
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        raise StudioError(
                            "Music generation cancelled cleanly",
                            error_code="cancelled",
                            stage="music_generation",
                            retryable=False,
                            status_code=499,
                        )
                    chunks.append(
                        _synthesize_music_chunk(
                            c_idx,
                            total_chunks,
                            chunk_samples,
                            MUSIC_SAMPLE_RATE,
                            bpm=bpm,
                            root_hz=root_hz,
                            style=style,
                            rng=rng,
                        )
                    )

                target_samples = int(round(dur * MUSIC_SAMPLE_RATE))
                raw_stereo = np.concatenate(chunks, axis=0)[:target_samples]
                sf.write(str(raw_wav), raw_stereo, MUSIC_SAMPLE_RATE, subtype="FLOAT")
                out_dur_s = round(target_samples / float(MUSIC_SAMPLE_RATE), 3)
                neural_meta = {"fallback_used": True, "sample_rate": MUSIC_SAMPLE_RATE}

            # Master through DSP music profile (-14 LUFS, -1.0 dBTP, true stereo preserved)
            dsp_res = self.dsp.process_audio(audio_path=str(raw_wav), profile="music", job_id=job_id)
            master_wav = Path(dsp_res["output_path"])
            master_art = self.artifacts.register_file(
                master_wav,
                kind="music_audio",
                media_type="audio/wav",
                job_id=job_id,
                task="music_generate",
                model_id=used_engine,
                parameters={
                    "prompt": clean_prompt,
                    "duration_s": dur,
                    "bpm": bpm,
                    "style": style,
                    "seed": seed,
                    "exclusive": lease.exclusive,
                    "evicted_leases": evicted,
                    "snapshot_id": snapshot_id,
                    **neural_meta,
                },
                synthetic=bool(neural_meta.get("fallback_used", False)),
            )

            return {
                "ok": True,
                "prompt": clean_prompt,
                "style": style,
                "bpm": bpm,
                "duration_s": out_dur_s,
                "elapsed_s": round(max(1e-4, time.perf_counter() - t0), 3),
                "tier": tier,
                "engine_used": used_engine,
                **neural_meta,
                "exclusive": lease.exclusive,
                "lease_id": lease.lease_id,
                "evicted_leases": evicted,
                "snapshot_id": snapshot_id,
                "cancelled": cancelled,
                "audio_path": str(master_wav),
                "artifact_uri": master_art["uri"],
                "artifact_uris": [master_art["uri"], *(dsp_res.get("artifact_uris") or [])],
                "qc": dsp_res["output_qc"],
            }
        finally:
            if self.workers is not None:
                try:
                    self.workers.unload_model(model_id, release_lease=False)
                except Exception:
                    pass
            _free_torch_vram()
            try:
                self.resources.release_lease(lease.lease_id, unload=True, auto_restore=auto_restore)
            except Exception:
                pass
