from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .asr import AsrManager
from .config import EnginePaths, load_active_profile
from .core_client import CoreClientError, JarvisCoreClient
from .jobs import JobManager, JobStateError
from .storage import AudioStorage, sha256_file, utc_now
from .telephony_codec import resample_float32
from .vad import SileroVadEndpoint


def _format_ts(ms: int) -> str:
    sec_tot = max(0.0, ms / 1000.0)
    mins = int(sec_tot // 60)
    rem = sec_tot - mins * 60
    return f"{mins:02d}:{rem:06.3f}"


def _compute_speaker_embedding(seg_16k: np.ndarray) -> np.ndarray | None:
    """
    Lightweight pure-NumPy spectral + pitch-proxy embedding for CPU fallback diarization.
    Computes log filterbank + zero-crossing + spectral centroid statistics across active frames.
    """
    if len(seg_16k) < 4000:  # < 250ms too short for reliable speaker identity
        return None
    rms = float(np.sqrt(np.mean(seg_16k * seg_16k)))
    if rms < 0.004:
        return None

    # Pre-emphasis
    emph = np.append(seg_16k[0], seg_16k[1:] - 0.97 * seg_16k[:-1])
    frame_len = 512
    hop = 256
    win = np.hanning(frame_len).astype(np.float32)

    specs: list[np.ndarray] = []
    zcrs: list[float] = []
    for i in range(0, len(emph) - frame_len + 1, hop):
        fr = emph[i : i + frame_len]
        fr_rms = float(np.sqrt(np.mean(fr * fr)))
        if fr_rms < rms * 0.25:
            continue
        mag = np.abs(np.fft.rfft(fr * win)) + 1e-6
        # Pool into 20 log-spaced frequency bands up to ~6.5 kHz (out of 257 bins for 8 kHz Nyquist)
        edges = np.unique(np.round(np.geomspace(2, 210, 21)).astype(int))
        bands = [float(np.log(np.mean(mag[edges[b] : max(edges[b] + 1, edges[b + 1])]))) for b in range(len(edges) - 1)]
        specs.append(np.asarray(bands, dtype=np.float32))
        zc = float(np.mean(np.abs(np.diff(np.signbit(fr)))))
        zcrs.append(zc)

    if len(specs) < 3:
        return None
    mat = np.vstack(specs)
    mean_spec = np.mean(mat, axis=0)
    mean_spec = mean_spec - np.mean(mean_spec)
    std_spec = np.std(mat, axis=0)

    # Autocorrelation pitch proxy across voiced frames (75 Hz .. 350 Hz -> lag 45 .. 213 at 16 kHz)
    pitches: list[float] = []
    for i in range(0, len(seg_16k) - 640 + 1, 320):
        fr = seg_16k[i : i + 640]
        fr_rms = float(np.sqrt(np.mean(fr * fr)))
        if fr_rms < rms * 0.5:
            continue
        fr0 = fr - np.mean(fr)
        ac = np.correlate(fr0, fr0, mode="full")[len(fr0) - 1 :]
        if ac[0] <= 1e-8:
            continue
        slice_ac = ac[45:214]
        lag = int(np.argmax(slice_ac)) + 45
        if slice_ac[lag - 45] / ac[0] > 0.35:
            pitches.append(16000.0 / float(lag))
    med_pitch = float(np.median(pitches)) if pitches else 155.0
    pitch_feat = (med_pitch - 155.0) / 55.0

    zcr_feat = np.asarray([np.mean(zcrs) * 4.0, np.std(zcrs) * 4.0, pitch_feat * 1.8], dtype=np.float32)
    vec = np.concatenate([mean_spec, 0.35 * std_spec, zcr_feat])
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-8 else None


def _cluster_embeddings(embs: list[np.ndarray | None], cosine_threshold: float = 0.90) -> list[str]:
    """Online greedy centroid clustering returning SPEAKER_00.. or 'speaker_unknown'."""
    centroids: list[np.ndarray] = []
    counts: list[int] = []
    labels: list[str] = []

    for emb in embs:
        if emb is None:
            labels.append("speaker_unknown")
            continue
        if not centroids:
            centroids.append(emb.copy())
            counts.append(1)
            labels.append("SPEAKER_00")
            continue

        sims = [float(np.dot(emb, c)) for c in centroids]
        best_idx = int(np.argmax(sims))
        if sims[best_idx] >= cosine_threshold:
            n = counts[best_idx]
            updated = (centroids[best_idx] * n + emb) / float(n + 1)
            norm = float(np.linalg.norm(updated))
            centroids[best_idx] = updated / norm if norm > 1e-8 else updated
            counts[best_idx] = n + 1
            labels.append(f"SPEAKER_{best_idx:02d}")
        else:
            new_idx = len(centroids)
            centroids.append(emb.copy())
            counts.append(1)
            labels.append(f"SPEAKER_{new_idx:02d}")

    return labels


def _read_audio_preserve_channels(path: Path) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Read audio cleanly preserving channel layout (float32 shape=(samples, channels))."""
    try:
        info = sf.info(str(path))
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        meta = {
            "sample_rate": int(sr),
            "channels": int(data.shape[1]),
            "duration_s": round(len(data) / float(sr), 3),
            "format": info.format,
            "subtype": info.subtype,
        }
        return data, int(sr), meta
    except Exception as sf_exc:
        # Fallback to PyAV if installed cleanly for MP3/M4A formats
        try:
            import av  # type: ignore

            container = av.open(str(path))
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if not stream:
                raise RuntimeError("No audio stream in container")
            frames = []
            sr = int(stream.rate or 16000)
            for frame in container.decode(audio=0):
                arr = frame.to_ndarray().astype(np.float32)
                if arr.ndim == 2:
                    arr = arr.T
                else:
                    arr = arr.reshape(-1, 1)
                frames.append(arr)
            data = np.vstack(frames) if frames else np.zeros((1, 1), dtype=np.float32)
            max_abs = float(np.max(np.abs(data))) if data.size else 1.0
            if max_abs > 1.5:
                data = data / 32768.0
            return data, sr, {
                "sample_rate": sr,
                "channels": int(data.shape[1]),
                "duration_s": round(len(data) / float(sr), 3),
                "format": path.suffix.lstrip(".").upper() or "AUDIO",
                "subtype": "pyav_decoded",
            }
        except Exception:
            raise RuntimeError(f"Unsupported or unreadable audio file '{path.name}': {sf_exc}")


def _should_separate_stereo_channels(data: np.ndarray) -> bool:
    """Detect if stereo channels contain independent speakers rather than identical dual-mono."""
    if data.ndim != 2 or data.shape[1] != 2 or len(data) < 1600:
        return False
    c0 = data[:, 0]
    c1 = data[:, 1]
    e0 = float(np.sqrt(np.mean(c0 * c0)))
    e1 = float(np.sqrt(np.mean(c1 * c1)))
    if max(e0, e1) < 1e-5:
        return False
    # Check normalized dot correlation across active samples
    denom = float(np.linalg.norm(c0) * np.linalg.norm(c1))
    corr = float(np.dot(c0, c1) / denom) if denom > 1e-8 else 1.0
    # Dual-mono or lightly panned studio audio has corr > 0.85; split-channel interviews/calls < 0.65
    return abs(corr) < 0.65


class MeetingTranscriber:
    """Hardware-adaptive asynchronous meeting transcription and speaker diarization engine."""

    def __init__(
        self,
        paths: EnginePaths,
        storage: AudioStorage,
        core: JarvisCoreClient,
        asr: AsrManager,
        jobs: JobManager,
    ) -> None:
        self.paths = paths
        self.storage = storage
        self.core = core
        self.asr = asr
        self.jobs = jobs

    def _meeting_python(self) -> Path:
        return self.paths.module_root / ".venv-meeting" / "Scripts" / "python.exe"

    def _moss_ready(self) -> bool:
        mdir = self.paths.models_audio_root / "diarization" / "moss-transcribe-diarize"
        return bool(self._meeting_python().is_file() and mdir.is_dir() and (mdir / ".installed.json").is_file())

    def _model_revision(self, model_id: str) -> str:
        cat_path = self.paths.module_root / "config" / "models_catalog.json"
        if not cat_path.is_file():
            return "local"
        data = json.loads(cat_path.read_text(encoding="utf-8"))
        for m in data.get("models", []):
            if m.get("id") == model_id:
                return str(m.get("revision") or "local")
        return "local"

    def _vad_extract_segments(self, audio_16k: np.ndarray, *, channel_idx: int | None) -> list[dict[str, Any]]:
        """Extract precise millisecond-aligned speech chunks via Silero VAD v5."""
        vad_path = self.paths.models_audio_root / "vad" / "silero-vad-v5" / "silero_vad_v5.onnx"
        vad = SileroVadEndpoint(
            vad_path,
            sample_rate=16000,
            threshold=0.45,
            min_silence_duration=0.45,
            min_speech_duration=0.22,
            max_speech_duration=28.0,
        )
        raw_vad = vad._vad
        chunk = 512
        # Walk raw frames to preserve exact sample-offset timestamps cleanly
        out: list[dict[str, Any]] = []
        pad = np.zeros(chunk - (len(audio_16k) % chunk) if len(audio_16k) % chunk else 0, dtype=np.float32)
        padded = np.concatenate([audio_16k, pad, np.zeros(16000, dtype=np.float32)])
        raw_vad.reset()
        for i in range(0, len(padded), chunk):
            raw_vad.accept_waveform(padded[i : i + chunk])
            while not raw_vad.empty():
                seg = raw_vad.front
                samples = np.asarray(seg.samples, dtype=np.float32)
                start_sample = int(getattr(seg, "start", 0))
                raw_vad.pop()
                start_ms = max(0, int(round(start_sample * 1000.0 / 16000.0)))
                dur_ms = max(1, int(round(len(samples) * 1000.0 / 16000.0)))
                out.append(
                    {
                        "start_ms": start_ms,
                        "end_ms": min(int(round(len(audio_16k) * 1000.0 / 16000.0)) + 250, start_ms + dur_ms),
                        "samples": samples,
                        "channel": channel_idx,
                    }
                )
        raw_vad.flush()
        while not raw_vad.empty():
            seg = raw_vad.front
            samples = np.asarray(seg.samples, dtype=np.float32)
            start_sample = int(getattr(seg, "start", 0))
            raw_vad.pop()
            start_ms = max(0, int(round(start_sample * 1000.0 / 16000.0)))
            dur_ms = max(1, int(round(len(samples) * 1000.0 / 16000.0)))
            out.append(
                {
                    "start_ms": start_ms,
                    "end_ms": start_ms + dur_ms,
                    "samples": samples,
                    "channel": channel_idx,
                }
            )
        return out

    def _run_moss_worker(self, norm_wav: Path) -> list[dict[str, Any]]:
        mdir = self.paths.models_audio_root / "diarization" / "moss-transcribe-diarize"
        with tempfile.TemporaryDirectory(prefix="jarvis_moss_") as tmp:
            req_f = Path(tmp) / "req.json"
            out_f = Path(tmp) / "out.json"
            req_f.write_text(json.dumps({"model_dir": str(mdir), "audio_path": str(norm_wav)}), encoding="utf-8")
            proc = subprocess.run(
                [str(self._meeting_python()), "-m", "app.meeting_worker", "--request", str(req_f), "--output", str(out_f)],
                cwd=str(self.paths.module_root),
                capture_output=True,
                text=True,
                timeout=1800,
            )
            if proc.returncode != 0 or not out_f.is_file():
                raise RuntimeError(f"MOSS-Transcribe-Diarize worker failed: {proc.stderr or proc.stdout}")
            return json.loads(out_f.read_text(encoding="utf-8")).get("segments", [])

    def _mark_overlaps(self, segments: list[dict[str, Any]]) -> None:
        segments.sort(key=lambda s: (s["start_ms"], s["end_ms"]))
        for i in range(len(segments)):
            for j in range(i + 1, len(segments)):
                if segments[j]["start_ms"] >= segments[i]["end_ms"]:
                    break
                if "overlap" not in segments[i]["flags"]:
                    segments[i]["flags"].append("overlap")
                if "overlap" not in segments[j]["flags"]:
                    segments[j]["flags"].append("overlap")

    def _render_markdown(self, pkg: dict[str, Any]) -> str:
        lines = [
            f"# Meeting Transcript — {pkg['job_id']}",
            "",
            f"- **Source Audio:** `{pkg['source_audio_uri']}`",
            f"- **SHA-256:** `{pkg['source_sha256']}`",
            f"- **Duration:** `{pkg['audio_metadata'].get('duration_s')}s` | **Channels:** `{pkg['audio_metadata'].get('channels')}` ({pkg['audio_metadata'].get('channel_strategy')})",
            f"- **ASR / Diarizer:** `{pkg['models'].get('asr_model')}` / `{pkg['models'].get('diarizer_model')}`",
            f"- **Speakers Detected:** {', '.join(pkg.get('speakers') or [])}",
            "",
            "---",
            "",
        ]
        smap = pkg.get("speaker_map") or {}
        for seg in pkg.get("segments") or []:
            label = smap.get(seg["speaker_id"], seg["speaker_id"])
            flags = f" `[{', '.join(seg['flags'])}]`" if seg.get("flags") else ""
            lines.append(
                f"- **[{_format_ts(seg['start_ms'])} - {_format_ts(seg['end_ms'])}] {label}**{flags}: {seg['text']}"
            )
        return "\n".join(lines) + "\n"

    def submit_meeting_job(
        self,
        *,
        audio_uri_or_path: str,
        language: str = "en",
        channel_mode: str = "auto",
        asr_model: str | None = None,
        exclusive_gpu: bool | None = None,
    ) -> dict[str, Any]:
        src_path = self.storage.resolve_uri_to_path(audio_uri_or_path)
        prof = load_active_profile(self.paths)
        prof_name = prof.get("selected_profile", "laptop_6gb")
        mt_cfg = prof.get("meeting_diarization") or {}

        # Preserve & register source URI if caller provided raw path without modifying original
        if (audio_uri_or_path or "").strip().startswith("audio://"):
            source_uri = audio_uri_or_path.strip()
            src_hash = sha256_file(src_path)
        else:
            src_hash = sha256_file(src_path)
            art = self.storage.register_artifact(
                src_path,
                kind="meeting_source_audio",
                metadata={"original_filename": src_path.name},
                uri_namespace="meetings",
            )
            source_uri = art["uri"]

        use_exclusive = bool(mt_cfg.get("exclusive", True)) if exclusive_gpu is None else bool(exclusive_gpu)

        def _worker(job_id: str, cancel_ev: threading.Event) -> dict[str, Any]:
            job_dir = self.paths.jobs_dir / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            lease_id = ""
            try:
                self.jobs.update_progress(job_id, status="waiting_for_resources", progress=0.05)
                if self.core.health():
                    try:
                        lease = self.core.acquire(
                            module="audio-meeting-diarize",
                            engine="gpu-slot",
                            model="moss-transcribe-diarize" if self._moss_ready() else (asr_model or self.asr.default_model_id()),
                            domain="audio",
                            vram_est_mb=3200 if self._moss_ready() else 0,
                            ram_est_mb=1800,
                            priority=60,
                            exclusive=use_exclusive,
                            ttl_sec=1800,
                        )
                        lease_id = lease.get("lease_id", "")
                    except CoreClientError as exc:
                        raise JobStateError("needs_user_action", f"{exc.code}: {exc}") from exc

                if cancel_ev.is_set():
                    raise JobStateError("cancelled", "Cancelled before loading audio")

                self.jobs.update_progress(job_id, status="loading_model", progress=0.12)
                data, sr, audio_meta = _read_audio_preserve_channels(src_path)

                mode_clean = (channel_mode or "auto").strip().lower()
                if mode_clean == "separate_channels" and data.shape[1] >= 2:
                    separate = True
                    strategy = "separate_channels_forced"
                elif mode_clean == "mix_mono" or data.shape[1] == 1:
                    separate = False
                    strategy = "mono_mixed"
                else:
                    separate = _should_separate_stereo_channels(data)
                    strategy = "separate_channels_auto" if separate else "stereo_downmixed_high_correlation"
                audio_meta["channel_strategy"] = strategy
                audio_meta["source_filename"] = src_path.name

                segments: list[dict[str, Any]] = []
                used_asr = asr_model or self.asr.default_model_id()
                used_diarizer = "silero_vad+spectral_cluster"

                if self._moss_ready() and not separate:
                    used_diarizer = "moss-transcribe-diarize"
                    used_asr = "moss-transcribe-diarize"
                    mono_16k = resample_float32(np.mean(data, axis=1), sr, 16000)
                    norm_wav = job_dir / "norm_16k.wav"
                    sf.write(str(norm_wav), mono_16k, 16000)
                    self.jobs.update_progress(job_id, status="running", progress=0.35, selected_model=used_diarizer)
                    segments = self._run_moss_worker(norm_wav)
                else:
                    self.asr.warmup(used_asr)
                    self.jobs.update_progress(job_id, status="running", progress=0.25, selected_model=used_asr)

                    raw_chunks: list[dict[str, Any]] = []
                    if separate:
                        for ch_idx in range(min(2, data.shape[1])):
                            ch_16k = resample_float32(data[:, ch_idx], sr, 16000)
                            norm_ch = job_dir / f"norm_ch{ch_idx}_16k.wav"
                            sf.write(str(norm_ch), ch_16k, 16000)
                            raw_chunks.extend(self._vad_extract_segments(ch_16k, channel_idx=ch_idx))
                    else:
                        mono = np.mean(data, axis=1) if data.ndim > 1 else data.reshape(-1)
                        mono_16k = resample_float32(mono, sr, 16000)
                        norm_wav = job_dir / "norm_16k.wav"
                        sf.write(str(norm_wav), mono_16k, 16000)
                        raw_chunks.extend(self._vad_extract_segments(mono_16k, channel_idx=None))

                    if not separate:
                        embs = [_compute_speaker_embedding(c["samples"]) for c in raw_chunks]
                        spk_labels = _cluster_embeddings(embs)
                    else:
                        spk_labels = [f"SPEAKER_{c['channel']:02d}" for c in raw_chunks]

                    total = max(1, len(raw_chunks))
                    for idx, (chunk_info, spk) in enumerate(zip(raw_chunks, spk_labels)):
                        if cancel_ev.is_set():
                            raise JobStateError("cancelled", "Cancelled during segment transcription")

                        seg_samples = chunk_info["samples"]
                        rms = float(np.sqrt(np.mean(seg_samples * seg_samples))) if len(seg_samples) else 0.0
                        flags: list[str] = []
                        if spk == "speaker_unknown":
                            flags.append("speaker_unknown")

                        if rms < 0.005:
                            text = "[unintelligible]"
                            flags.append("noise")
                            flags.append("unintelligible")
                        else:
                            asr_out = self.asr.transcribe_array(seg_samples, 16000, model_id=used_asr, language=language)
                            text = asr_out.text.strip()
                            if not text:
                                text = "[unintelligible]"
                                flags.append("unintelligible")

                        segments.append(
                            {
                                "segment_id": f"seg_{idx + 1:06d}",
                                "start_ms": chunk_info["start_ms"],
                                "end_ms": chunk_info["end_ms"],
                                "speaker_id": spk,
                                "text": text,
                                "language": language,
                                "confidence": None,
                                "confidence_status": "model_confidence_unavailable",
                                "flags": flags,
                                "channel": chunk_info["channel"],
                            }
                        )
                        prog = 0.25 + 0.65 * ((idx + 1) / float(total))
                        self.jobs.update_progress(job_id, progress=round(prog, 2))

                self._mark_overlaps(segments)
                # Re-number sequentially by start_ms after overlap detection
                for idx, seg in enumerate(segments):
                    seg["segment_id"] = f"seg_{idx + 1:06d}"

                if cancel_ev.is_set():
                    raise JobStateError("cancelled", "Cancelled before finalising")

                self.jobs.update_progress(job_id, status="finalising", progress=0.95)
                speakers = sorted({s["speaker_id"] for s in segments})
                pkg = {
                    "job_id": job_id,
                    "source_audio_uri": source_uri,
                    "source_sha256": src_hash,
                    "audio_metadata": audio_meta,
                    "models": {
                        "vad_model": "silero-vad-v5",
                        "asr_model": used_asr,
                        "asr_revision": self._model_revision(used_asr),
                        "diarizer_model": used_diarizer,
                        "diarizer_revision": self._model_revision(used_diarizer),
                    },
                    "speakers": speakers,
                    "speaker_map": {},
                    "correction_history": [],
                    "segments": segments,
                    "created_utc": utc_now(),
                }

                json_path = job_dir / "transcript.json"
                json_path.write_text(json.dumps(pkg, indent=2, ensure_ascii=False), encoding="utf-8")
                json_art = self.storage.register_artifact(
                    json_path,
                    kind="meeting_transcript_json",
                    metadata={"job_id": job_id, "speakers": speakers, "segments_count": len(segments)},
                    artifact_id=f"{job_id}_json",
                    uri_namespace="jobs",
                )

                md_path = job_dir / "transcript.md"
                md_path.write_text(self._render_markdown(pkg), encoding="utf-8")
                md_art = self.storage.register_artifact(
                    md_path,
                    kind="meeting_transcript_md",
                    metadata={"job_id": job_id, "speakers": speakers},
                    artifact_id=f"{job_id}_md",
                    uri_namespace="jobs",
                )

                return {
                    "model_id": used_diarizer,
                    "asr_model": used_asr,
                    "speakers": speakers,
                    "segments_count": len(segments),
                    "channel_strategy": strategy,
                    "artifact_uris": [json_art["uri"], md_art["uri"]],
                    "transcript_json_uri": json_art["uri"],
                    "transcript_md_uri": md_art["uri"],
                    "source_audio_uri": source_uri,
                    "source_sha256": src_hash,
                }
            finally:
                if lease_id and self.core.health():
                    self.core.release(lease_id=lease_id, unload=False)

        return self.jobs.submit(
            task_type="meeting_transcribe",
            resource_profile=prof_name,
            input_data={
                "source_audio_uri": source_uri,
                "language": language,
                "channel_mode": channel_mode,
                "exclusive_gpu": use_exclusive,
            },
            fn=_worker,
        )

    def get_transcript(self, job_id: str) -> dict[str, Any]:
        job = self.jobs.status(job_id)
        if not job:
            raise KeyError(f"Unknown meeting job: {job_id}")
        if job["status"] != "completed" or not job.get("result"):
            raise ValueError(f"Meeting job {job_id} is '{job['status']}', transcript not finalized")
        json_uri = job["result"]["transcript_json_uri"]
        p = self.storage.resolve_uri_to_path(json_uri)
        return json.loads(p.read_text(encoding="utf-8"))

    def update_speaker_map(self, job_id: str, speaker_map: dict[str, str], *, note: str = "") -> dict[str, Any]:
        pkg = self.get_transcript(job_id)
        job = self.jobs.status(job_id)
        json_uri = job["result"]["transcript_json_uri"]
        md_uri = job["result"]["transcript_md_uri"]
        json_path = self.storage.resolve_uri_to_path(json_uri)
        md_path = self.storage.resolve_uri_to_path(md_uri)

        clean_map = dict(pkg.get("speaker_map") or {})
        for k, v in (speaker_map or {}).items():
            if str(k).strip() and str(v).strip():
                clean_map[str(k).strip()] = str(v).strip()

        pkg["speaker_map"] = clean_map
        pkg.setdefault("correction_history", []).append(
            {"type": "speaker_map_update", "speaker_map": clean_map, "note": note, "updated_utc": utc_now()}
        )
        json_path.write_text(json.dumps(pkg, indent=2, ensure_ascii=False), encoding="utf-8")
        md_path.write_text(self._render_markdown(pkg), encoding="utf-8")
        return pkg
