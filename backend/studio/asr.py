"""ASR pipeline orchestrating normalization, Silero VAD v5, chunk caching, and warm workers."""

from __future__ import annotations

import base64
import io
import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .artifacts import ArtifactStore
from .cache import StudioCacheManager, build_cache_key
from .errors import StudioError
from .model_registry import ModelRegistry
from .paths import StudioPaths
from .subtitles import segments_to_srt, segments_to_vtt, transcript_to_markdown
from .vad import (
    TARGET_SAMPLE_RATE,
    SileroVadSegmenter,
    SpeechSegment,
    load_normalized_audio_16k,
    wav_bytes_sha256,
)
from .worker_supervisor import WorkerSupervisor

DEFAULT_ASR_MODEL_ID = "studio/qwen3-asr-0.6b-int8"


class AudioTranscriber:
    """End-to-end speech-to-text coordinator backed by Core, Silero VAD v5, and warm ASR workers."""

    def __init__(
        self,
        paths: StudioPaths,
        registry: ModelRegistry,
        cache: StudioCacheManager,
        workers: WorkerSupervisor,
        artifacts: ArtifactStore,
    ) -> None:
        self.paths = paths
        self.registry = registry
        self.cache = cache
        self.workers = workers
        self.artifacts = artifacts

    def resolve_default_asr_model(self) -> str:
        """Return user/profile-selected ASR model if active, else empirically benchmarked or `DEFAULT_ASR_MODEL_ID`."""
        try:
            active_sel = self.registry.get_active_selections().get("asr") or {}
            cand = str(active_sel.get("model_id") or "").strip()
            if active_sel.get("source") == "user_selection" and cand and self.registry.get_model(cand) is not None:
                return cand
        except Exception:
            pass
        choice_file = self.paths.data_dir / "benchmarks" / "asr_default.json"
        if choice_file.is_file():
            try:
                data = json.loads(choice_file.read_text(encoding="utf-8"))
                cand = str(data.get("default_model_id") or "").strip()
                if cand and self.registry.get_model(cand) is not None:
                    return cand
            except Exception:
                pass
        try:
            resolved = self.registry.resolve_capability("asr")
            return str(resolved.get("model_id") or DEFAULT_ASR_MODEL_ID)
        except Exception:
            return DEFAULT_ASR_MODEL_ID

    def _ensure_installed(self, model_id: str) -> dict[str, Any]:
        info = self.registry.get_model(model_id)
        if info is None:
            raise StudioError(
                f"Unknown ASR model_id '{model_id}'",
                error_code="model_not_found",
                stage="asr",
                retryable=False,
                status_code=404,
            )
        if info["state"] == "NOT_INSTALLED" or not info.get("local_path") or not Path(info["local_path"]).exists():
            if info.get("staged_available") or info.get("repo_or_url", "").startswith(("http://", "https://", "file://")):
                return self.registry.install_model(model_id)
            raise StudioError(
                f"Model '{model_id}' is not installed",
                error_code="model_not_installed",
                stage="asr",
                retryable=True,
                status_code=409,
            )
        return info

    def _get_vad_segmenter(self) -> SileroVadSegmenter:
        vad_id = "studio/silero-vad-v5"
        try:
            vad_res = self.registry.resolve_capability("vad")
            vad_id = str(vad_res.get("model_id") or vad_id)
        except Exception:
            pass
        vad_info = self._ensure_installed(vad_id)
        onnx_path = Path(vad_info["local_path"]) / "silero_vad_v5.onnx"
        return SileroVadSegmenter(onnx_path)

    def _encode_wav_b64(self, samples: np.ndarray) -> str:
        buf = io.BytesIO()
        sf.write(buf, samples, TARGET_SAMPLE_RATE, format="WAV", subtype="FLOAT")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def transcribe_file(
        self,
        audio_path: Path,
        *,
        model_id: str = "auto",
        device: str = "auto",
        language: str = "",
        hotwords: str = "",
        initial_prompt: str = "",
        use_vad: bool = True,
        beam_size: int | None = None,
        word_timestamps: bool = True,
        export_formats: list[str] | None = None,
        job_id: str = "",
        source_artifact_id: str = "",
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Transcribe an audio/video file with VAD segmentation, chunk cache, and Core-leased worker."""
        t0 = time.perf_counter()
        backend_selection: dict[str, Any] | None = None
        if model_id in {"", "auto"}:
            chosen_model = self.resolve_default_asr_model()
        else:
            chosen_model = model_id
        model_info = self._ensure_installed(chosen_model)
        try:
            cap_res = self.registry.resolve_capability("asr", preferred_model_id=chosen_model, preferred_device=device)
            backend_selection = cap_res.get("backend_selection")
        except Exception:
            backend_selection = None

        samples, sr, norm_meta = load_normalized_audio_16k(audio_path, cache=self.cache)
        _ = sr
        total_duration_s = round(len(samples) / float(TARGET_SAMPLE_RATE), 3)

        if cancel_event is not None and cancel_event.is_set():
            raise StudioError("Cancelled before VAD", error_code="cancelled", stage="vad", retryable=False, status_code=499)

        vad_segments: list[SpeechSegment]
        if use_vad and len(samples) > 0:
            vad = self._get_vad_segmenter()
            vad_segments = vad.segment(samples)
            if not vad_segments and len(samples) <= 30 * TARGET_SAMPLE_RATE:
                rms = float(np.sqrt(np.mean(samples**2)))
                if rms > 0.0025:
                    vad_segments = [
                        SpeechSegment(
                            index=0,
                            start_s=0.0,
                            end_s=total_duration_s,
                            duration_s=total_duration_s,
                            samples=samples,
                        )
                    ]
        elif len(samples) > 0:
            # Fixed <=28s chunks when VAD explicitly disabled
            vad_segments = []
            step = 28 * TARGET_SAMPLE_RATE
            for idx, pos in enumerate(range(0, len(samples), step)):
                chunk = samples[pos : pos + step]
                st = round(pos / float(TARGET_SAMPLE_RATE), 3)
                en = round((pos + len(chunk)) / float(TARGET_SAMPLE_RATE), 3)
                vad_segments.append(SpeechSegment(idx, st, en, round(en - st, 3), chunk))
        else:
            vad_segments = []

        target_dev = device
        if target_dev == "auto":
            if backend_selection and backend_selection.get("selected_device") not in {None, "", "none"}:
                target_dev = str(backend_selection["selected_device"])
            else:
                target_dev = "cpu" if int(model_info.get("vram_est_mb", 0)) == 0 else "cuda"

        resolved_device = target_dev
        all_segments: list[dict[str, Any]] = []
        all_words: list[dict[str, Any]] = []
        texts: list[str] = []
        cache_hits = 0
        detected_language = language or "en"
        loaded_worker = False

        for seg in vad_segments:
            if cancel_event is not None and cancel_event.is_set():
                raise StudioError(
                    "Cancelled during ASR chunk decoding",
                    error_code="cancelled",
                    stage="asr",
                    retryable=False,
                    status_code=499,
                )

            chunk_key = build_cache_key(
                wav_bytes_sha256(seg.samples),
                chosen_model,
                target_dev,
                language,
                hotwords,
                initial_prompt,
                f"bs={beam_size or 5}",
                f"wt={bool(word_timestamps)}",
            )
            cached = self.cache.get("asr_chunks", chunk_key)
            if cached is not None:
                chunk_out = json.loads(cached.file_path.read_text(encoding="utf-8"))
                cache_hits += 1
            else:
                if not loaded_worker:
                    load_res = self.workers.load_model(
                        chosen_model,
                        device=target_dev,
                        task_type="asr",
                        load_params={"hotwords": hotwords} if hotwords else None,
                    )
                    resolved_device = str(load_res.get("device") or target_dev)
                    loaded_worker = True

                inf_payload: dict[str, Any] = {
                    "wav_b64": self._encode_wav_b64(seg.samples),
                    "language": language,
                    "hotwords": hotwords,
                    "initial_prompt": initial_prompt,
                    "word_timestamps": bool(word_timestamps),
                }
                if beam_size is not None:
                    inf_payload["beam_size"] = int(beam_size)
                inf_res = self.workers.infer(
                    chosen_model,
                    inf_payload,
                    auto_load=True,
                )
                chunk_out = dict(inf_res.get("result") or {})
                resolved_device = str(chunk_out.get("device") or resolved_device)
                self.cache.put_bytes(
                    "asr_chunks",
                    chunk_key,
                    json.dumps(chunk_out).encode("utf-8"),
                    ext=".json",
                    metadata={"model_id": chosen_model, "duration_s": seg.duration_s},
                )

            detected_language = str(chunk_out.get("language") or detected_language)
            chunk_text = str(chunk_out.get("text") or "").strip()
            if chunk_text:
                texts.append(chunk_text)

            sub_segs: list[dict[str, Any]] = [
                item for item in (chunk_out.get("segments") or []) if isinstance(item, dict)
            ]
            if not sub_segs and chunk_text:
                sub_segs = [
                    {
                        "start_s": 0.0,
                        "end_s": seg.duration_s,
                        "text": chunk_text,
                        "confidence": 1.0,
                        "words": chunk_out.get("words") or [],
                    }
                ]

            for s in sub_segs:
                st = round(seg.start_s + float(s.get("start_s", 0.0)), 3)
                en = round(min(total_duration_s, seg.start_s + float(s.get("end_s", seg.duration_s))), 3)
                shifted_words: list[dict[str, Any]] = []
                raw_words = s.get("words") or []
                if isinstance(raw_words, list):
                    for w in raw_words:
                        if not isinstance(w, dict):
                            continue
                        wd = {
                            "word": str(w.get("word") or "").strip(),
                            "start_s": round(seg.start_s + float(w.get("start_s", 0.0)), 3),
                            "end_s": round(seg.start_s + float(w.get("end_s", 0.0)), 3),
                            "probability": float(w.get("probability", 1.0)),
                        }
                        shifted_words.append(wd)
                        all_words.append(wd)
                all_segments.append(
                    {
                        "id": len(all_segments) + 1,
                        "start_s": st,
                        "end_s": max(st, en),
                        "text": str(s.get("text") or "").strip(),
                        "confidence": float(s.get("confidence", 1.0)),
                        "words": shifted_words,
                    }
                )

        elapsed_s = max(1e-4, time.perf_counter() - t0)
        transcript: dict[str, Any] = {
            "ok": True,
            "model_id": chosen_model,
            "device": resolved_device,
            "language": detected_language,
            "duration_s": total_duration_s,
            "elapsed_s": round(elapsed_s, 3),
            "rtf": round(elapsed_s / total_duration_s, 4) if total_duration_s > 0 else 0.0,
            "text": " ".join(texts).strip(),
            "segments": all_segments,
            "words": all_words,
            "vad_segments": [
                {"index": s.index, "start_s": s.start_s, "end_s": s.end_s, "duration_s": s.duration_s}
                for s in vad_segments
            ],
            "cache_hits": cache_hits,
            "normalized_cache_hit": bool(norm_meta.get("cache_hit")),
            "selected_model": chosen_model,
            "backend_selection": backend_selection,
            "artifact_uris": [],
        }

        exports = [fmt.lower() for fmt in (export_formats if export_formats is not None else ["json", "srt", "vtt", "md"])]
        if exports:
            export_dir = self.paths.artifacts_dir / "transcripts"
            export_dir.mkdir(parents=True, exist_ok=True)
            stem = f"{audio_path.stem}_{int(time.time() * 1000)}"
            parent_ids = [source_artifact_id] if source_artifact_id else []
            uris: list[str] = []

            for fmt in exports:
                if fmt == "json":
                    p = export_dir / f"{stem}.json"
                    p.write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")
                    mt = "application/json"
                elif fmt == "srt":
                    p = export_dir / f"{stem}.srt"
                    p.write_text(segments_to_srt(all_segments, include_speaker=False), encoding="utf-8")
                    mt = "application/x-subrip"
                elif fmt == "vtt":
                    p = export_dir / f"{stem}.vtt"
                    p.write_text(segments_to_vtt(all_segments, include_speaker=False), encoding="utf-8")
                    mt = "text/vtt"
                elif fmt == "md":
                    p = export_dir / f"{stem}.md"
                    p.write_text(transcript_to_markdown(transcript), encoding="utf-8")
                    mt = "text/markdown"
                else:
                    continue

                art = self.artifacts.register_file(
                    p,
                    kind=f"transcript_{fmt}",
                    media_type=mt,
                    duration_s=total_duration_s,
                    parent_ids=parent_ids,
                    job_id=job_id,
                    task="transcribe",
                    model_id=chosen_model,
                    parameters={"language": language, "device": resolved_device},
                )
                uris.append(art["uri"])

            transcript["artifact_uris"] = uris

        return transcript
