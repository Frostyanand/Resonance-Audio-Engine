"""First-Class Versioned DAG Pipeline Engine with Checkpointing, Resume, Retry & 10 Templates."""

from __future__ import annotations

import concurrent.futures
import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import soundfile as sf
import yaml

from .artifacts import utc_now_iso
from .db import StudioDatabase
from .errors import StudioError
from .model_registry import ModelRegistry
from .planner import ExecutionPlan, ExecutionPlanner, PlannedStage, topological_layers
from .vad import TARGET_SAMPLE_RATE, load_normalized_audio_16k


@dataclass(frozen=True)
class StageContract:
    """Common schema/capability declaration implemented by every pipeline stage type."""

    stage_type: str
    required_capability: str
    input_schema: dict[str, str]
    output_schema: dict[str, str]
    deterministic: bool = False
    supports_streaming: bool = False
    retryable: bool = True
    cancellable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


STAGE_CONTRACTS: dict[str, StageContract] = {
    "extract_audio": StageContract(
        "extract_audio",
        "audio_mastering",
        {"media_path": "string"},
        {"audio_path": "string", "duration_s": "float"},
        deterministic=True,
    ),
    "vad": StageContract(
        "vad",
        "vad",
        {"audio_path": "string"},
        {"speech_segments": "list", "speech_ratio": "float", "audio_path": "string"},
        deterministic=True,
        supports_streaming=True,
    ),
    "enhance": StageContract(
        "enhance",
        "speech_enhancement",
        {"audio_path": "string", "profile": "string?"},
        {"output_path": "string", "artifact_uris": "list", "output_qc": "object"},
        deterministic=True,
    ),
    "asr": StageContract(
        "asr",
        "asr",
        {"audio_path": "string", "model_id": "string?"},
        {"text": "string", "segments": "list", "artifact_uris": "list"},
        supports_streaming=True,
    ),
    "diarize": StageContract(
        "diarize",
        "diarization",
        {"audio_path": "string", "num_speakers": "int?"},
        {"diarization_id": "string", "turns": "list", "segments": "list", "summary": "object"},
    ),
    "stem_separate": StageContract(
        "stem_separate",
        "source_separation",
        {"audio_path": "string", "model_name": "string?"},
        {"stems": "object", "artifact_uris": "list"},
    ),
    "translate": StageContract(
        "translate",
        "translation",
        {"text": "string", "glossary": "object?"},
        {"translated_text": "string", "target_language": "string"},
        deterministic=True,
    ),
    "tts": StageContract(
        "tts",
        "tts",
        {"text": "string", "voice_id": "string?"},
        {"audio_path": "string", "duration_s": "float", "artifact_uris": "list"},
        supports_streaming=True,
    ),
    "sfx_generate": StageContract(
        "sfx_generate",
        "sfx_generation",
        {"prompt": "string", "duration_s": "float?"},
        {"audio_path": "string", "artifact_uris": "list"},
        deterministic=True,
    ),
    "music_generate": StageContract(
        "music_generate",
        "music_generation",
        {"prompt": "string", "duration_s": "float?"},
        {"output_path": "string", "artifact_uris": "list"},
    ),
    "dub_mix": StageContract(
        "dub_mix",
        "dubbing",
        {"media_path": "string", "target_language": "string?"},
        {"output_path": "string", "artifact_uris": "list", "sync_report": "object"},
    ),
    "audiobook_render": StageContract(
        "audiobook_render",
        "audiobook_generation",
        {"script_text": "string", "export_m4b": "bool?"},
        {"audio_path": "string", "chapters": "list", "artifact_uris": "list"},
    ),
    "master": StageContract(
        "master",
        "audio_mastering",
        {"audio_path": "string", "profile": "string?"},
        {"output_path": "string", "artifact_uris": "list", "output_qc": "object"},
        deterministic=True,
    ),
}


PREBUILT_PIPELINE_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "pipeline_id": "tpl_audio_transcription",
        "name": "Audio Transcription",
        "description": "Silero VAD segmentation followed by hardware-selected ASR transcription.",
        "version": "1.0.0",
        "is_template": True,
        "input_schema": {"audio_path": "string"},
        "output_schema": {"text": "string", "segments": "list"},
        "retry_policy": {"max_attempts": 2},
        "timeout_sec": 300,
        "artifact_retention": "keep_all",
        "stages": [
            {"stage_id": "vad", "stage_type": "vad", "depends_on": []},
            {"stage_id": "transcribe", "stage_type": "asr", "depends_on": ["vad"]},
        ],
    },
    {
        "pipeline_id": "tpl_transcription_diarization",
        "name": "Transcription + Diarization",
        "description": "Multi-speaker meeting transcription, neural diarization, and Markdown/SRT export.",
        "version": "1.0.0",
        "is_template": True,
        "input_schema": {"audio_path": "string"},
        "output_schema": {"segments": "list", "summary": "object"},
        "retry_policy": {"max_attempts": 1},
        "timeout_sec": 600,
        "artifact_retention": "keep_all",
        "stages": [
            {"stage_id": "vad", "stage_type": "vad", "depends_on": []},
            {"stage_id": "diarize", "stage_type": "diarize", "depends_on": ["vad"]},
        ],
    },
    {
        "pipeline_id": "tpl_enhance_transcription",
        "name": "Speech Enhancement + Transcription",
        "description": "GTCRN speech denoising followed by ASR transcription on cleaned speech.",
        "version": "1.0.0",
        "is_template": True,
        "input_schema": {"audio_path": "string"},
        "output_schema": {"text": "string", "output_path": "string"},
        "retry_policy": {"max_attempts": 2},
        "timeout_sec": 300,
        "artifact_retention": "keep_all",
        "stages": [
            {"stage_id": "denoise", "stage_type": "enhance", "depends_on": [], "parameters": {"profile": "denoise_raw"}},
            {"stage_id": "transcribe", "stage_type": "asr", "depends_on": ["denoise"]},
        ],
    },
    {
        "pipeline_id": "tpl_audio_separation",
        "name": "Audio Stem Separation",
        "description": "Demucs HTDemucs stem separation into vocals, drums, bass, other & instrumental.",
        "version": "1.0.0",
        "is_template": True,
        "input_schema": {"audio_path": "string"},
        "output_schema": {"stems": "object"},
        "retry_policy": {"max_attempts": 1},
        "timeout_sec": 600,
        "artifact_retention": "keep_all",
        "stages": [
            {"stage_id": "separate", "stage_type": "stem_separate", "depends_on": [], "parameters": {"model_name": "htdemucs"}},
        ],
    },
    {
        "pipeline_id": "tpl_video_dubbing",
        "name": "Video Dubbing",
        "description": "Audio extraction, speaker-cast dubbing, time-fitting, ducked bed mix & muxing.",
        "version": "1.0.0",
        "is_template": True,
        "input_schema": {"media_path": "string"},
        "output_schema": {"output_path": "string", "sync_report": "object"},
        "retry_policy": {"max_attempts": 1},
        "timeout_sec": 900,
        "artifact_retention": "keep_all",
        "stages": [
            {"stage_id": "extract", "stage_type": "extract_audio", "depends_on": []},
            {"stage_id": "dub", "stage_type": "dub_mix", "depends_on": ["extract"]},
        ],
    },
    {
        "pipeline_id": "tpl_audiobook_generation",
        "name": "Audiobook Generation",
        "description": "Chapterized script rendering with broadcast ACX mastering.",
        "version": "1.0.0",
        "is_template": True,
        "input_schema": {"script_text": "string"},
        "output_schema": {"audio_path": "string", "chapters": "list"},
        "retry_policy": {"max_attempts": 1},
        "timeout_sec": 1200,
        "artifact_retention": "keep_all",
        "stages": [
            {"stage_id": "render_book", "stage_type": "audiobook_render", "depends_on": []},
            {"stage_id": "master_book", "stage_type": "master", "depends_on": ["render_book"], "parameters": {"profile": "narration"}},
        ],
    },
    {
        "pipeline_id": "tpl_realtime_conversation",
        "name": "Real-Time Turn Processing",
        "description": "Low-latency VAD -> ASR -> TTS response pipeline.",
        "version": "1.0.0",
        "is_template": True,
        "input_schema": {"audio_path": "string"},
        "output_schema": {"text": "string", "audio_path": "string"},
        "retry_policy": {"max_attempts": 1},
        "timeout_sec": 120,
        "artifact_retention": "keep_outputs",
        "stages": [
            {"stage_id": "vad", "stage_type": "vad", "depends_on": []},
            {"stage_id": "asr", "stage_type": "asr", "depends_on": ["vad"]},
            {"stage_id": "reply_tts", "stage_type": "tts", "depends_on": ["asr"]},
        ],
    },
    {
        "pipeline_id": "tpl_music_mastering",
        "name": "Music Generation + Mastering",
        "description": "ACE-Step 1.5 neural music generation followed by stereo loudness mastering.",
        "version": "1.0.0",
        "is_template": True,
        "input_schema": {"prompt": "string"},
        "output_schema": {"output_path": "string", "output_qc": "object"},
        "retry_policy": {"max_attempts": 1},
        "timeout_sec": 900,
        "artifact_retention": "keep_all",
        "stages": [
            {"stage_id": "compose", "stage_type": "music_generate", "depends_on": [], "concurrency_policy": "exclusive"},
            {"stage_id": "master_music", "stage_type": "master", "depends_on": ["compose"], "parameters": {"profile": "music"}},
        ],
    },
    {
        "pipeline_id": "tpl_speech_translation",
        "name": "Speech Translation & Synthesis",
        "description": "Transcribe speech, apply domain glossary/translation, and synthesize speech.",
        "version": "1.0.0",
        "is_template": True,
        "input_schema": {"audio_path": "string"},
        "output_schema": {"translated_text": "string", "audio_path": "string"},
        "retry_policy": {"max_attempts": 2},
        "timeout_sec": 300,
        "artifact_retention": "keep_all",
        "stages": [
            {"stage_id": "asr", "stage_type": "asr", "depends_on": []},
            {"stage_id": "translate", "stage_type": "translate", "depends_on": ["asr"]},
            {"stage_id": "speak", "stage_type": "tts", "depends_on": ["translate"]},
        ],
    },
    {
        "pipeline_id": "tpl_voice_processing",
        "name": "Voice Processing & Mastering",
        "description": "Speech enhancement plus broadcast vocal normalization & QC.",
        "version": "1.0.0",
        "is_template": True,
        "input_schema": {"audio_path": "string"},
        "output_schema": {"output_path": "string", "output_qc": "object"},
        "retry_policy": {"max_attempts": 2},
        "timeout_sec": 300,
        "artifact_retention": "keep_all",
        "stages": [
            {"stage_id": "clean", "stage_type": "enhance", "depends_on": [], "parameters": {"profile": "denoise_raw"}},
            {"stage_id": "master", "stage_type": "master", "depends_on": ["clean"], "parameters": {"profile": "conversation"}},
        ],
    },
)


def validate_pipeline_spec(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate versioned pipeline structure, stage contracts, and acyclic dependencies."""
    if not isinstance(raw, dict):
        raise StudioError("Pipeline spec must be an object", error_code="invalid_pipeline_spec", stage="pipeline", status_code=400)
    pid = str(raw.get("pipeline_id") or f"pipe_{uuid.uuid4().hex[:10]}").strip()
    name = str(raw.get("name") or pid).strip()
    stages = list(raw.get("stages") or [])
    if not stages:
        raise StudioError("Pipeline must define at least one stage", error_code="empty_pipeline", stage="pipeline", status_code=400)
    for st in stages:
        if not isinstance(st, dict):
            raise StudioError("Stage entry must be an object", error_code="invalid_pipeline_spec", stage="pipeline", status_code=400)
        stype = str(st.get("stage_type") or "").strip().lower()
        if stype not in STAGE_CONTRACTS:
            raise StudioError(
                f"Unknown stage_type '{stype}'; expected one of {sorted(STAGE_CONTRACTS)}",
                error_code="unknown_stage_type",
                stage="pipeline",
                status_code=400,
            )
    try:
        topological_layers(stages)
    except ValueError as exc:
        raise StudioError(str(exc), error_code="invalid_pipeline_dag", stage="pipeline", status_code=400) from exc

    return {
        "pipeline_id": pid,
        "name": name,
        "description": str(raw.get("description") or ""),
        "version": str(raw.get("version") or "1.0.0"),
        "is_template": bool(raw.get("is_template", False)),
        "input_schema": dict(raw.get("input_schema") or {}),
        "output_schema": dict(raw.get("output_schema") or {}),
        "retry_policy": dict(raw.get("retry_policy") or {"max_attempts": 1}),
        "timeout_sec": int(raw.get("timeout_sec") or 600),
        "artifact_retention": str(raw.get("artifact_retention") or "keep_all"),
        "stages": stages,
    }


class PipelineEngine:
    """Persistent DAG pipeline manager with resource-aware planning, parallel scheduling, checkpoints & resume."""

    def __init__(
        self,
        db: StudioDatabase,
        registry: ModelRegistry,
        *,
        asr_service: Any | None = None,
        tts_service: Any | None = None,
        dsp_service: Any | None = None,
        diarization_service: Any | None = None,
        music_service: Any | None = None,
        dubbing_service: Any | None = None,
        remote_executor: Callable[[PlannedStage, dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.db = db
        self.registry = registry
        self.planner = ExecutionPlanner(registry)
        self.asr = asr_service
        self.tts = tts_service
        self.dsp = dsp_service
        self.diarization = diarization_service
        self.music = music_service
        self.dubbing = dubbing_service
        self.remote_executor = remote_executor
        self._lock = threading.RLock()
        self._active_cancels: dict[str, threading.Event] = {}
        self._seed_templates()

    def _seed_templates(self) -> None:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            for tpl in PREBUILT_PIPELINE_TEMPLATES:
                conn.execute(
                    """
                    INSERT INTO studio_pipelines (
                        pipeline_id, name, description, version, is_template, spec_json, created_utc, updated_utc
                    ) VALUES (?, ?, ?, ?, 1, ?, ?, ?)
                    ON CONFLICT(pipeline_id) DO UPDATE SET
                        name = excluded.name,
                        description = excluded.description,
                        version = excluded.version,
                        spec_json = excluded.spec_json,
                        updated_utc = excluded.updated_utc
                    """,
                    (
                        tpl["pipeline_id"],
                        tpl["name"],
                        tpl["description"],
                        tpl["version"],
                        json.dumps(tpl),
                        now,
                        now,
                    ),
                )

    def save_pipeline(self, raw_spec: dict[str, Any]) -> dict[str, Any]:
        spec = validate_pipeline_spec(raw_spec)
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO studio_pipelines (
                    pipeline_id, name, description, version, is_template, spec_json, created_utc, updated_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(pipeline_id) DO UPDATE SET
                    name = excluded.name,
                    description = excluded.description,
                    version = excluded.version,
                    spec_json = excluded.spec_json,
                    updated_utc = excluded.updated_utc
                """,
                (
                    spec["pipeline_id"],
                    spec["name"],
                    spec["description"],
                    spec["version"],
                    1 if spec["is_template"] else 0,
                    json.dumps(spec),
                    now,
                    now,
                ),
            )
        return self.get_pipeline(spec["pipeline_id"])

    def get_pipeline(self, pipeline_id: str) -> dict[str, Any]:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM studio_pipelines WHERE pipeline_id = ?",
                (pipeline_id,),
            ).fetchone()
        if row is None:
            raise StudioError(
                f"Pipeline not found: {pipeline_id}",
                error_code="pipeline_not_found",
                stage="pipeline",
                status_code=404,
            )
        return json.loads(str(row["spec_json"]))

    def list_pipelines(self, *, templates_only: bool = False) -> list[dict[str, Any]]:
        q = "SELECT spec_json FROM studio_pipelines"
        if templates_only:
            q += " WHERE is_template = 1"
        q += " ORDER BY is_template DESC, name ASC"
        with self.db.transaction() as conn:
            rows = conn.execute(q).fetchall()
        return [json.loads(str(r["spec_json"])) for r in rows]

    def delete_pipeline(self, pipeline_id: str) -> dict[str, Any]:
        with self.db.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM studio_pipelines WHERE pipeline_id = ? AND is_template = 0",
                (pipeline_id,),
            )
        return {"ok": True, "deleted": cur.rowcount > 0, "pipeline_id": pipeline_id}

    def export_pipeline(self, pipeline_id: str, *, fmt: str = "json") -> dict[str, Any]:
        spec = self.get_pipeline(pipeline_id)
        plan = self.planner.create_plan(spec)
        text = yaml.safe_dump(spec, sort_keys=False) if fmt.lower() == "yaml" else json.dumps(spec, indent=2)
        return {"ok": True, "pipeline_id": pipeline_id, "format": fmt.lower(), "content": text, "spec": spec, "host_compatibility": plan.to_dict()}

    def import_pipeline(self, payload: str | dict[str, Any]) -> dict[str, Any]:
        raw = yaml.safe_load(payload) if isinstance(payload, str) else dict(payload)
        spec = validate_pipeline_spec(raw)
        spec["is_template"] = False
        saved = self.save_pipeline(spec)
        plan = self.planner.create_plan(saved)
        return {"ok": True, "pipeline": saved, "portability_plan": plan.to_dict()}

    def plan_pipeline(
        self,
        spec_or_id: str | dict[str, Any],
        *,
        model_overrides: dict[str, str] | None = None,
        device_overrides: dict[str, str] | None = None,
        node_overrides: dict[str, str] | None = None,
        interactive: bool = False,
        streaming_required: bool = False,
    ) -> ExecutionPlan:
        spec = self.get_pipeline(spec_or_id) if isinstance(spec_or_id, str) else validate_pipeline_spec(spec_or_id)
        return self.planner.create_plan(
            spec,
            model_overrides=model_overrides,
            device_overrides=device_overrides,
            node_overrides=node_overrides,
            interactive=interactive,
            streaming_required=streaming_required,
        )

    def _run_stage_impl(
        self,
        stage_def: dict[str, Any],
        planned: PlannedStage,
        run_inputs: dict[str, Any],
        stage_outputs: dict[str, dict[str, Any]],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        if cancel_event.is_set():
            raise StudioError("Pipeline cancelled", error_code="cancelled", stage=planned.stage_id, status_code=499)

        # Optional distributed remote stage delegation hook (Phase 8!)
        if planned.execution_node not in {"", "local"} and self.remote_executor is not None:
            return self.remote_executor(
                planned,
                {"run_inputs": run_inputs, "upstream": stage_outputs, "parameters": stage_def.get("parameters") or {}},
            )

        params = {**(stage_def.get("parameters") or {})}
        # Merge upstream outputs smoothly so downstream stages auto-receive audio_path/text
        merged: dict[str, Any] = dict(run_inputs)
        for dep in planned.depends_on:
            up = stage_outputs.get(dep) or {}
            for key in ("audio_path", "output_path", "translated_text", "text", "media_path", "script_text"):
                if up.get(key):
                    merged.setdefault(f"{dep}_{key}", up[key])
            # Prefer upstream `output_path` / `audio_path` as `audio_path`
            if up.get("output_path"):
                merged["audio_path"] = up["output_path"]
            elif up.get("audio_path"):
                merged["audio_path"] = up["audio_path"]
            if up.get("translated_text"):
                merged["text"] = up["translated_text"]
            elif up.get("text"):
                merged["text"] = up["text"]

        # Deterministic delay injection (explicit testing hook)
        delay_ms = int(params.get("test_delay_ms") or 0)
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)
        if params.get("test_fail_once") and not run_inputs.get(f"_retried_{planned.stage_id}"):
            run_inputs[f"_retried_{planned.stage_id}"] = True
            raise RuntimeError(f"Injected transient failure on stage '{planned.stage_id}'")

        st = planned.stage_type
        if st == "extract_audio":
            media_p = Path(str(merged.get("media_path") or merged.get("audio_path") or ""))
            pcm, sr, _ = load_normalized_audio_16k(media_p)
            out_dir = self.registry.paths.artifacts_dir / "pipelines" / "_extracted"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_p = out_dir / f"{media_p.stem}_{int(time.time() * 1000)}.wav"
            sf.write(str(out_p), pcm, sr, subtype="PCM_16")
            return {"ok": True, "audio_path": str(out_p), "output_path": str(out_p), "duration_s": round(len(pcm) / float(TARGET_SAMPLE_RATE), 3)}

        if st == "vad":
            ap = Path(str(merged.get("audio_path") or merged.get("media_path") or ""))
            assert self.asr is not None, "ASR service required for VAD stage"
            pcm, sr, _ = load_normalized_audio_16k(ap)
            vad = self.asr._get_vad_segmenter()
            segs = vad.segment(pcm)
            speech_dur = sum(s.duration_s for s in segs)
            total_dur = max(1e-4, len(pcm) / float(sr))
            return {
                "ok": True,
                "audio_path": str(ap),
                "speech_segments": [{"index": s.index, "start_s": s.start_s, "end_s": s.end_s, "duration_s": s.duration_s} for s in segs],
                "speech_ratio": round(speech_dur / total_dur, 4),
            }

        if st in {"enhance", "master"}:
            assert self.dsp is not None, "DSP service required for enhance/master stage"
            ap = str(merged.get("audio_path") or merged.get("media_path") or "")
            prof = str(params.get("profile") or ("denoise_raw" if st == "enhance" else "conversation"))
            return self.dsp.process_audio(audio_path=ap, profile=prof, params=params)

        if st == "asr":
            assert self.asr is not None, "ASR service required for asr stage"
            ap = Path(str(merged.get("audio_path") or merged.get("media_path") or ""))
            return self.asr.transcribe_file(
                ap,
                model_id=planned.selected_model or "auto",
                device=planned.selected_device or "auto",
                language=str(params.get("language") or merged.get("language") or ""),
                hotwords=str(params.get("hotwords") or ""),
                cancel_event=cancel_event,
            )

        if st == "diarize":
            assert self.diarization is not None, "Diarization service required"
            ap = str(merged.get("audio_path") or merged.get("media_path") or "")
            return self.diarization.diarize(
                audio_path=ap,
                num_speakers=params.get("num_speakers", merged.get("num_speakers")),
                cancel_event=cancel_event,
            )

        if st == "stem_separate":
            assert self.dsp is not None, "DSP service required for stem separation"
            ap = str(merged.get("audio_path") or merged.get("media_path") or "")
            return self.dsp.separate_stems(
                audio_path=ap,
                model_name=str(params.get("model_name") or "htdemucs"),
                device=planned.selected_device or "cpu",
                cancel_event=cancel_event,
            )

        if st == "translate":
            txt = str(merged.get("text") or params.get("text") or "").strip()
            glossary = dict(params.get("glossary") or merged.get("glossary") or {})
            out_txt = txt
            for src_t, dst_t in glossary.items():
                out_txt = out_txt.replace(str(src_t), str(dst_t))
            return {
                "ok": True,
                "translated_text": out_txt,
                "text": out_txt,
                "target_language": str(params.get("target_language") or merged.get("target_language") or "en"),
            }

        if st == "tts":
            assert self.tts is not None, "TTS service required"
            txt = str(merged.get("text") or params.get("text") or "Pipeline synthesis.")
            voice = str(params.get("voice_id") or merged.get("voice_id") or "jarvis_indian_en")
            return self.tts.synthesize(
                txt,
                voice_id=voice,
                model_id="" if planned.selected_model in {"", "auto"} else planned.selected_model,
                device=planned.selected_device or "auto",
                cancel_event=cancel_event,
            )

        if st == "sfx_generate":
            assert self.music is not None, "Music/SFX service required"
            prompt = str(params.get("prompt") or merged.get("prompt") or "soft ambient tone")
            dur = float(params.get("duration_s") or 1.0)
            return self.music.generate_sfx(prompt, duration_s=dur, seed=int(params.get("seed") or 42))

        if st == "music_generate":
            assert self.music is not None, "Music service required"
            prompt = str(params.get("prompt") or merged.get("prompt") or "")
            dur = float(params.get("duration_s") or 5.0)
            return self.music.generate_music(prompt=prompt, duration_s=dur, cancel_event=cancel_event)

        if st == "dub_mix":
            assert self.dubbing is not None, "Dubbing service required"
            mp = str(merged.get("media_path") or merged.get("audio_path") or "")
            return self.dubbing.dub_media(
                media_path=mp,
                target_language=str(params.get("target_language") or merged.get("target_language") or "en"),
                cancel_event=cancel_event,
            )

        if st == "audiobook_render":
            assert self.dubbing is not None, "Dubbing/longform service required"
            script_txt = str(merged.get("script_text") or params.get("script_text") or "")
            res = self.dubbing.render_longform(
                script_text=script_txt,
                default_voice=str(params.get("default_voice") or merged.get("default_voice") or "jarvis_indian_en"),
                export_m4b=bool(params.get("export_m4b", merged.get("export_m4b", False))),
                cancel_event=cancel_event,
            )
            if res.get("audio_path") and not res.get("output_path"):
                res["output_path"] = res["audio_path"]
            return res

        raise StudioError(f"Unsupported stage_type '{st}'", error_code="unsupported_stage", stage=planned.stage_id, status_code=400)

    def execute_pipeline(
        self,
        spec_or_id: str | dict[str, Any],
        *,
        inputs: dict[str, Any] | None = None,
        model_overrides: dict[str, str] | None = None,
        device_overrides: dict[str, str] | None = None,
        node_overrides: dict[str, str] | None = None,
        resume_run_id: str = "",
    ) -> dict[str, Any]:
        """Execute (or resume) a DAG pipeline synchronously with per-stage SQLite checkpointing."""
        spec = self.get_pipeline(spec_or_id) if isinstance(spec_or_id, str) else validate_pipeline_spec(spec_or_id)
        plan = self.planner.create_plan(
            spec,
            model_overrides=model_overrides,
            device_overrides=device_overrides,
            node_overrides=node_overrides,
        )
        stage_defs = {str(s["stage_id"]): s for s in spec["stages"]}
        max_attempts = max(1, int((spec.get("retry_policy") or {}).get("max_attempts") or 1))
        run_inputs = dict(inputs or {})

        stage_states: dict[str, dict[str, Any]]
        if resume_run_id:
            existing = self.get_run(resume_run_id)
            run_id = resume_run_id
            stage_states = dict(existing.get("stage_states") or {})
            stage_outputs = dict(existing.get("outputs") or {})
            logs = list(existing.get("logs") or [])
            if not run_inputs:
                run_inputs = dict(existing.get("inputs") or {})
        else:
            run_id = f"prun_{uuid.uuid4().hex[:12]}"
            stage_states = {ps.stage_id: {"status": "PENDING", "attempts": 0} for ps in plan.stages}
            stage_outputs = {}
            logs = []
            now = utc_now_iso()
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO studio_pipeline_runs (
                        run_id, pipeline_id, status, current_stage, plan_json, inputs_json,
                        stage_states_json, outputs_json, logs_json, created_utc, updated_utc
                    ) VALUES (?, ?, 'RUNNING', '', ?, ?, ?, '{}', '[]', ?, ?)
                    """,
                    (run_id, spec["pipeline_id"], json.dumps(plan.to_dict()), json.dumps(run_inputs), json.dumps(stage_states), now, now),
                )

        cancel_event = threading.Event()
        with self._lock:
            self._active_cancels[run_id] = cancel_event

        def _checkpoint(status: str, current_stage: str, error_code: str = "", error_message: str = "", finished: bool = False) -> None:
            now_c = utc_now_iso()
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    UPDATE studio_pipeline_runs
                    SET status = ?, current_stage = ?, stage_states_json = ?, outputs_json = ?,
                        logs_json = ?, error_code = ?, error_message = ?, updated_utc = ?,
                        finished_utc = CASE WHEN ? THEN ? ELSE finished_utc END
                    WHERE run_id = ?
                    """,
                    (
                        status,
                        current_stage,
                        json.dumps(stage_states),
                        json.dumps(stage_outputs),
                        json.dumps(logs),
                        error_code,
                        error_message,
                        now_c,
                        1 if finished else 0,
                        now_c if finished else "",
                        run_id,
                    ),
                )

        # Group PlannedStages by planner's parallel_group index
        groups: dict[int, list[PlannedStage]] = {}
        for ps in plan.stages:
            groups.setdefault(ps.parallel_group, []).append(ps)

        try:
            _checkpoint("RUNNING", "")
            for g_idx in sorted(groups.keys()):
                group = groups[g_idx]
                pending = [ps for ps in group if (stage_states.get(ps.stage_id) or {}).get("status") != "COMPLETED"]
                if not pending:
                    continue

                def _exec_one(ps: PlannedStage) -> tuple[str, dict[str, Any]]:
                    sdef = stage_defs[ps.stage_id]
                    last_exc: Exception | None = None
                    attempts_prev = int((stage_states.get(ps.stage_id) or {}).get("attempts") or 0)
                    contract = STAGE_CONTRACTS.get(ps.stage_type)
                    allowed_attempts = max_attempts if (contract is None or contract.retryable) else 1
                    for att in range(1, allowed_attempts + 1):
                        if cancel_event.is_set():
                            raise StudioError("Pipeline cancelled", error_code="cancelled", stage=ps.stage_id, status_code=499)
                        t_s0 = time.perf_counter()
                        stage_states[ps.stage_id] = {"status": "RUNNING", "attempts": attempts_prev + att, "node": ps.execution_node}
                        logs.append({"ts": utc_now_iso(), "stage_id": ps.stage_id, "event": f"start attempt {att}", "model_id": ps.selected_model})
                        _checkpoint("RUNNING", ps.stage_id)
                        try:
                            out = self._run_stage_impl(sdef, ps, run_inputs, stage_outputs, cancel_event)
                            dur_ms = round((time.perf_counter() - t_s0) * 1000.0, 2)
                            stage_outputs[ps.stage_id] = out
                            stage_states[ps.stage_id] = {
                                "status": "COMPLETED",
                                "attempts": attempts_prev + att,
                                "elapsed_ms": dur_ms,
                                "model_id": ps.selected_model,
                                "node": ps.execution_node,
                            }
                            logs.append({"ts": utc_now_iso(), "stage_id": ps.stage_id, "event": "completed", "elapsed_ms": dur_ms})
                            _checkpoint("RUNNING", ps.stage_id)
                            return ps.stage_id, out
                        except Exception as exc:
                            last_exc = exc
                            logs.append({"ts": utc_now_iso(), "stage_id": ps.stage_id, "event": "error", "error": str(exc)})
                            if cancel_event.is_set() or isinstance(exc, StudioError) and not exc.retryable:
                                break
                    stage_states[ps.stage_id] = {
                        "status": "FAILED",
                        "attempts": attempts_prev + allowed_attempts,
                        "error": str(last_exc),
                    }
                    _checkpoint("FAILED", ps.stage_id, "stage_failed", str(last_exc), finished=True)
                    assert last_exc is not None
                    raise last_exc

                if len(pending) == 1:
                    _exec_one(pending[0])
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(pending))) as ex:
                        futs = [ex.submit(_exec_one, ps) for ps in pending]
                        for fut in concurrent.futures.as_completed(futs):
                            fut.result()

            _checkpoint("COMPLETED", "done", finished=True)
            return self.get_run(run_id)
        except Exception as exc:
            st = "CANCELLED" if cancel_event.is_set() else "FAILED"
            code = getattr(exc, "error_code", "pipeline_failed")
            _checkpoint(st, "error", code, str(exc), finished=True)
            raise
        finally:
            with self._lock:
                self._active_cancels.pop(run_id, None)

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            ev = self._active_cancels.get(run_id)
            if ev is not None:
                ev.set()
        run = self.get_run(run_id)
        return {"ok": True, "cancel_requested": ev is not None, "run": run}

    def get_run(self, run_id: str) -> dict[str, Any]:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM studio_pipeline_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            raise StudioError(f"Pipeline run not found: {run_id}", error_code="pipeline_run_not_found", stage="pipeline", status_code=404)
        return {
            "ok": True,
            "run_id": row["run_id"],
            "pipeline_id": row["pipeline_id"],
            "status": row["status"],
            "current_stage": row["current_stage"],
            "plan": json.loads(str(row["plan_json"] or "{}")),
            "inputs": json.loads(str(row["inputs_json"] or "{}")),
            "stage_states": json.loads(str(row["stage_states_json"] or "{}")),
            "outputs": json.loads(str(row["outputs_json"] or "{}")),
            "logs": json.loads(str(row["logs_json"] or "[]")),
            "error_code": row["error_code"],
            "error_message": row["error_message"],
            "created_utc": row["created_utc"],
            "updated_utc": row["updated_utc"],
            "finished_utc": row["finished_utc"],
        }

    def list_runs(self, *, limit: int = 25) -> list[dict[str, Any]]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT run_id FROM studio_pipeline_runs ORDER BY created_utc DESC LIMIT ?",
                (max(1, min(200, int(limit))),),
            ).fetchall()
        return [self.get_run(str(r["run_id"])) for r in rows]

