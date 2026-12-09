"""Decoupled versioned Master Brain integration contract (`v1.0.0`) for Audio Studio.

Audio Studio exposes clean capability schemas and synchronous/asynchronous
invocation without coupling to any external LLM or orchestrator runtime.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .capabilities import Capability
from .errors import StudioError

BRAIN_CONTRACT_VERSION = "1.0.0"

_BRAIN_CAPABILITY_SPECS: dict[str, dict[str, Any]] = {
    Capability.ASR.value: {
        "description": "Transcribe speech audio with timestamps, language hints, and word segments.",
        "required_input": ["audio_path_or_artifact_id"],
        "supports_async_job": True,
    },
    Capability.TTS.value: {
        "description": "Synthesize natural speech from text and optional prosody/voice profile.",
        "required_input": ["text"],
        "supports_async_job": True,
    },
    Capability.VAD.value: {
        "description": "Detect active speech intervals with timestamps.",
        "required_input": ["audio_path_or_artifact_id"],
        "supports_async_job": False,
    },
    Capability.DIARIZATION.value: {
        "description": "Segment and label multiple speakers with timestamps and summary.",
        "required_input": ["audio_path_or_artifact_id"],
        "supports_async_job": True,
    },
    Capability.SPEECH_ENHANCEMENT.value: {
        "description": "Denoise and optionally master speech audio with provenance tracking.",
        "required_input": ["audio_path_or_artifact_id"],
        "supports_async_job": True,
    },
    Capability.SOURCE_SEPARATION.value: {
        "description": "Separate music tracks into isolated stems (vocals, drums, bass, other).",
        "required_input": ["audio_path_or_artifact_id"],
        "supports_async_job": True,
    },
    Capability.MUSIC_GENERATION.value: {
        "description": "Generate instrumental or vocal music from prompt and tempo/style controls.",
        "required_input": ["prompt"],
        "supports_async_job": True,
    },
    Capability.SFX_GENERATION.value: {
        "description": "Synthesize environmental, UI, or Foley sound effects.",
        "required_input": ["prompt"],
        "supports_async_job": True,
    },
    Capability.DUBBING.value: {
        "description": "Transcribe, cast voices, synthesize, time-fit, and dub video media.",
        "required_input": ["artifact_id_or_media_path"],
        "supports_async_job": True,
    },
    Capability.AUDIOBOOK_GENERATION.value: {
        "description": "Render chapterized long-form narration into M4B/audio outputs.",
        "required_input": ["script_text"],
        "supports_async_job": True,
    },
    "pipeline": {
        "description": "Execute a saved or template portable DAG pipeline by ID or inline spec.",
        "required_input": ["pipeline_id_or_spec"],
        "supports_async_job": True,
    },
}


@dataclass(frozen=True)
class BrainInvokeRequestV1:
    """Versioned request contract sent from Jarvis Master Brain / external agent."""

    capability: str
    input_data: dict[str, Any] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)
    model_id: str = ""
    device: str = "auto"
    execution_mode: str = "sync"  # "sync" or "async_job"
    correlation_id: str = ""
    contract_version: str = BRAIN_CONTRACT_VERSION


@dataclass
class BrainInvokeResponseV1:
    """Standardized response payload returned to Master Brain callers."""

    ok: bool
    contract_version: str
    capability: str
    correlation_id: str = ""
    selected_model: str = ""
    execution_mode: str = "sync"
    job_id: str = ""
    result: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def export_brain_contract(runtime: Any) -> dict[str, Any]:
    """Export machine-readable Audio Studio capability contract for external Master Brain clients."""
    hw = runtime.resources.get_hardware()
    profile_info = runtime.registry.get_configuration_profile()
    return {
        "ok": True,
        "contract_version": BRAIN_CONTRACT_VERSION,
        "standalone_mode": not runtime.resources.is_core_online(),
        "hardware_profile": hw.get("hardware_profile", "Entry"),
        "configuration_profile": profile_info.get("profile", "Balanced"),
        "capabilities": _BRAIN_CAPABILITY_SPECS,
        "active_defaults": runtime.registry.get_active_selections(),
        "pipelines_available": len(runtime.pipelines.list_pipelines()),
    }


def _resolve_input_audio(runtime: Any, input_data: dict[str, Any]) -> tuple[str, Path]:
    artifact_id = str(input_data.get("artifact_id") or "").strip()
    audio_path_str = str(input_data.get("audio_path") or input_data.get("audio_uri") or "").strip()
    if audio_path_str.startswith("artifact://"):
        artifact_id = audio_path_str.split("/")[-1]
        audio_path_str = ""
    if artifact_id:
        return artifact_id, runtime.artifacts.resolve_artifact_path(artifact_id)
    if audio_path_str:
        return "", Path(audio_path_str)
    raise StudioError(
        "Audio input (`artifact_id` or `audio_path`) is required",
        error_code="missing_audio_input",
        stage="brain_contract",
        retryable=False,
        status_code=400,
    )


def invoke_brain_capability(runtime: Any, req: BrainInvokeRequestV1) -> BrainInvokeResponseV1:
    """Route a decoupled Master Brain capability invocation without external LLM coupling."""
    cap = (req.capability or "").strip().lower()
    _aliases = {"stem_separation": Capability.SOURCE_SEPARATION.value, "audiobook": Capability.AUDIOBOOK_GENERATION.value}
    cap = _aliases.get(cap, cap)
    if cap not in _BRAIN_CAPABILITY_SPECS:
        raise StudioError(
            f"Unsupported Master Brain capability: {req.capability}",
            error_code="unsupported_capability",
            stage="brain_contract",
            retryable=False,
            status_code=400,
        )

    if req.execution_mode == "async_job":
        task_map = {
            "asr": "transcribe",
            "tts": "tts",
            "diarization": "diarize",
            "speech_enhancement": "enhance",
            Capability.SOURCE_SEPARATION.value: "stem_separate",
            "music_generation": "music_generate",
            "sfx_generation": "sfx_generate",
            "dubbing": "dub",
            Capability.AUDIOBOOK_GENERATION.value: "longform",
            "pipeline": "pipeline",
        }
        task_type = task_map.get(cap)
        if not task_type:
            raise StudioError(
                f"Capability {cap} supports synchronous execution only",
                error_code="invalid_execution_mode",
                stage="brain_contract",
                retryable=False,
                status_code=400,
            )
        params = dict(req.parameters)
        if req.model_id:
            params["model_id"] = req.model_id
        if req.device and req.device != "auto":
            params["device"] = req.device
        job, deduplicated = runtime.jobs.create_and_submit(
            task_type=task_type,
            input_data=req.input_data,
            parameters=params,
            execute_async=True,
        )
        return BrainInvokeResponseV1(
            ok=True,
            contract_version=BRAIN_CONTRACT_VERSION,
            capability=cap,
            correlation_id=req.correlation_id,
            selected_model=req.model_id or "auto",
            execution_mode="async_job",
            job_id=job["job_id"],
            result={"job": job, "deduplicated": deduplicated},
        )

    # Synchronous direct execution via capability services
    out: dict[str, Any]
    selected_model = req.model_id
    if cap == Capability.ASR.value:
        art_id, path = _resolve_input_audio(runtime, req.input_data)
        out = runtime.asr.transcribe_file(
            path,
            model_id=req.model_id or "auto",
            device=req.device,
            language=str(req.parameters.get("language") or ""),
            use_vad=bool(req.parameters.get("use_vad", True)),
            source_artifact_id=art_id,
        )
        selected_model = str(out.get("model_id") or selected_model)
    elif cap == Capability.TTS.value:
        text = str(req.input_data.get("text") or "").strip()
        if not text:
            raise StudioError(
                "TTS invocation requires input_data.text",
                error_code="invalid_tts_input",
                stage="brain_contract",
                retryable=False,
                status_code=400,
            )
        out = runtime.tts.synthesize(
            text,
            voice_id=str(req.parameters.get("voice_id") or "jarvis_warm_en"),
            model_id=req.model_id or "",
            device=req.device,
            emotion=str(req.parameters.get("emotion") or "auto"),
            rate=float(req.parameters.get("rate", 1.0)),
        )
        selected_model = str(out.get("model_id") or selected_model)
    elif cap == Capability.VAD.value:
        _, path = _resolve_input_audio(runtime, req.input_data)
        out = runtime.asr.detect_speech(path)
        selected_model = "silero-vad-v5"
    elif cap == Capability.SPEECH_ENHANCEMENT.value:
        art_id, path = _resolve_input_audio(runtime, req.input_data)
        out = runtime.dsp.process_audio(
            artifact_id=art_id,
            audio_path=str(path),
            profile=str(req.parameters.get("profile") or "denoise_raw"),
        )
        selected_model = "gtcrn"
    elif cap == Capability.SOURCE_SEPARATION.value:
        art_id, path = _resolve_input_audio(runtime, req.input_data)
        out = runtime.dsp.separate_stems(
            artifact_id=art_id,
            audio_path=str(path),
            model_name=req.model_id or "htdemucs",
            device=req.device,
        )
        selected_model = req.model_id or "htdemucs"
    elif cap == Capability.DIARIZATION.value:
        art_id, path = _resolve_input_audio(runtime, req.input_data)
        out = runtime.diarization.diarize(
            artifact_id=art_id,
            audio_path=str(path),
            diarization_backend=req.model_id or "auto",
            language=str(req.parameters.get("language") or ""),
        )
        selected_model = str(out.get("backend") or req.model_id or "auto")
    elif cap == Capability.MUSIC_GENERATION.value:
        out = runtime.music.generate_music(
            str(req.input_data.get("prompt") or ""),
            duration_s=float(req.parameters.get("duration_s", 6.0)),
            bpm=float(req.parameters.get("bpm", 96.0)),
            style=str(req.parameters.get("style") or "ambient"),
            model_id=req.model_id or "studio/ace-step-1.5-turbo",
        )
        selected_model = str(out.get("model_id") or "studio/ace-step-1.5-turbo")
    elif cap == Capability.SFX_GENERATION.value:
        out = runtime.music.generate_sfx(
            str(req.input_data.get("prompt") or ""),
            duration_s=float(req.parameters.get("duration_s", 1.5)),
        )
        selected_model = "procedural_sfx"
    elif cap == Capability.DUBBING.value:
        art_id, path = _resolve_input_audio(runtime, req.input_data)
        out = runtime.dubbing.dub_media(
            artifact_id=art_id,
            media_path=str(path),
            target_language=str(req.parameters.get("target_language") or "en"),
        )
        selected_model = "dubbing_pipeline"
    elif cap == Capability.AUDIOBOOK_GENERATION.value:
        out = runtime.dubbing.render_longform(
            str(req.input_data.get("script_text") or ""),
            default_voice=str(req.parameters.get("default_voice") or "jarvis_warm_en"),
            export_m4b=bool(req.parameters.get("export_m4b", False)),
        )
        selected_model = "audiobook_renderer"
    else:  # "pipeline"
        spec_or_id = req.parameters.get("pipeline_spec") or str(req.input_data.get("pipeline_id") or req.parameters.get("pipeline_id") or "")
        out = runtime.pipelines.execute_pipeline(spec_or_id, inputs=req.input_data)
        selected_model = str(spec_or_id)

    return BrainInvokeResponseV1(
        ok=True,
        contract_version=BRAIN_CONTRACT_VERSION,
        capability=cap,
        correlation_id=req.correlation_id,
        selected_model=selected_model or "auto",
        execution_mode="sync",
        result=out,
    )
