"""Versioned `/api/v1` control-plane router for the Adaptive Local AI Audio Studio."""

from __future__ import annotations

import base64
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from fastapi import APIRouter, File, Header, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from core.version import APP_VERSION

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
from .capabilities import (
    CONFIGURATION_PROFILES,
    SUPPORTED_BACKENDS,
    SUPPORTED_CAPABILITIES,
    probe_available_runtime_backends,
)
from .db import StudioDatabase
from .diarization import MeetingDiarizationService
from .distributed import (
    DistributedCoordinator,
    NodeRegistry,
    RemoteStageRequestV1,
    RemoteStageResultV1,
    local_node_advertisement,
)
from .dsp import StudioDspService, measure_audio_qc
from .dubbing import DubbingAndLongformService
from .errors import StudioError
from .hardware import probe_hardware
from .jobs import JobContext, StudioJobManager
from .master_brain import BrainInvokeRequestV1, export_brain_contract, invoke_brain_capability
from .model_registry import ModelManifest, ModelRegistry
from .music import MusicAndSfxService
from .paths import StudioPaths, get_core_url, resolve_studio_paths
from .pipeline_engine import STAGE_CONTRACTS, PipelineEngine
from .realtime_voice import RealtimeConversationManager
from .resource_adapter import CoreResourceAdapter, create_resource_manager
from .telephony import TelephonyService
from .tts import SpeechSynthesizer, benchmark_tts_engines
from .voice_profiles import VoiceProfileRegistry
from .worker_supervisor import WorkerSupervisor

router = APIRouter(prefix="/api/v1", tags=["audio-studio-v1"])


class StudioRuntime:
    """Container holding Phase 1-5 control-plane, ASR, voice, and TTS services."""

    def __init__(self, paths: StudioPaths | None = None) -> None:
        self.paths = paths or resolve_studio_paths()
        self.db = StudioDatabase(self.paths.db_path)
        self.artifacts = ArtifactStore(self.db, self.paths)
        self.cache = StudioCacheManager(self.db, self.paths)
        self.registry = ModelRegistry(self.db, self.paths)
        self.resources = create_resource_manager(core_url=get_core_url())
        self.workers = WorkerSupervisor(self.registry, self.resources, self.paths)
        self.asr = AudioTranscriber(self.paths, self.registry, self.cache, self.workers, self.artifacts)
        self.voices = VoiceProfileRegistry(self.db, self.paths, self.cache, self.artifacts)
        self.tts = SpeechSynthesizer(
            self.paths, self.registry, self.cache, self.workers, self.artifacts, self.voices
        )
        self.dsp = StudioDspService(self.paths, self.cache, self.artifacts, self.resources)
        self.diarization = MeetingDiarizationService(
            self.paths, self.db, self.artifacts, self.cache, self.asr, self.resources
        )
        self.conversations = RealtimeConversationManager(self.paths, self.asr, self.tts, self.resources)
        self.telephony = TelephonyService(
            self.paths, self.db, self.artifacts, self.asr, self.tts, self.voices, self.resources
        )
        self.music = MusicAndSfxService(
            self.paths, self.registry, self.cache, self.dsp, self.artifacts, self.resources, workers=self.workers
        )
        self.dubbing = DubbingAndLongformService(
            self.paths,
            self.artifacts,
            self.cache,
            self.diarization,
            self.tts,
            self.voices,
            self.dsp,
            self.resources,
        )
        self.jobs = StudioJobManager(self.db, resources=self.resources)
        self.jobs.register_handler("transcribe", self._handle_transcribe_job)
        self.jobs.register_handler("tts", self._handle_tts_job)
        self.jobs.register_handler("enhance", self._handle_enhance_job)
        self.jobs.register_handler("stem_separate", self._handle_stems_job)
        self.jobs.register_handler("diarize", self._handle_diarize_job)
        self.jobs.register_handler("music_generate", self._handle_music_job)
        self.jobs.register_handler("sfx_generate", self._handle_sfx_job)
        self.jobs.register_handler("dub", self._handle_dub_job)
        self.jobs.register_handler("longform", self._handle_longform_job)
        self.node_registry = NodeRegistry()
        self.distributed = DistributedCoordinator(
            self.paths,
            self.node_registry,
            local_stage_executor=self._execute_remote_stage_as_worker,
        )
        self.pipelines = PipelineEngine(
            self.db,
            self.registry,
            asr_service=self.asr,
            tts_service=self.tts,
            dsp_service=self.dsp,
            diarization_service=self.diarization,
            music_service=self.music,
            dubbing_service=self.dubbing,
            remote_executor=self.distributed.dispatch_planned_stage,
        )
        self.jobs.register_handler("pipeline", self._handle_pipeline_job)
        self.ready = True

    def _execute_remote_stage_as_worker(self, req: RemoteStageRequestV1) -> RemoteStageResultV1:
        """Execute an incoming signed remote stage payload locally as a worker node."""
        t0 = time.monotonic()
        try:
            b_res = invoke_brain_capability(
                self,
                BrainInvokeRequestV1(
                    capability=req.capability,
                    input_data=req.input_refs,
                    parameters=req.parameters,
                    model_id=req.model_id,
                    execution_mode="sync",
                    correlation_id=req.request_id,
                ),
            )
            return RemoteStageResultV1(
                request_id=req.request_id,
                job_id=req.job_id,
                stage_id=req.stage_id,
                node_id=local_node_advertisement(self.paths, self.registry)["node_id"],
                status="completed",
                output_refs=b_res.result,
                metadata={"selected_model": b_res.selected_model},
                elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
            )
        except Exception as exc:
            return RemoteStageResultV1(
                request_id=req.request_id,
                job_id=req.job_id,
                stage_id=req.stage_id,
                node_id=local_node_advertisement(self.paths, self.registry)["node_id"],
                status="failed",
                elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
                error_message=str(exc),
                retryable=True,
            )

    def _handle_pipeline_job(self, ctx: JobContext) -> dict[str, Any]:
        in_data = ctx.input_data
        params = ctx.parameters
        ctx.transition("RUNNING", stage="pipeline", progress=0.2, message="Running DAG pipeline")
        spec_or_id = params.get("pipeline_spec") or str(params.get("pipeline_id") or "")
        return self.pipelines.execute_pipeline(
            spec_or_id,
            inputs=dict(in_data or {}),
            model_overrides=dict(params.get("model_overrides") or {}),
            device_overrides=dict(params.get("device_overrides") or {}),
            node_overrides=dict(params.get("node_overrides") or {}),
        )

    def _handle_dub_job(self, ctx: JobContext) -> dict[str, Any]:
        in_data = ctx.input_data
        params = ctx.parameters
        ctx.transition("PREPARING", stage="preparing", progress=0.15, message="Extracting & diarizing source media")
        ctx.transition("RUNNING", stage="dubbing", progress=0.55, message="Casting voices, fitting timing & mixing ducked bed")
        out = self.dubbing.dub_media(
            artifact_id=str(in_data.get("artifact_id") or ""),
            media_path=str(in_data.get("media_path") or in_data.get("audio_path") or ""),
            target_language=str(params.get("target_language") or "en"),
            asr_model_id=str(params.get("asr_model_id") or "auto"),
            num_speakers=params.get("num_speakers"),
            voice_cast=dict(params.get("voice_cast") or {}),
            glossary=dict(params.get("glossary") or {}),
            translation_overrides=list(params.get("translation_overrides") or []),
            background_bed_path=str(params.get("background_bed_path") or ""),
            separate_bed=bool(params.get("separate_bed", False)),
            duck_gain=float(params.get("duck_gain", 0.32)),
            timing_fit=bool(params.get("timing_fit", True)),
            job_id=ctx.job_id,
            cancel_event=ctx.cancel_event,
        )
        ctx.transition("QC", stage="mastering", progress=0.95, message="Muxed dubbed output & verified LUFS QC")
        return out

    def _handle_longform_job(self, ctx: JobContext) -> dict[str, Any]:
        in_data = ctx.input_data
        params = ctx.parameters
        script_text = str(in_data.get("script_text") or params.get("script_text") or "").strip()
        ctx.transition("RUNNING", stage="narrating", progress=0.5, message="Rendering chapterized longform narration")
        return self.dubbing.render_longform(
            script_text,
            default_voice=str(params.get("default_voice") or "jarvis_warm_en"),
            voice_map=dict(params.get("voice_map") or {}),
            chapter_pause_ms=int(params.get("chapter_pause_ms", 650)),
            export_m4b=bool(params.get("export_m4b", False)),
            job_id=ctx.job_id,
            cancel_event=ctx.cancel_event,
        )

    def _handle_music_job(self, ctx: JobContext) -> dict[str, Any]:
        in_data = ctx.input_data
        params = ctx.parameters
        prompt = str(in_data.get("prompt") or params.get("prompt") or "").strip()
        ctx.transition("PREPARING", stage="preparing", progress=0.15, message="Acquiring Core exclusive music lease")
        ctx.transition("RUNNING", stage="generating", progress=0.5, message="Generating stereo music and mastering")
        out = self.music.generate_music(
            prompt,
            duration_s=float(params.get("duration_s", 6.0)),
            bpm=float(params.get("bpm", 96.0)),
            style=str(params.get("style") or "ambient"),
            seed=int(params.get("seed", 123)),
            model_id=str(params.get("model_id") or "studio/ace-step-1.5-turbo"),
            vram_est_mb=params.get("vram_est_mb"),
            exclusive=params.get("exclusive"),
            auto_restore=bool(params.get("auto_restore", True)),
            job_id=ctx.job_id,
            cancel_event=ctx.cancel_event,
        )
        ctx.transition("QC", stage="mastering", progress=0.95, message="Verified music LUFS and restored snapshot")
        return out

    def _handle_sfx_job(self, ctx: JobContext) -> dict[str, Any]:
        in_data = ctx.input_data
        params = ctx.parameters
        prompt = str(in_data.get("prompt") or params.get("prompt") or "").strip()
        ctx.transition("RUNNING", stage="synthesizing_sfx", progress=0.55, message="Synthesizing SFX")
        return self.music.generate_sfx(
            prompt,
            duration_s=float(params.get("duration_s", 2.0)),
            seed=int(params.get("seed", 42)),
            master=bool(params.get("master", True)),
            job_id=ctx.job_id,
            cancel_event=ctx.cancel_event,
        )

    def _handle_diarize_job(self, ctx: JobContext) -> dict[str, Any]:
        in_data = ctx.input_data
        params = ctx.parameters
        ctx.transition("PREPARING", stage="preparing", progress=0.15, message="Preparing diarization channels & VAD")
        ctx.transition("RUNNING", stage="diarizing", progress=0.5, message="Running speaker diarization & alignment")
        out = self.diarization.diarize(
            artifact_id=str(in_data.get("artifact_id") or ""),
            audio_path=str(in_data.get("audio_path") or ""),
            asr_model_id=str(params.get("asr_model_id") or "auto"),
            diarization_backend=str(params.get("diarization_backend") or "auto"),
            num_speakers=params.get("num_speakers"),
            min_speakers=int(params.get("min_speakers", 1)),
            max_speakers=int(params.get("max_speakers", 6)),
            channel_mode=str(params.get("channel_mode") or "auto"),
            language=str(params.get("language") or ""),
            hotwords=str(params.get("hotwords") or ""),
            speaker_map=dict(params.get("speaker_map") or {}),
            export_formats=list(params.get("export_formats") or ["json", "srt", "vtt", "md", "summary_md"]),
            unknown_margin=float(params.get("unknown_margin", 0.02)),
            job_id=ctx.job_id,
            cancel_event=ctx.cancel_event,
        )
        ctx.transition("QC", stage="exporting", progress=0.95, message="Generated meeting exports and summary")
        return out

    def _handle_enhance_job(self, ctx: JobContext) -> dict[str, Any]:
        in_data = ctx.input_data
        params = ctx.parameters
        ctx.transition("PREPARING", stage="preparing", progress=0.2, message="Loading original float32 audio")
        ctx.transition("RUNNING", stage="enhancing", progress=0.6, message="Applying DSP profile")
        out = self.dsp.process_audio(
            artifact_id=str(in_data.get("artifact_id") or ""),
            audio_path=str(in_data.get("audio_path") or ""),
            profile=str(params.get("profile") or "narration"),
            bypass=bool(params.get("bypass", False)),
            params=dict(params.get("dsp_params") or {}),
            job_id=ctx.job_id,
        )
        ctx.transition("QC", stage="qc", progress=0.95, message="Verified LUFS and true-peak QC")
        return out

    def _handle_stems_job(self, ctx: JobContext) -> dict[str, Any]:
        in_data = ctx.input_data
        params = ctx.parameters
        ctx.transition("PREPARING", stage="preparing", progress=0.2, message="Reserving Core compute slot for Demucs")
        ctx.transition("RUNNING", stage="separating", progress=0.55, message="Separating stems via Demucs")
        return self.dsp.separate_stems(
            artifact_id=str(in_data.get("artifact_id") or ""),
            audio_path=str(in_data.get("audio_path") or ""),
            model_name=str(params.get("model_name") or "htdemucs"),
            device=str(params.get("device") or "auto"),
            job_id=ctx.job_id,
            cancel_event=ctx.cancel_event,
        )

    def _handle_tts_job(self, ctx: JobContext) -> dict[str, Any]:
        in_data = ctx.input_data
        params = ctx.parameters
        text = str(in_data.get("text") or "").strip()
        plan = params.get("delivery_plan")
        if not text and not plan:
            raise StudioError(
                "TTS job requires input.text or parameters.delivery_plan",
                error_code="invalid_tts_input",
                stage="validation",
                retryable=False,
                status_code=400,
            )
        ctx.transition("PREPARING", stage="preparing", progress=0.2, message="Resolving voice profile and delivery plan")
        ctx.transition("RUNNING", stage="synthesizing", progress=0.5, message="Synthesizing speech segments")
        out = self.tts.synthesize(
            text,
            voice_id=str(params.get("voice_id") or "jarvis_warm_en"),
            language=str(params.get("language") or "en-US"),
            emotion=str(params.get("emotion") or "auto"),
            intensity=float(params.get("intensity", 0.35)),
            rate=float(params.get("rate", 1.0)),
            pause_after_ms=int(params["pause_after_ms"]) if params.get("pause_after_ms") is not None else None,
            delivery_plan=plan if isinstance(plan, dict) else None,
            model_id=str(params.get("model_id") or ""),
            device=str(params.get("device") or "auto"),
            output_format=str(params.get("output_format") or "wav"),
            context=str(params.get("context") or "studio"),
            job_id=ctx.job_id,
            cancel_event=ctx.cancel_event,
        )
        ctx.transition("POSTPROCESSING", stage="exporting", progress=0.9, message="Finalizing TTS artifact")
        return out

    def _handle_transcribe_job(self, ctx: JobContext) -> dict[str, Any]:
        in_data = ctx.input_data
        params = ctx.parameters
        artifact_id = str(in_data.get("artifact_id") or "").strip()
        audio_path_str = str(in_data.get("audio_path") or "").strip()
        if artifact_id:
            audio_path = self.artifacts.resolve_artifact_path(artifact_id)
        elif audio_path_str:
            audio_path = Path(audio_path_str)
        else:
            raise StudioError(
                "Transcribe job requires input.artifact_id or input.audio_path",
                error_code="missing_audio_input",
                stage="validation",
                retryable=False,
                status_code=400,
            )

        ctx.transition("PREPARING", stage="preparing", progress=0.2, message="Normalizing audio and segmenting speech")
        ctx.transition("RUNNING", stage="transcribing", progress=0.5, message="Running ASR worker inference")
        result = self.asr.transcribe_file(
            audio_path,
            model_id=str(params.get("model_id") or "auto"),
            device=str(params.get("device") or "auto"),
            language=str(params.get("language") or ""),
            hotwords=str(params.get("hotwords") or ""),
            initial_prompt=str(params.get("initial_prompt") or ""),
            use_vad=bool(params.get("use_vad", True)),
            export_formats=list(params.get("export_formats") or ["json", "srt", "vtt", "md"]),
            job_id=ctx.job_id,
            source_artifact_id=artifact_id,
            cancel_event=ctx.cancel_event,
        )
        ctx.transition("POSTPROCESSING", stage="exporting", progress=0.9, message="Finalizing transcript artifacts")
        return result


@lru_cache(maxsize=1)
def get_studio_runtime() -> StudioRuntime:
    """Return process-singleton `StudioRuntime`, honoring current `OMNIVOICE_DATA_DIR`."""
    return StudioRuntime(resolve_studio_paths())


def reset_studio_runtime() -> None:
    """Reset singleton runtime (used by tests switching temp data directories)."""
    import gc
    import sys

    from .dsp import clear_gtcrn_cache

    rt = get_studio_runtime()
    rt.conversations.stop_all()
    rt.workers.shutdown_all()
    rt.jobs.shutdown_pool(wait=True)
    rt.resources.release_all_local(unload=False)
    try:
        vad_inst = getattr(rt.diarization, "_vad", None)
        if vad_inst is not None:
            vad_inst.clear_cache()
    except Exception:
        pass
    try:
        if hasattr(rt.diarization, "_wespeaker_cache"):
            rt.diarization._wespeaker_cache.clear()
    except Exception:
        pass
    clear_gtcrn_cache()
    get_studio_runtime.cache_clear()
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
        except Exception:
            pass


class JobCreateRequest(BaseModel):
    """Typed request payload for submitting an asynchronous Audio Studio job."""

    task_type: str = Field(..., min_length=1, max_length=64)
    input: dict[str, Any] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    resource_profile: str = Field(default="auto", max_length=64)
    idempotency_key: str = Field(default="", max_length=128)
    resumable: bool = False


class RestoreSnapshotRequest(BaseModel):
    """Typed request payload for restoring a saved Core eviction snapshot."""

    snapshot_id: str = Field(default="", max_length=128)
    trigger_lease_id: str = Field(default="", max_length=128)


class ModelInstallRequest(BaseModel):
    """Optional install options for a cataloged or staged model."""

    source_path: str = Field(default="", max_length=512)


class ModelLoadRequest(BaseModel):
    """Options for warming an isolated model worker."""

    device: str = Field(default="auto", max_length=32)
    task_type: str = Field(default="foreground_job", max_length=64)
    idle_ttl_sec: float | None = Field(default=None, ge=0.0)
    load_params: dict[str, Any] = Field(default_factory=dict)
    allow_uninstalled: bool = False


class WorkerInferRequest(BaseModel):
    """Inference payload sent to an isolated model worker."""

    payload: dict[str, Any] = Field(default_factory=dict)
    timeout_sec: float = Field(default=120.0, ge=1.0, le=3600.0)
    auto_load: bool = True


class CacheClearRequest(BaseModel):
    """Options for clearing named cache partitions."""

    namespace: str | None = None
    include_pinned: bool = False


class TranscribeRequest(BaseModel):
    """Typed request payload for synchronous or uploaded ASR transcription."""

    artifact_id: str = Field(default="", max_length=128)
    audio_path: str = Field(default="", max_length=512)
    model_id: str = Field(default="auto", max_length=128)
    device: str = Field(default="auto", max_length=32)
    language: str = Field(default="", max_length=32)
    hotwords: str = Field(default="", max_length=512)
    initial_prompt: str = Field(default="", max_length=512)
    use_vad: bool = True
    beam_size: int | None = Field(default=None, ge=1, le=10)
    word_timestamps: bool = True
    export_formats: list[str] = Field(default_factory=lambda: ["json", "srt", "vtt", "md"])


class BenchmarkRunRequest(BaseModel):
    """Typed request payload for running reproducible Audio Studio benchmarks."""

    suite: str = Field(default="asr_indian_english", max_length=64)
    test_coresidency: bool = True


class CloneVoiceRequest(BaseModel):
    """Typed request payload for registering a consent-verified cloned voice profile."""

    display_name: str = Field(..., min_length=1, max_length=128)
    owner: str = Field(..., min_length=1, max_length=128)
    permission_source: str = Field(..., min_length=1, max_length=256)
    consent_scope: str = Field(default="personal_output", max_length=64)
    explicit_consent: bool = False
    reference_artifact_id: str = Field(default="", max_length=128)
    reference_audio_path: str = Field(default="", max_length=512)
    reference_text: str = Field(default="", max_length=1000)
    language: str = Field(default="en-US", max_length=32)
    backend_model: str = Field(default="k2-fsa/OmniVoice", max_length=128)
    speaker_name: str = Field(default="af_heart", max_length=64)
    voice_id: str = Field(default="", max_length=64)


class TtsSynthesizeRequest(BaseModel):
    """Typed request payload for expressive TTS synthesis."""

    text: str = Field(default="", max_length=20000)
    voice_id: str = Field(default="jarvis_warm_en", max_length=64)
    language: str = Field(default="en-US", max_length=32)
    emotion: str = Field(default="auto", max_length=32)
    intensity: float = Field(default=0.35, ge=0.0, le=1.0)
    rate: float = Field(default=1.0, ge=0.5, le=2.0)
    pause_after_ms: int | None = Field(default=None, ge=0, le=3000)
    delivery_plan: dict[str, Any] | None = None
    model_id: str = Field(default="", max_length=128)
    device: str = Field(default="auto", max_length=32)
    output_format: str = Field(default="wav", max_length=16)
    context: str = Field(default="studio", max_length=32)


class EnhanceAudioRequest(BaseModel):
    """Typed request payload for non-destructive float32 audio mastering/enhancement."""

    artifact_id: str = Field(default="", max_length=128)
    audio_path: str = Field(default="", max_length=512)
    profile: str = Field(default="narration", max_length=32)
    bypass: bool = False
    params: dict[str, Any] = Field(default_factory=dict)


class StemSeparateRequest(BaseModel):
    """Typed request payload for Demucs stem separation."""

    artifact_id: str = Field(default="", max_length=128)
    audio_path: str = Field(default="", max_length=512)
    model_name: str = Field(default="htdemucs", max_length=64)
    device: str = Field(default="auto", max_length=32)


class ConversationStartRequest(BaseModel):
    """Typed request payload for opening a live duplex P0 conversation session."""

    voice_id: str = Field(default="jarvis_indian_en", max_length=64)
    asr_model_id: str = Field(default="studio/qwen3-asr-0.6b-int8", max_length=128)


class ConversationTurnRequest(BaseModel):
    """Typed request payload for submitting a conversational audio or text turn."""

    pcm16_b64: str = Field(default="", max_length=8 * 1024 * 1024)
    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    user_text_override: str = Field(default="", max_length=4000)
    assistant_reply_override: str = Field(default="", max_length=4000)
    simulate_barge_in_after_ms: int | None = Field(default=None, ge=10, le=10000)


class DiarizeRequest(BaseModel):
    """Typed request payload for multi-speaker meeting diarization & exports."""

    artifact_id: str = Field(default="", max_length=128)
    audio_path: str = Field(default="", max_length=512)
    asr_model_id: str = Field(default="auto", max_length=128)
    diarization_backend: str = Field(default="auto", max_length=32)
    num_speakers: int | None = Field(default=None, ge=1, le=20)
    min_speakers: int = Field(default=1, ge=1, le=20)
    max_speakers: int = Field(default=6, ge=1, le=20)
    channel_mode: str = Field(default="auto", max_length=16)
    language: str = Field(default="", max_length=32)
    hotwords: str = Field(default="", max_length=512)
    speaker_map: dict[str, str] = Field(default_factory=dict)
    export_formats: list[str] = Field(default_factory=lambda: ["json", "srt", "vtt", "md", "summary_md"])
    unknown_margin: float = Field(default=0.02, ge=0.0, le=0.5)


class DiarizeRenameRequest(BaseModel):
    """Typed request payload for applying human speaker names to a diarization session."""

    speaker_map: dict[str, str] = Field(default_factory=dict)
    export_formats: list[str] = Field(default_factory=lambda: ["json", "srt", "vtt", "md", "summary_md"])


class TelephonyCallCreateRequest(BaseModel):
    """Typed request payload for drafting a bounded outbound call contract."""

    brief: dict[str, Any] = Field(default_factory=dict)
    provider: str = Field(default="loopback_sim", max_length=32)
    submit_for_approval: bool = True


class TelephonyTurnRequest(BaseModel):
    """Typed request payload for running a telephony turn (8 kHz mulaw/pcm16 or text)."""

    caller_text: str = Field(default="", max_length=4000)
    audio_b64: str = Field(default="", max_length=8 * 1024 * 1024)
    audio_encoding: str = Field(default="mulaw", max_length=16)
    sample_rate: int = Field(default=8000, ge=8000, le=16000)
    asr_model_id: str = Field(default="studio/qwen3-asr-0.6b-int8", max_length=128)
    synthesize_reply: bool = True


class TelephonyWebhookRequest(BaseModel):
    """Provider status webhook payload."""

    call_id: str = Field(..., min_length=1, max_length=128)
    status: str = Field(..., min_length=1, max_length=32)


class MusicGenerateRequest(BaseModel):
    """Typed request payload for Core-exclusive stereo music synthesis."""

    prompt: str = Field(..., min_length=1, max_length=1000)
    duration_s: float = Field(default=6.0, ge=1.0, le=120.0)
    bpm: float = Field(default=96.0, ge=40.0, le=200.0)
    style: str = Field(default="ambient", max_length=64)
    seed: int = Field(default=123, ge=0, le=2_147_483_647)
    model_id: str = Field(default="studio/ace-step-1.5-turbo", max_length=128)
    vram_est_mb: int | None = Field(default=None, ge=0, le=32768)
    exclusive: bool | None = None
    auto_restore: bool = True


class SfxGenerateRequest(BaseModel):
    """Typed request payload for cached SFX & Foley audio generation."""

    prompt: str = Field(..., min_length=1, max_length=500)
    duration_s: float = Field(default=2.0, ge=0.25, le=30.0)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    master: bool = True


class DubMediaRequest(BaseModel):
    """Typed request payload for end-to-end media dubbing with speaker casting & ducking."""

    artifact_id: str = Field(default="", max_length=128)
    media_path: str = Field(default="", max_length=512)
    target_language: str = Field(default="en", max_length=32)
    asr_model_id: str = Field(default="auto", max_length=128)
    num_speakers: int | None = Field(default=None, ge=1, le=20)
    voice_cast: dict[str, str] = Field(default_factory=dict)
    glossary: dict[str, str] = Field(default_factory=dict)
    translation_overrides: list[str] = Field(default_factory=list)
    background_bed_path: str = Field(default="", max_length=512)
    separate_bed: bool = False
    duck_gain: float = Field(default=0.32, ge=0.0, le=1.0)
    timing_fit: bool = True


class LongformRenderRequest(BaseModel):
    """Typed request payload for chapterized audiobook/longform narration."""

    script_text: str = Field(..., min_length=1, max_length=200000)
    default_voice: str = Field(default="jarvis_warm_en", max_length=64)
    voice_map: dict[str, str] = Field(default_factory=dict)
    chapter_pause_ms: int = Field(default=650, ge=0, le=5000)
    export_m4b: bool = False


class DatabaseBackupRequest(BaseModel):
    """Request payload for online SQLite WAL backup/restore operations."""

    path: str = Field(default="", max_length=512)
    assistant_reply_override: str = Field(default="", max_length=4000)
    simulate_barge_in_after_ms: float | None = Field(default=None, ge=0.0, le=5000.0)


def load_catalog_summary(paths: StudioPaths) -> list[dict[str, Any]]:
    """Read VoiceStudio `backend/config/models.yaml` catalog entries cleanly."""
    models_yaml = paths.module_root / "backend" / "config" / "models.yaml"
    if not models_yaml.is_file():
        return []
    raw = yaml.safe_load(models_yaml.read_text(encoding="utf-8")) or {}
    items = raw.get("models") or []
    out: list[dict[str, Any]] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        out.append(
            {
                "id": entry.get("id") or entry.get("repo_id"),
                "repo_id": entry.get("repo_id"),
                "label": entry.get("label", ""),
                "role": entry.get("role", ""),
                "engines": entry.get("engines") or [],
                "size_gb": entry.get("size_gb"),
                "required": bool(entry.get("required", False)),
                "curated_on": entry.get("curated_on") or [],
            }
        )
    return out


@router.get("/health")
async def v1_health() -> dict[str, Any]:
    """Fast control-plane liveness check."""
    rt = get_studio_runtime()
    return {
        "ok": True,
        "service": "adaptive-ai-audio-studio",
        "api_version": "v1",
        "app_version": APP_VERSION,
        "orchestrated": rt.paths.orchestrated,
        "data_dir": str(rt.paths.data_dir),
    }


@router.get("/ready")
async def v1_ready() -> dict[str, Any]:
    """Readiness probe confirming SQLite store, storage dirs, and job worker pool are active."""
    rt = get_studio_runtime()
    hw = probe_hardware(rt.paths)
    return {
        "ok": rt.ready,
        "ready": rt.ready,
        "tier": hw.tier,
        "core_broker_online": hw.core_broker_online,
        "db_exists": rt.paths.db_path.is_file(),
    }


@router.get("/hardware")
async def v1_hardware() -> dict[str, Any]:
    """Return live host CPU/RAM/VRAM/pagefile/disk/Core snapshot and T0-T4 tier."""
    rt = get_studio_runtime()
    return {"ok": True, "hardware": probe_hardware(rt.paths).to_dict()}


@router.get("/capabilities")
async def v1_capabilities() -> dict[str, Any]:
    """Expose Audio Studio capabilities, modes, and implemented job handlers."""
    rt = get_studio_runtime()
    hw = probe_hardware(rt.paths)
    return {
        "ok": True,
        "api_version": "v1",
        "app_version": APP_VERSION,
        "modes": ["electron", "headless", "cli", "http_api", "mcp"],
        "tier": hw.tier,
        "tier_policy": hw.tier_policy,
        "supported_tasks": sorted(rt.jobs._handlers.keys()),
        "capabilities": list(SUPPORTED_CAPABILITIES),
        "supported_backends": list(SUPPORTED_BACKENDS),
        "runtime_backends": probe_available_runtime_backends(),
        "active_selections": rt.registry.get_active_selections(),
        "configuration_profile": rt.registry.get_configuration_profile()["profile"],
        "limits": {
            "max_upload_bytes": 512 * 1024 * 1024,
            "usable_ram_budget_mb": hw.usable_ram_budget_mb,
        },
    }


@router.get("/models")
async def v1_models(
    role: str | None = Query(default=None),
    state: str | None = Query(default=None),
) -> dict[str, Any]:
    """List declarative Audio Studio models and their lifecycle states."""
    rt = get_studio_runtime()
    models = rt.registry.list_models(role=role, state=state)
    return {"ok": True, "count": len(models), "models": models}


@router.get("/models/recommend")
async def v1_models_recommend(priority: str = Query(default="balanced")) -> dict[str, Any]:
    """Recommend best explainable models per role for the measured host hardware tier."""
    rt = get_studio_runtime()
    return rt.registry.recommend_models(probe_hardware(rt.paths), priority=priority)


@router.post("/models/register")
async def v1_models_register(manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate and register or update a custom declarative `ModelAdapterContractV1` manifest."""
    rt = get_studio_runtime()
    return rt.registry.register_custom_manifest_payload(manifest)


@router.get("/models/{model_id:path}/contract")
async def v1_model_contract(model_id: str) -> dict[str, Any]:
    """Return the versioned `ModelAdapterContractV1` declaration for a registered model."""
    rt = get_studio_runtime()
    m = rt.registry.get_manifest(model_id)
    info = rt.registry.get_model(model_id)
    if m is None or info is None:
        raise StudioError(
            f"Unknown model_id '{model_id}'",
            error_code="model_not_found",
            stage="model_registry",
            retryable=False,
            status_code=404,
        )
    return {
        "ok": True,
        "model_id": model_id,
        "state": info["state"],
        "contract": m.to_contract().to_dict(),
    }


class CapabilitySwapRequest(BaseModel):
    """Typed request payload for atomic capability model swapping."""

    model_id: str = Field(..., min_length=1, max_length=256)
    device: str = Field(default="auto", max_length=32)
    backend: str = Field(default="", max_length=32)
    precision: str = Field(default="", max_length=32)
    test_load: bool = True


class ProfileSelectRequest(BaseModel):
    """Typed request payload for switching configuration profile."""

    profile: str = Field(..., min_length=1, max_length=64)
    overrides: dict[str, Any] = Field(default_factory=dict)


@router.get("/capabilities/{capability}/resolve")
async def v1_capability_resolve(
    capability: str,
    model_id: str = Query(default=""),
    device: str = Query(default="auto"),
    backend: str = Query(default=""),
    precision: str = Query(default=""),
) -> dict[str, Any]:
    """Resolve optimal installed model & validated execution backend for `capability`."""
    rt = get_studio_runtime()
    return rt.registry.resolve_capability(
        capability,
        preferred_model_id=model_id,
        preferred_device=device,
        preferred_backend=backend,
        preferred_precision=precision,
    )


@router.post("/capabilities/{capability}/swap")
async def v1_capability_swap(capability: str, req: CapabilitySwapRequest) -> dict[str, Any]:
    """Atomically switch active model for `capability` with rollback on load failure."""
    rt = get_studio_runtime()
    return rt.registry.swap_capability_model(
        capability,
        req.model_id,
        worker_supervisor=rt.workers,
        device=req.device,
        backend=req.backend,
        precision=req.precision,
        test_load=req.test_load,
    )


@router.get("/profiles")
async def v1_profiles_list() -> dict[str, Any]:
    """List built-in configuration profiles and active capability bindings."""
    rt = get_studio_runtime()
    return {
        **rt.registry.get_configuration_profile(),
        "profiles": CONFIGURATION_PROFILES,
    }


@router.post("/profiles/select")
async def v1_profiles_select(req: ProfileSelectRequest) -> dict[str, Any]:
    """Activate a configuration profile (`Low Resource`, `Balanced`, `High Quality`, etc.)."""
    rt = get_studio_runtime()
    return rt.registry.set_configuration_profile(req.profile, overrides=req.overrides)


@router.post("/models/{model_id:path}/install")
async def v1_model_install(model_id: str, req: ModelInstallRequest | None = None) -> dict[str, Any]:
    """Install/stage/download and verify a model atomically."""
    rt = get_studio_runtime()
    src = Path(req.source_path) if (req and req.source_path) else None
    return {"ok": True, "model": rt.registry.install_model(model_id, source_path=src)}


@router.post("/models/{model_id:path}/load")
async def v1_model_load(model_id: str, req: ModelLoadRequest | None = None) -> dict[str, Any]:
    """Warm up an isolated worker process for a model under Core lease."""
    rt = get_studio_runtime()
    body = req or ModelLoadRequest()
    return rt.workers.load_model(
        model_id,
        device=body.device,
        task_type=body.task_type,
        idle_ttl_sec=body.idle_ttl_sec,
        load_params=body.load_params,
        allow_uninstalled=body.allow_uninstalled,
    )


@router.post("/models/{model_id:path}/unload")
async def v1_model_unload(model_id: str) -> dict[str, Any]:
    """Cooperatively unload a warm worker, free VRAM, and release Core lease."""
    rt = get_studio_runtime()
    return rt.workers.unload_model(model_id)


@router.delete("/models/{model_id:path}")
async def v1_model_uninstall(model_id: str) -> dict[str, Any]:
    """Remove an installed model cleanly."""
    rt = get_studio_runtime()
    return {"ok": True, "model": rt.registry.uninstall_model(model_id)}


@router.get("/workers")
async def v1_workers_list() -> dict[str, Any]:
    """List live warm model worker processes and their resource metrics."""
    rt = get_studio_runtime()
    workers = rt.workers.list_workers()
    return {"ok": True, "count": len(workers), "workers": workers}


@router.post("/workers/{model_id:path}/infer")
async def v1_worker_infer(model_id: str, req: WorkerInferRequest) -> dict[str, Any]:
    """Invoke inference on an isolated warm model worker."""
    rt = get_studio_runtime()
    return rt.workers.infer(
        model_id,
        req.payload,
        timeout_sec=req.timeout_sec,
        auto_load=req.auto_load,
    )


@router.post("/workers/{model_id:path}/cancel")
async def v1_worker_cancel(model_id: str) -> dict[str, Any]:
    """Cancel in-flight work on an isolated worker."""
    rt = get_studio_runtime()
    return rt.workers.cancel_worker(model_id)


@router.get("/cache/stats")
async def v1_cache_stats() -> dict[str, Any]:
    """Return multi-layer LRU cache usage statistics across all namespaces."""
    rt = get_studio_runtime()
    return rt.cache.stats()


@router.post("/cache/clear")
async def v1_cache_clear(req: CacheClearRequest | None = None) -> dict[str, Any]:
    """Clear one or all cache namespaces."""
    rt = get_studio_runtime()
    body = req or CacheClearRequest()
    return rt.cache.clear_namespace(body.namespace, include_pinned=body.include_pinned)


@router.post("/artifacts/upload")
async def v1_upload_artifact(
    file: UploadFile = File(...),
    kind: str = Query(default="uploaded_audio", max_length=64),
) -> dict[str, Any]:
    """Stream a binary/audio upload directly into artifact storage."""
    rt = get_studio_runtime()
    artifact = rt.artifacts.save_stream_upload(
        file.file,
        filename=file.filename or "upload.bin",
        kind=kind,
        media_type=file.content_type or "",
    )
    return {"ok": True, "artifact": artifact}


@router.get("/artifacts/{artifact_id}")
async def v1_get_artifact(artifact_id: str) -> dict[str, Any]:
    """Inspect artifact metadata and provenance lineage."""
    rt = get_studio_runtime()
    art = rt.artifacts.get_artifact(artifact_id)
    if not art:
        raise StudioError(
            f"Artifact not found: {artifact_id}",
            error_code="artifact_not_found",
            stage="artifacts",
            retryable=False,
            status_code=404,
        )
    return {"ok": True, "artifact": art}


@router.get("/artifacts/{artifact_id}/download")
async def v1_download_artifact(artifact_id: str) -> FileResponse:
    """Download an artifact payload via streaming FileResponse."""
    rt = get_studio_runtime()
    art = rt.artifacts.get_artifact(artifact_id)
    if not art:
        raise StudioError(
            f"Artifact not found: {artifact_id}",
            error_code="artifact_not_found",
            stage="artifacts",
            retryable=False,
            status_code=404,
        )
    file_path: Path = rt.artifacts.resolve_artifact_path(artifact_id)
    return FileResponse(
        path=str(file_path),
        media_type=art.get("media_type") or "application/octet-stream",
        filename=file_path.name,
    )


@router.post("/jobs")
async def v1_submit_job(
    req: JobCreateRequest,
    idempotency_key: str = Header(default="", alias="Idempotency-Key"),
) -> dict[str, Any]:
    """Submit a persistent, cancellable asynchronous job."""
    rt = get_studio_runtime()
    key = req.idempotency_key or idempotency_key
    job, deduplicated = rt.jobs.create_and_submit(
        task_type=req.task_type,
        input_data=req.input,
        parameters=req.parameters,
        resource_profile=req.resource_profile,
        idempotency_key=key,
        resumable=req.resumable,
        execute_async=True,
    )
    return {"ok": True, "deduplicated": deduplicated, "job": job}


@router.get("/jobs")
async def v1_list_jobs(
    status: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
) -> dict[str, Any]:
    """List recent persistent studio jobs."""
    rt = get_studio_runtime()
    jobs = rt.jobs.list_jobs(status=status, limit=limit)
    return {"ok": True, "count": len(jobs), "jobs": jobs}


@router.get("/jobs/{job_id}")
async def v1_job_status(job_id: str) -> dict[str, Any]:
    """Fetch persistent status, stage, progress, timings, and errors for a job."""
    rt = get_studio_runtime()
    job = rt.jobs.get_job(job_id)
    if not job:
        raise StudioError(
            f"Job not found: {job_id}",
            error_code="job_not_found",
            stage="jobs",
            retryable=False,
            status_code=404,
        )
    return {"ok": True, "job": job}


@router.get("/jobs/{job_id}/events")
async def v1_job_events(
    job_id: str,
    after_seq: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """Fetch persisted lifecycle event log for a job."""
    rt = get_studio_runtime()
    job = rt.jobs.get_job(job_id)
    if not job:
        raise StudioError(
            f"Job not found: {job_id}",
            error_code="job_not_found",
            stage="jobs",
            retryable=False,
            status_code=404,
        )
    return {"ok": True, "job_id": job_id, "events": rt.jobs.get_events(job_id, after_seq=after_seq)}


@router.post("/jobs/{job_id}/cancel")
async def v1_job_cancel(job_id: str) -> dict[str, Any]:
    """Cancel a running or queued job."""
    rt = get_studio_runtime()
    return {"ok": True, "job": rt.jobs.cancel_job(job_id)}


@router.get("/resources/leases")
async def v1_resource_leases() -> dict[str, Any]:
    """Return live Core or standalone runtime leases and hardware budget view."""
    rt = get_studio_runtime()
    core_online = rt.resources.is_core_online()
    hw = rt.resources.get_hardware()
    leases = rt.resources.list_leases()
    return {
        "ok": True,
        "standalone_mode": not core_online,
        "mode": "jarvis_core" if core_online else "standalone",
        "core_url": rt.resources.core_url,
        "leases": leases,
        "hardware": hw,
    }


@router.get("/resources/status")
async def v1_resource_status() -> dict[str, Any]:
    """Unified Core / Standalone resource status view."""
    return await v1_resource_leases()


@router.get("/resources/snapshots")
async def v1_resource_snapshots() -> dict[str, Any]:
    """List saved and restored Core exclusive-mode snapshots."""
    rt = get_studio_runtime()
    snaps = rt.resources.list_snapshots()
    return {"ok": True, "count": len(snaps), "snapshots": snaps}


@router.post("/resources/restore")
async def v1_resource_restore(req: RestoreSnapshotRequest) -> dict[str, Any]:
    """Restore a saved Core snapshot after an exclusive GPU session finishes."""
    rt = get_studio_runtime()
    return rt.resources.restore_snapshot(
        snapshot_id=req.snapshot_id,
        trigger_lease_id=req.trigger_lease_id,
    )


@router.get("/resources/toolchain")
async def v1_resource_toolchain() -> dict[str, Any]:
    """Inspect Core shared toolchain binaries and cache locations."""
    rt = get_studio_runtime()
    return rt.resources.get_toolchain()


@router.post("/transcribe")
async def v1_transcribe(req: TranscribeRequest) -> dict[str, Any]:
    """Transcribe an uploaded artifact or local audio/video file using Silero VAD + ASR worker."""
    rt = get_studio_runtime()
    if req.artifact_id:
        audio_path = rt.artifacts.resolve_artifact_path(req.artifact_id)
    elif req.audio_path:
        audio_path = Path(req.audio_path)
    else:
        raise StudioError(
            "Transcribe requires artifact_id or audio_path",
            error_code="missing_audio_input",
            stage="validation",
            retryable=False,
            status_code=400,
        )
    return rt.asr.transcribe_file(
        audio_path,
        model_id=req.model_id,
        device=req.device,
        language=req.language,
        hotwords=req.hotwords,
        initial_prompt=req.initial_prompt,
        use_vad=req.use_vad,
        beam_size=req.beam_size,
        word_timestamps=req.word_timestamps,
        export_formats=req.export_formats,
        source_artifact_id=req.artifact_id,
    )


@router.post("/benchmark/run")
async def v1_benchmark_run(req: BenchmarkRunRequest | None = None) -> dict[str, Any]:
    """Run reproducible Audio Studio evaluation benchmark suite."""
    rt = get_studio_runtime()
    body = req or BenchmarkRunRequest()
    if body.suite == "asr_indian_english":
        return run_asr_indian_english_benchmark(
            rt.paths,
            rt.asr,
            rt.resources,
            test_coresidency=body.test_coresidency,
        )
    if body.suite == "tts_engines":
        return benchmark_tts_engines(rt.paths, rt.tts, rt.resources)
    raise StudioError(
        f"Unsupported benchmark suite '{body.suite}' (expected 'asr_indian_english' or 'tts_engines')",
        error_code="unsupported_benchmark_suite",
        stage="benchmark",
        retryable=False,
        status_code=400,
    )


@router.get("/voices")
async def v1_voices_list(include_deleted: bool = Query(default=False)) -> dict[str, Any]:
    """List managed speech presets and user voice profiles."""
    rt = get_studio_runtime()
    profiles = rt.voices.list_profiles(include_deleted=include_deleted)
    return {"ok": True, "count": len(profiles), "voices": profiles}


@router.post("/voices/clone")
async def v1_voices_clone(req: CloneVoiceRequest) -> dict[str, Any]:
    """Register a consent-gated, quality-checked cloned voice profile."""
    rt = get_studio_runtime()
    profile = rt.voices.register_cloned_profile(
        display_name=req.display_name,
        owner=req.owner,
        permission_source=req.permission_source,
        consent_scope=req.consent_scope,
        explicit_consent=req.explicit_consent,
        reference_artifact_id=req.reference_artifact_id,
        reference_audio_path=req.reference_audio_path,
        reference_text=req.reference_text,
        language=req.language,
        backend_model=req.backend_model,
        speaker_name=req.speaker_name,
        voice_id=req.voice_id,
    )
    return {"ok": True, "voice": profile}


@router.delete("/voices/{voice_id}")
async def v1_voices_delete(voice_id: str) -> dict[str, Any]:
    """Delete a user/cloned voice profile, its reference files, and its conditioning cache."""
    rt = get_studio_runtime()
    return rt.voices.delete_profile(voice_id)


@router.post("/tts")
async def v1_tts_synthesize(req: TtsSynthesizeRequest) -> dict[str, Any]:
    """Synthesize expressive speech using managed voice profiles, prosody plan, and warm workers."""
    rt = get_studio_runtime()
    return rt.tts.synthesize(
        req.text,
        voice_id=req.voice_id,
        language=req.language,
        emotion=req.emotion,
        intensity=req.intensity,
        rate=req.rate,
        pause_after_ms=req.pause_after_ms,
        delivery_plan=req.delivery_plan,
        model_id=req.model_id,
        device=req.device,
        output_format=req.output_format,
        context=req.context,
    )


@router.post("/enhance")
async def v1_enhance_audio(req: EnhanceAudioRequest) -> dict[str, Any]:
    """Run non-destructive float32 DSP mastering or bypass from original source artifact."""
    rt = get_studio_runtime()
    return rt.dsp.process_audio(
        artifact_id=req.artifact_id,
        audio_path=req.audio_path,
        profile=req.profile,
        bypass=req.bypass,
        params=req.params,
    )


@router.post("/dsp/qc")
async def v1_dsp_qc(req: EnhanceAudioRequest) -> dict[str, Any]:
    """Inspect LUFS, true-peak dBTP, RMS dBFS, DC offset, and NaN/clipping QC metrics."""
    import soundfile as sf

    rt = get_studio_runtime()
    src_path, _ = rt.dsp._resolve_input(req.artifact_id, req.audio_path)
    pcm, sr = sf.read(str(src_path), dtype="float32")
    return {"ok": True, "qc": measure_audio_qc(pcm, sr)}


@router.post("/stems/separate")
async def v1_stems_separate(req: StemSeparateRequest) -> dict[str, Any]:
    """Separate audio into vocals, drums, bass, other, and instrumental stems under Core lease."""
    rt = get_studio_runtime()
    return rt.dsp.separate_stems(
        artifact_id=req.artifact_id,
        audio_path=req.audio_path,
        model_name=req.model_name,
        device=req.device,
    )


@router.post("/conversation/start")
async def v1_conversation_start(req: ConversationStartRequest | None = None) -> dict[str, Any]:
    """Start a real-time duplex voice conversation session protected by Core P0 lease."""
    rt = get_studio_runtime()
    body = req or ConversationStartRequest()
    sess = rt.conversations.start_session(voice_id=body.voice_id, asr_model_id=body.asr_model_id)
    return sess.status()


@router.get("/conversation/{session_id}")
async def v1_conversation_status(session_id: str) -> dict[str, Any]:
    """Return live state, P0 lease, turn history, and latency metrics for a session."""
    rt = get_studio_runtime()
    return rt.conversations.get_session(session_id).status()


@router.post("/conversation/{session_id}/turn")
async def v1_conversation_turn(session_id: str, req: ConversationTurnRequest) -> dict[str, Any]:
    """Run a single duplex turn (`ASR -> response -> clause-streamed TTS` with optional barge-in)."""
    rt = get_studio_runtime()
    sess = rt.conversations.get_session(session_id)
    if req.pcm16_b64:
        pcm16 = np.frombuffer(base64.b64decode(req.pcm16_b64), dtype=np.int16)
        pcm = (pcm16.astype(np.float32) / 32767.0)
    else:
        pcm = np.zeros(0, dtype=np.float32)
    result = sess.run_turn_from_audio(
        pcm,
        sample_rate=req.sample_rate,
        user_text_override=req.user_text_override,
        assistant_reply_override=req.assistant_reply_override,
        simulate_barge_in_after_ms=req.simulate_barge_in_after_ms,
    )
    try:
        from studio.memfab_hook import log_voice_turn

        u_txt = req.user_text_override or (result.get("user_text") if isinstance(result, dict) else None)
        a_txt = req.assistant_reply_override or (
            (result.get("assistant_full_text") or result.get("assistant_heard_text") or result.get("assistant_text") or result.get("reply"))
            if isinstance(result, dict) else None
        )
        t_idx = (result.get("turn_id") if isinstance(result, dict) and result.get("turn_id") is not None else (result.get("turn_index") if isinstance(result, dict) else None))
        log_voice_turn(session_id, u_txt, a_txt, turn_idx=t_idx)
    except Exception:
        pass
    return result


@router.post("/conversation/{session_id}/barge-in")
async def v1_conversation_barge_in(session_id: str) -> dict[str, Any]:
    """Immediately interrupt active TTS output and measure <200ms barge-in latency."""
    rt = get_studio_runtime()
    return rt.conversations.get_session(session_id).trigger_barge_in()


@router.post("/conversation/{session_id}/stop")
async def v1_conversation_stop(session_id: str) -> dict[str, Any]:
    """Terminate conversation session cleanly and release Core P0 lease."""
    rt = get_studio_runtime()
    return rt.conversations.stop_session(session_id)


@router.websocket("/ws/conversation/{session_id}")
async def v1_conversation_ws(websocket: WebSocket, session_id: str) -> None:
    """Full-duplex JSON/PCM WebSocket channel for real-time voice interaction & barge-in."""
    rt = get_studio_runtime()
    sess = rt.conversations.get_session(session_id)
    await websocket.accept()
    await websocket.send_json({"type": "ready", "session_id": session_id, "state": sess.state})
    try:
        while True:
            msg = await websocket.receive_json()
            mtype = str(msg.get("type") or "").strip().lower()
            if mtype == "mic_pcm16":
                pcm16 = np.frombuffer(base64.b64decode(str(msg.get("pcm16_b64") or "")), dtype=np.int16)
                pcm = pcm16.astype(np.float32) / 32767.0
                res = sess.ingest_mic_frame(
                    pcm,
                    sample_rate=int(msg.get("sample_rate", 16000)),
                    partial_text_hint=msg.get("partial_text"),
                )
                await websocket.send_json({"type": "mic_ack", **res})
                for out_ev in sess.drain_outbound():
                    await websocket.send_json(out_ev)
            elif mtype == "turn":
                raw_b64 = str(msg.get("pcm16_b64") or "")
                pcm = (
                    np.frombuffer(base64.b64decode(raw_b64), dtype=np.int16).astype(np.float32) / 32767.0
                    if raw_b64
                    else np.zeros(0, dtype=np.float32)
                )
                turn_out = sess.run_turn_from_audio(
                    pcm,
                    sample_rate=int(msg.get("sample_rate", 16000)),
                    user_text_override=str(msg.get("user_text") or ""),
                    assistant_reply_override=str(msg.get("assistant_reply") or ""),
                )
                for out_ev in sess.drain_outbound():
                    await websocket.send_json(out_ev)
                await websocket.send_json({"type": "turn_done", **turn_out})
            elif mtype == "barge_in":
                ev = sess.trigger_barge_in(reason="ws_client_barge_in")
                await websocket.send_json(ev)
            elif mtype == "stop":
                st = sess.stop()
                await websocket.send_json({"type": "stopped", **st})
                break
            else:
                await websocket.send_json({"type": "error", "error": f"Unknown WS message type: {mtype}"})
    except WebSocketDisconnect:
        pass
    finally:
        if sess.state != "ENDED":
            sess.stop()


@router.post("/diarize")
async def v1_diarize(req: DiarizeRequest) -> dict[str, Any]:
    """Run Core-leased speaker diarization, word alignment, and multi-format meeting exports."""
    rt = get_studio_runtime()
    return rt.diarization.diarize(
        artifact_id=req.artifact_id,
        audio_path=req.audio_path,
        asr_model_id=req.asr_model_id,
        diarization_backend=req.diarization_backend,
        num_speakers=req.num_speakers,
        min_speakers=req.min_speakers,
        max_speakers=req.max_speakers,
        channel_mode=req.channel_mode,
        language=req.language,
        hotwords=req.hotwords,
        speaker_map=req.speaker_map,
        export_formats=req.export_formats,
        unknown_margin=req.unknown_margin,
    )


@router.get("/diarize/{diarization_id}")
async def v1_diarize_get(diarization_id: str) -> dict[str, Any]:
    """Fetch a persisted diarization session, speaker stats, and export URIs."""
    rt = get_studio_runtime()
    return rt.diarization.get_session(diarization_id)


@router.patch("/diarize/{diarization_id}/speakers")
@router.post("/diarize/{diarization_id}/speakers")
async def v1_diarize_rename_speakers(diarization_id: str, req: DiarizeRenameRequest) -> dict[str, Any]:
    """Map raw speaker labels (`Speaker 1`, ...) to human names and regenerate exports."""
    rt = get_studio_runtime()
    return rt.diarization.apply_speaker_map(
        diarization_id,
        req.speaker_map,
        export_formats=req.export_formats,
    )


@router.post("/telephony/calls")
async def v1_telephony_create(req: TelephonyCallCreateRequest) -> dict[str, Any]:
    """Draft a bounded outbound call after validating brief, AI disclosure, DNC, and preset voice."""
    rt = get_studio_runtime()
    return rt.telephony.create_call_draft(
        req.brief,
        provider=req.provider,
        submit_for_approval=req.submit_for_approval,
    )


@router.get("/telephony/calls/{call_id}")
async def v1_telephony_get(call_id: str) -> dict[str, Any]:
    """Fetch bounded outbound call state and masked transcript."""
    rt = get_studio_runtime()
    return rt.telephony.get_call(call_id)


@router.post("/telephony/calls/{call_id}/approve")
async def v1_telephony_approve(call_id: str) -> dict[str, Any]:
    """Approve and originate a drafted call under Core P0 (`priority=100, protected_p0=True`)."""
    rt = get_studio_runtime()
    return rt.telephony.approve_and_dial(call_id)


@router.post("/telephony/calls/{call_id}/turn")
async def v1_telephony_turn(call_id: str, req: TelephonyTurnRequest) -> dict[str, Any]:
    """Process a telephony turn through G.711 codec, ASR, injection/opt-out guard, and preset TTS."""
    rt = get_studio_runtime()
    return rt.telephony.process_turn(
        call_id,
        caller_text=req.caller_text,
        audio_b64=req.audio_b64,
        audio_encoding=req.audio_encoding,
        sample_rate=req.sample_rate,
        asr_model_id=req.asr_model_id,
        synthesize_reply=req.synthesize_reply,
    )


@router.post("/telephony/webhook/status")
async def v1_telephony_webhook(req: TelephonyWebhookRequest) -> dict[str, Any]:
    """Handle provider webhook terminal state transitions and release P0 lease cleanly."""
    rt = get_studio_runtime()
    return rt.telephony.handle_webhook_status(req.call_id, req.status)


@router.post("/music/generate")
async def v1_music_generate(req: MusicGenerateRequest) -> dict[str, Any]:
    """Generate mastered stereo music via Core exclusive mode with automatic workload restoration."""
    rt = get_studio_runtime()
    return rt.music.generate_music(
        req.prompt,
        duration_s=req.duration_s,
        bpm=req.bpm,
        style=req.style,
        seed=req.seed,
        model_id=req.model_id,
        vram_est_mb=req.vram_est_mb,
        exclusive=req.exclusive,
        auto_restore=req.auto_restore,
    )


@router.post("/sfx/generate")
async def v1_sfx_generate(req: SfxGenerateRequest) -> dict[str, Any]:
    """Generate or fetch cached stereo SFX & Foley mastered cleanly."""
    rt = get_studio_runtime()
    return rt.music.generate_sfx(
        req.prompt,
        duration_s=req.duration_s,
        seed=req.seed,
        master=req.master,
    )


@router.post("/dub")
async def v1_dub_media(req: DubMediaRequest) -> dict[str, Any]:
    """Run end-to-end audio/video dubbing with speaker casting, timing fit, ducked bed & muxing."""
    rt = get_studio_runtime()
    return rt.dubbing.dub_media(
        artifact_id=req.artifact_id,
        media_path=req.media_path,
        target_language=req.target_language,
        asr_model_id=req.asr_model_id,
        num_speakers=req.num_speakers,
        voice_cast=req.voice_cast,
        glossary=req.glossary,
        translation_overrides=req.translation_overrides,
        background_bed_path=req.background_bed_path,
        separate_bed=req.separate_bed,
        duck_gain=req.duck_gain,
        timing_fit=req.timing_fit,
    )


@router.post("/longform/render")
async def v1_longform_render(req: LongformRenderRequest) -> dict[str, Any]:
    """Render chapterized audiobook / longform narration with voice switches and pauses."""
    rt = get_studio_runtime()
    return rt.dubbing.render_longform(
        req.script_text,
        default_voice=req.default_voice,
        voice_map=req.voice_map,
        chapter_pause_ms=req.chapter_pause_ms,
        export_m4b=req.export_m4b,
    )


@router.post("/admin/backup")
async def v1_admin_backup(req: DatabaseBackupRequest | None = None) -> dict[str, Any]:
    """Create a crash-safe online SQLite WAL backup of Audio Studio state."""
    rt = get_studio_runtime()
    target = (req.path.strip() if req else "") or str(rt.paths.data_dir / "backups" / "studio_backup.db")
    return rt.db.backup_to(Path(target))


@router.post("/admin/restore")
async def v1_admin_restore(req: DatabaseBackupRequest) -> dict[str, Any]:
    """Restore Audio Studio SQLite state from an integrity-checked backup file."""
    rt = get_studio_runtime()
    if not req.path.strip():
        raise StudioError("Backup `path` is required", error_code="invalid_backup_path", stage="admin", status_code=400)
    try:
        return rt.db.restore_from(Path(req.path))
    except FileNotFoundError as exc:
        raise StudioError(str(exc), error_code="backup_not_found", stage="admin", status_code=404) from exc
    except Exception as exc:
        raise StudioError(str(exc), error_code="restore_failed", stage="admin", status_code=400) from exc


class MicTestRequest(BaseModel):
    """Typed request payload for physical microphone diagnostic capture."""

    device_index: int | None = None
    duration_s: float = Field(default=0.8, ge=0.1, le=10.0)
    channels: int = Field(default=1, ge=1, le=2)


class PlaybackTestRequest(BaseModel):
    """Typed request payload for playback speaker diagnostic tone."""

    device_index: int | None = None
    frequency_hz: float = Field(default=440.0, ge=80.0, le=8000.0)
    duration_s: float = Field(default=0.25, ge=0.05, le=5.0)
    amplitude: float = Field(default=0.08, ge=0.01, le=0.5)
    cancel_after_s: float | None = Field(default=None, ge=0.02, le=5.0)


class LoopbackTestRequest(BaseModel):
    """Typed request payload for Windows WASAPI loopback validation."""

    test_wav_path: str = Field(..., min_length=1, max_length=512)
    output_device_index: int | None = None
    amplitude_scale: float = Field(default=0.25, ge=0.02, le=0.8)


@router.get("/devices")
async def v1_devices_list() -> dict[str, Any]:
    """Enumerate Windows audio input, output, and loopback devices cleanly."""
    return enumerate_audio_devices()


@router.post("/devices/mic-test")
async def v1_devices_mic_test(req: MicTestRequest | None = None) -> dict[str, Any]:
    """Open physical microphone briefly, measure signal quality & VAD, and delete temp WAV."""
    rt = get_studio_runtime()
    body = req or MicTestRequest()
    silero = rt.paths.models_dir / "studio_silero-vad-v5" / "silero_vad_v5.onnx"
    return record_mic_diagnostic(
        device_index=body.device_index,
        duration_s=body.duration_s,
        channels=body.channels,
        keep_temp_file=False,
        silero_onnx_path=silero if silero.is_file() else None,
    )


@router.post("/devices/playback-test")
async def v1_devices_playback_test(req: PlaybackTestRequest | None = None) -> dict[str, Any]:
    """Play a diagnostic sine tone through selected Windows output device."""
    body = req or PlaybackTestRequest()
    return playback_diagnostic(
        device_index=body.device_index,
        frequency_hz=body.frequency_hz,
        duration_s=body.duration_s,
        amplitude=body.amplitude,
        cancel_after_s=body.cancel_after_s,
    )


@router.post("/devices/loopback-test")
async def v1_devices_loopback_test(req: LoopbackTestRequest) -> dict[str, Any]:
    """Play test WAV through speakers and validate WASAPI loopback capture vs original."""
    p = Path(req.test_wav_path)
    if not p.is_file():
        raise StudioError(
            f"Test WAV not found: {p}",
            error_code="audio_not_found",
            stage="loopback",
            retryable=False,
            status_code=404,
        )
    return loopback_validation(
        p,
        output_device_index=req.output_device_index,
        amplitude_scale=req.amplitude_scale,
    )


class AcousticMicTestRequest(BaseModel):
    """Typed request payload for physical speaker->microphone->VAD->ASR acoustic path validation."""

    test_wav_path: str = Field(..., min_length=1, max_length=512)
    expected_text: str = Field(default="", max_length=2048)
    mic_device_index: int | None = None
    output_device_index: int | None = None
    amplitude_scale: float = Field(default=0.22, ge=0.02, le=0.25)
    asr_model_id: str = Field(default="auto", max_length=128)


@router.post("/devices/acoustic-mic-test")
async def v1_devices_acoustic_mic_test(req: AcousticMicTestRequest) -> dict[str, Any]:
    """Validate physical speaker -> physical microphone -> Silero VAD -> ASR acoustic path."""
    p = Path(req.test_wav_path)
    if not p.is_file():
        raise StudioError(
            f"Test WAV not found: {p}",
            error_code="audio_not_found",
            stage="acoustic_mic_validation",
            retryable=False,
            status_code=404,
        )
    rt = get_studio_runtime()
    silero = rt.paths.models_dir / "studio_silero-vad-v5" / "silero_vad_v5.onnx"
    return acoustic_mic_validation(
        p,
        expected_text=req.expected_text,
        mic_device_index=req.mic_device_index,
        output_device_index=req.output_device_index,
        amplitude_scale=req.amplitude_scale,
        silero_onnx_path=silero if silero.is_file() else None,
        asr_service=rt.asr,
        asr_model_id=req.asr_model_id,
    )


class PipelinePlanRequest(BaseModel):
    """Typed request payload for inspecting a DAG ExecutionPlan before execution."""

    pipeline_id: str = Field(default="")
    pipeline_spec: dict[str, Any] | None = None
    model_overrides: dict[str, str] = Field(default_factory=dict)
    device_overrides: dict[str, str] = Field(default_factory=dict)
    node_overrides: dict[str, str] = Field(default_factory=dict)
    interactive: bool = False
    streaming_required: bool = False


class PipelineExecuteRequest(BaseModel):
    """Typed request payload for running or resuming a DAG pipeline."""

    inputs: dict[str, Any] = Field(default_factory=dict)
    model_overrides: dict[str, str] = Field(default_factory=dict)
    device_overrides: dict[str, str] = Field(default_factory=dict)
    node_overrides: dict[str, str] = Field(default_factory=dict)
    resume_run_id: str = ""


class PipelineImportRequest(BaseModel):
    """Typed request payload for importing JSON/YAML pipeline specs."""

    payload: str | dict[str, Any]


@router.get("/pipelines")
async def v1_pipelines_list(templates_only: bool = Query(default=False)) -> dict[str, Any]:
    """List saved DAG pipelines and prebuilt templates."""
    rt = get_studio_runtime()
    items = rt.pipelines.list_pipelines(templates_only=templates_only)
    return {"ok": True, "count": len(items), "pipelines": items}


@router.post("/pipelines")
async def v1_pipelines_save(spec: dict[str, Any]) -> dict[str, Any]:
    """Create or update a versioned custom DAG pipeline specification."""
    rt = get_studio_runtime()
    saved = rt.pipelines.save_pipeline(spec)
    return {"ok": True, "pipeline": saved}


@router.get("/pipelines/stages/contracts")
async def v1_pipelines_stage_contracts() -> dict[str, Any]:
    """List supported DAG stage types and their declared I/O & capability contracts."""
    return {"ok": True, "contracts": {k: v.to_dict() for k, v in STAGE_CONTRACTS.items()}}


@router.post("/pipelines/import")
async def v1_pipelines_import(req: PipelineImportRequest) -> dict[str, Any]:
    """Import a portable JSON/YAML pipeline definition and inspect host model compatibility."""
    rt = get_studio_runtime()
    return rt.pipelines.import_pipeline(req.payload)


@router.post("/pipelines/plan")
async def v1_pipelines_plan(req: PipelinePlanRequest) -> dict[str, Any]:
    """Generate a resource-aware ExecutionPlan without starting stage execution."""
    rt = get_studio_runtime()
    target: str | dict[str, Any] = req.pipeline_spec if req.pipeline_spec else req.pipeline_id
    if not target:
        raise StudioError("Provide pipeline_id or pipeline_spec", error_code="missing_pipeline", stage="pipeline", status_code=400)
    plan = rt.pipelines.plan_pipeline(
        target,
        model_overrides=req.model_overrides,
        device_overrides=req.device_overrides,
        node_overrides=req.node_overrides,
        interactive=req.interactive,
        streaming_required=req.streaming_required,
    )
    return {"ok": True, "plan": plan.to_dict()}


@router.get("/pipelines/runs")
async def v1_pipeline_runs_list(limit: int = Query(default=25, ge=1, le=200)) -> dict[str, Any]:
    """List recent DAG pipeline execution runs and checkpoints."""
    rt = get_studio_runtime()
    runs = rt.pipelines.list_runs(limit=limit)
    return {"ok": True, "count": len(runs), "runs": runs}


@router.get("/pipelines/runs/{run_id}")
async def v1_pipeline_run_get(run_id: str) -> dict[str, Any]:
    """Inspect a DAG pipeline execution run, stage states, checkpoints & logs."""
    rt = get_studio_runtime()
    return rt.pipelines.get_run(run_id)


@router.post("/pipelines/runs/{run_id}/resume")
async def v1_pipeline_run_resume(run_id: str, req: PipelineExecuteRequest | None = None) -> dict[str, Any]:
    """Resume a partially completed or failed pipeline run without re-running completed stages."""
    rt = get_studio_runtime()
    run = rt.pipelines.get_run(run_id)
    body = req or PipelineExecuteRequest()
    return rt.pipelines.execute_pipeline(
        run["pipeline_id"],
        inputs=body.inputs or None,
        model_overrides=body.model_overrides,
        device_overrides=body.device_overrides,
        node_overrides=body.node_overrides,
        resume_run_id=run_id,
    )


@router.post("/pipelines/runs/{run_id}/cancel")
async def v1_pipeline_run_cancel(run_id: str) -> dict[str, Any]:
    """Request immediate cancellation of a running pipeline."""
    rt = get_studio_runtime()
    return rt.pipelines.cancel_run(run_id)


@router.get("/pipelines/{pipeline_id}")
async def v1_pipeline_get(pipeline_id: str) -> dict[str, Any]:
    """Get a single pipeline specification by ID."""
    rt = get_studio_runtime()
    return {"ok": True, "pipeline": rt.pipelines.get_pipeline(pipeline_id)}


@router.delete("/pipelines/{pipeline_id}")
async def v1_pipeline_delete(pipeline_id: str) -> dict[str, Any]:
    """Delete a custom pipeline specification (built-in templates are protected)."""
    rt = get_studio_runtime()
    return rt.pipelines.delete_pipeline(pipeline_id)


@router.get("/pipelines/{pipeline_id}/export")
async def v1_pipeline_export(pipeline_id: str, format: str = Query(default="json")) -> dict[str, Any]:
    """Export a portable JSON or YAML pipeline definition."""
    rt = get_studio_runtime()
    return rt.pipelines.export_pipeline(pipeline_id, fmt=format)


@router.post("/pipelines/{pipeline_id}/execute")
async def v1_pipeline_execute(pipeline_id: str, req: PipelineExecuteRequest | None = None) -> dict[str, Any]:
    """Execute a saved DAG pipeline or template with checkpointing."""
    rt = get_studio_runtime()
    body = req or PipelineExecuteRequest()
    return rt.pipelines.execute_pipeline(
        pipeline_id,
        inputs=body.inputs,
        model_overrides=body.model_overrides,
        device_overrides=body.device_overrides,
        node_overrides=body.node_overrides,
        resume_run_id=body.resume_run_id,
    )


class BrainInvokeHttpRequest(BaseModel):
    """Typed HTTP payload for external Master Brain capability invocation."""

    capability: str
    input_data: dict[str, Any] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    model_id: str = ""
    device: str = "auto"
    execution_mode: str = "sync"
    correlation_id: str = ""
    contract_version: str = "1.0.0"


@router.get("/brain/contract")
async def v1_brain_contract() -> dict[str, Any]:
    """Export versioned Audio Studio capability contract for external Master Brain clients."""
    rt = get_studio_runtime()
    return export_brain_contract(rt)


@router.post("/brain/invoke")
async def v1_brain_invoke(req: BrainInvokeHttpRequest) -> dict[str, Any]:
    """Invoke an Audio Studio capability via the decoupled versioned Master Brain contract."""
    rt = get_studio_runtime()
    res = invoke_brain_capability(
        rt,
        BrainInvokeRequestV1(
            capability=req.capability,
            input_data=req.input_data,
            parameters=req.parameters,
            model_id=req.model_id,
            device=req.device,
            execution_mode=req.execution_mode,
            correlation_id=req.correlation_id,
            contract_version=req.contract_version,
        ),
    )
    return res.to_dict()


@router.get("/nodes")
async def v1_nodes_list() -> dict[str, Any]:
    """List registered worker nodes alongside the local node capability summary."""
    rt = get_studio_runtime()
    remote = rt.node_registry.list_nodes(refresh_health=True)
    return {
        "ok": True,
        "count": len(remote),
        "nodes": remote,
        "local_node": local_node_advertisement(rt.paths, rt.registry),
    }


@router.post("/nodes/register")
async def v1_nodes_register(payload: dict[str, Any]) -> dict[str, Any]:
    """Register or update a distributed worker node advertisement."""
    rt = get_studio_runtime()
    adv = rt.node_registry.register(payload)
    return {"ok": True, "node": adv.to_dict()}


@router.post("/nodes/heartbeat")
async def v1_nodes_heartbeat(payload: dict[str, Any]) -> dict[str, Any]:
    """Record heartbeat and dynamic capacity update from a worker node."""
    rt = get_studio_runtime()
    node_id = str(payload.get("node_id") or "")
    adv = rt.node_registry.heartbeat(node_id, payload)
    return {"ok": True, "node": adv.to_dict()}


@router.post("/nodes/{node_id}/revoke")
async def v1_nodes_revoke(node_id: str) -> dict[str, Any]:
    """Revoke trust for a distributed worker node so no further work is dispatched to it."""
    rt = get_studio_runtime()
    return rt.node_registry.revoke(node_id)


@router.post("/nodes/schedule")
async def v1_nodes_schedule(payload: dict[str, Any]) -> dict[str, Any]:
    """Dry-run cost-aware scheduler decision across registered nodes."""
    rt = get_studio_runtime()
    decision = rt.distributed.scheduler.select_node(
        stage_type=str(payload.get("stage_type") or "asr"),
        capability=str(payload.get("capability") or ""),
        model_id=str(payload.get("model_id") or ""),
        required_vram_mb=int(payload.get("required_vram_mb") or 0),
        input_bytes=int(payload.get("input_bytes") or 0),
        preferred_node=str(payload.get("preferred_node") or ""),
    )
    return {"ok": True, **decision}


@router.post("/nodes/artifacts/chunk")
async def v1_nodes_artifact_chunk(request: Request) -> dict[str, Any]:
    """Authenticated chunked SHA-256 artifact upload endpoint for inter-node transfers."""
    rt = get_studio_runtime()
    raw_body = await request.body()
    rt.distributed.signer.verify_headers("POST", str(request.url.path), raw_body, dict(request.headers))
    payload = json.loads(raw_body.decode("utf-8"))
    return rt.distributed.receive_artifact_chunk(payload)


@router.get("/nodes/artifacts/{artifact_name}")
async def v1_nodes_artifact_download(artifact_name: str, request: Request) -> FileResponse:
    """Authenticated download endpoint for verified remote stage output artifacts."""
    rt = get_studio_runtime()
    rt.distributed.signer.verify_headers("GET", str(request.url.path), b"", dict(request.headers))
    safe_name = Path(artifact_name).name
    target = (rt.distributed.transfer_dir / safe_name).resolve()
    if not str(target).startswith(str(rt.distributed.transfer_dir.resolve())) or not target.is_file():
        raise StudioError(f"Distributed artifact '{safe_name}' not found", error_code="artifact_not_found", status_code=404)
    return FileResponse(path=str(target), filename=safe_name)


@router.post("/remote/execute")
async def v1_remote_execute(request: Request) -> dict[str, Any]:
    """Authenticated worker-node stage execution endpoint enforcing HMAC + replay protection."""
    rt = get_studio_runtime()
    raw_body = await request.body()
    rt.distributed.signer.verify_headers("POST", str(request.url.path), raw_body, dict(request.headers))
    payload = json.loads(raw_body.decode("utf-8"))
    req = RemoteStageRequestV1(
        request_id=str(payload.get("request_id") or ""),
        job_id=str(payload.get("job_id") or ""),
        stage_id=str(payload.get("stage_id") or ""),
        stage_type=str(payload.get("stage_type") or ""),
        capability=str(payload.get("capability") or ""),
        model_id=str(payload.get("model_id") or ""),
        input_refs=dict(payload.get("input_refs") or {}),
        parameters=dict(payload.get("parameters") or {}),
        resource_constraints=dict(payload.get("resource_constraints") or {}),
        priority=int(payload.get("priority") or 50),
        idempotency_key=str(payload.get("idempotency_key") or ""),
        protocol_version=str(payload.get("protocol_version") or "1.0.0"),
    )
    return rt.distributed.execute_stage_locally_as_worker(req)
