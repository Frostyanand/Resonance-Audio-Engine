"""Official MCP SDK tools and resources bridging Audio Studio `/api/v1` into FastMCP."""

from __future__ import annotations

import json
from typing import Any, Callable
from urllib.parse import quote


def register_studio_mcp_tools(
    mcp: Any,
    client_factory: Callable[[float], Any],
    *,
    read_only: Any,
    creates: Any,
    scrub_fn: Callable[[Any], Any],
    raise_for_status_fn: Callable[[Any], None],
) -> None:
    """Register Adaptive Local AI Audio Studio MCP tools & resources on `FastMCP`."""

    async def _get_json(path: str, timeout: float = 15.0) -> dict[str, Any]:
        async with client_factory(timeout) as client:
            resp = await client.get(path)
            raise_for_status_fn(resp)
            return scrub_fn(resp.json())

    async def _post_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 60.0) -> dict[str, Any]:
        async with client_factory(timeout) as client:
            resp = await client.post(path, json=payload or {})
            raise_for_status_fn(resp)
            return scrub_fn(resp.json())

    @mcp.tool(
        name="studio_hardware",
        title="Inspect Audio Studio hardware & policy tier",
        annotations=read_only,
    )
    async def studio_hardware() -> dict[str, Any]:
        """Inspect measured CPU, RAM, VRAM, pagefile, disk, T0-T4 tier, and Jarvis Core status."""
        return await _get_json("/api/v1/hardware")

    @mcp.tool(
        name="studio_models",
        title="List Audio Studio models and lifecycle states",
        annotations=read_only,
    )
    async def studio_models(role: str = "", state: str = "") -> dict[str, Any]:
        """List declarative Audio Studio models with optional role or state filters."""
        qs: list[str] = []
        if role:
            qs.append(f"role={quote(role)}")
        if state:
            qs.append(f"state={quote(state)}")
        suffix = f"?{'&'.join(qs)}" if qs else ""
        return await _get_json(f"/api/v1/models{suffix}")

    @mcp.tool(
        name="studio_models_recommend",
        title="Recommend Audio Studio models for this host",
        annotations=read_only,
    )
    async def studio_models_recommend() -> dict[str, Any]:
        """Return hardware-adaptive model recommendations across ASR, TTS, VAD, enhancement, diarization, and music."""
        return await _get_json("/api/v1/models/recommend")

    @mcp.tool(
        name="studio_model_install",
        title="Install and verify an Audio Studio model",
        annotations=creates,
    )
    async def studio_model_install(model_id: str, source_path: str = "") -> dict[str, Any]:
        """Download or stage an Audio Studio model and verify required files + SHA-256 checksum."""
        body: dict[str, Any] = {}
        if source_path:
            body["source_path"] = source_path
        return await _post_json(f"/api/v1/models/{quote(model_id, safe='')}/install", body, timeout=300.0)

    @mcp.tool(
        name="studio_model_unload",
        title="Unload a warm Audio Studio model worker",
        annotations=creates,
    )
    async def studio_model_unload(model_id: str) -> dict[str, Any]:
        """Unload a warm isolated worker, reclaim GPU VRAM, and release its Core lease."""
        return await _post_json(f"/api/v1/models/{quote(model_id, safe='')}/unload", {}, timeout=30.0)

    @mcp.tool(
        name="studio_job_submit",
        title="Submit an Audio Studio job",
        annotations=creates,
    )
    async def studio_job_submit(
        task_type: str,
        input_data: dict[str, Any] | None = None,
        parameters: dict[str, Any] | None = None,
        resource_profile: str = "auto",
        idempotency_key: str = "",
        resumable: bool = False,
    ) -> dict[str, Any]:
        """Submit a persistent, cancellable asynchronous Audio Studio job."""
        return await _post_json(
            "/api/v1/jobs",
            {
                "task_type": task_type,
                "input": input_data or {},
                "parameters": parameters or {},
                "resource_profile": resource_profile,
                "idempotency_key": idempotency_key,
                "resumable": resumable,
            },
            timeout=30.0,
        )

    @mcp.tool(
        name="studio_job_status",
        title="Get Audio Studio job status and events",
        annotations=read_only,
    )
    async def studio_job_status(job_id: str) -> dict[str, Any]:
        """Inspect status, stage, progress, outputs, and errors for an Audio Studio job."""
        return await _get_json(f"/api/v1/jobs/{quote(job_id, safe='')}")

    @mcp.tool(
        name="studio_job_cancel",
        title="Cancel an Audio Studio job",
        annotations=creates,
    )
    async def studio_job_cancel(job_id: str) -> dict[str, Any]:
        """Cancel a queued or running Audio Studio job immediately."""
        return await _post_json(f"/api/v1/jobs/{quote(job_id, safe='')}/cancel")

    @mcp.tool(
        name="studio_transcribe",
        title="Transcribe audio via Audio Studio ASR",
        annotations=creates,
    )
    async def studio_transcribe(
        artifact_id: str = "",
        audio_path: str = "",
        model_id: str = "auto",
        language: str = "",
        hotwords: str = "",
    ) -> dict[str, Any]:
        """Transcribe an uploaded artifact or audio file using Silero VAD v5 and Audio Studio ASR workers."""
        return await _post_json(
            "/api/v1/transcribe",
            {
                "artifact_id": artifact_id,
                "audio_path": audio_path,
                "model_id": model_id,
                "language": language,
                "hotwords": hotwords,
            },
            timeout=300.0,
        )

    @mcp.tool(
        name="studio_voices",
        title="List Audio Studio voice profiles",
        annotations=read_only,
    )
    async def studio_voices() -> dict[str, Any]:
        """List built-in preset and consented cloned voice profiles."""
        return await _get_json("/api/v1/voices")

    @mcp.tool(
        name="studio_tts_speak",
        title="Synthesize expressive speech via Audio Studio TTS",
        annotations=creates,
    )
    async def studio_tts_speak(
        text: str,
        voice_id: str = "jarvis_warm_en",
        emotion: str = "auto",
        rate: float = 1.0,
    ) -> dict[str, Any]:
        """Synthesize speech using Kokoro / Indic Tiny TTS / OmniVoice with provenance & delivery plan."""
        return await _post_json(
            "/api/v1/tts",
            {
                "text": text,
                "voice_id": voice_id,
                "emotion": emotion,
                "rate": rate,
            },
            timeout=120.0,
        )

    @mcp.tool(
        name="studio_audio_enhance",
        title="Enhance/master audio non-destructively via DSP profiles",
        annotations=creates,
    )
    async def studio_audio_enhance(
        artifact_id: str = "",
        audio_path: str = "",
        profile: str = "narration",
        bypass: bool = False,
    ) -> dict[str, Any]:
        """Run non-destructive float32 DSP mastering (`conversation`, `narration`, `dubbing`, `meeting`, `music`, `raw`)."""
        return await _post_json(
            "/api/v1/enhance",
            {
                "artifact_id": artifact_id,
                "audio_path": audio_path,
                "profile": profile,
                "bypass": bypass,
            },
            timeout=120.0,
        )

    @mcp.tool(
        name="studio_diarize",
        title="Diarize speakers and export meeting transcripts",
        annotations=creates,
    )
    async def studio_diarize(
        artifact_id: str = "",
        audio_path: str = "",
        num_speakers: int | None = None,
        channel_mode: str = "auto",
        speaker_map: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Run multi-speaker diarization with word alignment and JSON/SRT/VTT/Markdown/summary exports."""
        body: dict[str, Any] = {
            "artifact_id": artifact_id,
            "audio_path": audio_path,
            "channel_mode": channel_mode,
            "speaker_map": speaker_map or {},
        }
        if num_speakers is not None:
            body["num_speakers"] = int(num_speakers)
        return await _post_json("/api/v1/diarize", body, timeout=300.0)

    @mcp.tool(
        name="studio_diarize_rename",
        title="Apply human speaker names to a diarization session",
        annotations=creates,
    )
    async def studio_diarize_rename(
        diarization_id: str,
        speaker_map: dict[str, str],
    ) -> dict[str, Any]:
        """Rename detected speaker IDs to human names and regenerate exported transcript files."""
        return await _post_json(
            f"/api/v1/diarize/{quote(diarization_id, safe='')}/speakers",
            {"speaker_map": speaker_map},
            timeout=60.0,
        )

    @mcp.tool(
        name="studio_telephony_draft",
        title="Draft a bounded outbound call contract awaiting user approval",
        annotations=creates,
    )
    async def studio_telephony_draft(
        brief: dict[str, Any],
        provider: str = "loopback_sim",
    ) -> dict[str, Any]:
        """Validate a CallBrief, AI disclosure, DNC check, and preset voice without dialing automatically."""
        return await _post_json(
            "/api/v1/telephony/calls",
            {"brief": brief, "provider": provider, "submit_for_approval": True},
            timeout=30.0,
        )

    @mcp.tool(
        name="studio_telephony_status",
        title="Inspect bounded telephony call status and masked transcript",
        annotations=read_only,
    )
    async def studio_telephony_status(call_id: str) -> dict[str, Any]:
        """Inspect status, consent, outcome, and masked transcript of an outbound call."""
        return await _get_json(f"/api/v1/telephony/calls/{quote(call_id, safe='')}")

    @mcp.tool(
        name="studio_music_generate",
        title="Generate stereo music via Core exclusive mode",
        annotations=creates,
    )
    async def studio_music_generate(
        prompt: str,
        duration_s: float = 6.0,
        bpm: float = 96.0,
        style: str = "ambient",
    ) -> dict[str, Any]:
        """Generate mastered stereo music in Core exclusive mode with automatic snapshot restoration."""
        return await _post_json(
            "/api/v1/music/generate",
            {"prompt": prompt, "duration_s": duration_s, "bpm": bpm, "style": style},
            timeout=180.0,
        )

    @mcp.tool(
        name="studio_sfx_generate",
        title="Generate or retrieve cached SFX audio",
        annotations=creates,
    )
    async def studio_sfx_generate(prompt: str, duration_s: float = 2.0, seed: int = 42) -> dict[str, Any]:
        """Generate mastered stereo SFX/Foley audio with `sfx_library` cache reuse."""
        return await _post_json(
            "/api/v1/sfx/generate",
            {"prompt": prompt, "duration_s": duration_s, "seed": seed},
            timeout=90.0,
        )

    @mcp.tool(
        name="studio_dub_media",
        title="Dub audio or video with speaker casting and timing fit",
        annotations=creates,
    )
    async def studio_dub_media(
        artifact_id: str = "",
        media_path: str = "",
        target_language: str = "en",
        voice_cast: dict[str, str] | None = None,
        glossary: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Run end-to-end audio/video dubbing with speaker casting, timing fit, ducked bed, and muxing."""
        return await _post_json(
            "/api/v1/dub",
            {
                "artifact_id": artifact_id,
                "media_path": media_path,
                "target_language": target_language,
                "voice_cast": voice_cast or {},
                "glossary": glossary or {},
            },
            timeout=300.0,
        )

    @mcp.tool(
        name="studio_longform_render",
        title="Render chapterized longform narration / audiobook",
        annotations=creates,
    )
    async def studio_longform_render(
        script_text: str,
        default_voice: str = "jarvis_warm_en",
        export_m4b: bool = False,
    ) -> dict[str, Any]:
        """Parse chapters (`# Title`) + `[voice:NAME]` switches + pauses into mastered audiobook audio."""
        return await _post_json(
            "/api/v1/longform/render",
            {"script_text": script_text, "default_voice": default_voice, "export_m4b": export_m4b},
            timeout=300.0,
        )

    @mcp.tool(
        name="studio_resources",
        title="Inspect Jarvis Core leases and Audio Studio workers",
        annotations=read_only,
    )
    async def studio_resources() -> dict[str, Any]:
        """Inspect live Jarvis Core GPU/RAM leases, saved snapshots, and isolated warm workers."""
        leases = await _get_json("/api/v1/resources/leases")
        workers = await _get_json("/api/v1/workers")
        cache = await _get_json("/api/v1/cache/stats")
        return scrub_fn({"ok": True, "core": leases, "workers": workers, "cache": cache})

    @mcp.tool(
        name="studio_devices",
        title="List physical Windows microphones, speakers, and loopback devices",
        annotations=read_only,
    )
    async def studio_devices() -> dict[str, Any]:
        """Enumerate host audio input/output devices via Windows PortAudio / WASAPI."""
        return await _get_json("/api/v1/devices")

    @mcp.tool(
        name="studio_mic_test",
        title="Run brief diagnostic physical microphone check",
        annotations=creates,
    )
    async def studio_mic_test(device_index: int | None = None, duration_s: float = 0.8) -> dict[str, Any]:
        """Open Windows microphone briefly, measure signal metrics + VAD, and delete temp audio."""
        return await _post_json("/api/v1/devices/mic-test", {"device_index": device_index, "duration_s": duration_s}, timeout=20.0)

    @mcp.tool(
        name="studio_capabilities",
        title="List Audio Studio capabilities, runtime backends, and active bindings",
        annotations=read_only,
    )
    async def studio_capabilities() -> dict[str, Any]:
        """Inspect abstract capabilities, detected runtime backends (CUDA/CPU/ONNX/DirectML), and active selections."""
        return await _get_json("/api/v1/capabilities")

    @mcp.tool(
        name="studio_capability_swap",
        title="Atomically swap active model for a capability",
        annotations=creates,
    )
    async def studio_capability_swap(
        capability: str,
        model_id: str,
        device: str = "auto",
        test_load: bool = True,
    ) -> dict[str, Any]:
        """Atomically swap active model for a capability (`asr`, `tts`, `vad`, etc.) with rollback on failure."""
        return await _post_json(
            f"/api/v1/capabilities/{quote(capability, safe='')}/swap",
            {"model_id": model_id, "device": device, "test_load": test_load},
            timeout=90.0,
        )

    @mcp.tool(
        name="studio_profile_select",
        title="Switch Audio Studio model configuration profile",
        annotations=creates,
    )
    async def studio_profile_select(profile: str) -> dict[str, Any]:
        """Select a configuration profile (`Low Resource`, `Balanced`, `High Quality`, `Fastest Response`, `CPU Only`)."""
        return await _post_json("/api/v1/profiles/select", {"profile": profile}, timeout=15.0)

    @mcp.tool(
        name="studio_pipelines_list",
        title="List saved Audio Studio DAG pipelines & templates",
        annotations=read_only,
    )
    async def studio_pipelines_list(templates_only: bool = False) -> dict[str, Any]:
        """List saved custom DAG pipelines and built-in workflow templates."""
        suffix = "?templates_only=true" if templates_only else ""
        return await _get_json(f"/api/v1/pipelines{suffix}")

    @mcp.tool(
        name="studio_pipeline_plan",
        title="Generate a resource-aware DAG ExecutionPlan",
        annotations=read_only,
    )
    async def studio_pipeline_plan(
        pipeline_id: str,
        model_overrides: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Preview resource requirements, model substitutions, and parallelism before executing a pipeline."""
        return await _post_json(
            "/api/v1/pipelines/plan",
            {"pipeline_id": pipeline_id, "model_overrides": model_overrides or {}},
            timeout=20.0,
        )

    @mcp.tool(
        name="studio_pipeline_execute",
        title="Execute a DAG pipeline with checkpointing",
        annotations=creates,
    )
    async def studio_pipeline_execute(
        pipeline_id: str,
        inputs: dict[str, Any] | None = None,
        model_overrides: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Execute a DAG pipeline by ID (`tpl_audio_transcription`, `tpl_enhance_transcription`, etc.)."""
        return await _post_json(
            f"/api/v1/pipelines/{quote(pipeline_id, safe='')}/execute",
            {"inputs": inputs or {}, "model_overrides": model_overrides or {}},
            timeout=300.0,
        )

    @mcp.tool(
        name="studio_pipeline_run_status",
        title="Inspect status & checkpoints of a DAG pipeline run",
        annotations=read_only,
    )
    async def studio_pipeline_run_status(run_id: str) -> dict[str, Any]:
        """Inspect stage states, intermediate outputs, and logs for a DAG pipeline run."""
        return await _get_json(f"/api/v1/pipelines/runs/{quote(run_id, safe='')}")

    @mcp.tool(
        name="studio_brain_contract",
        title="Export Master Brain capability integration contract",
        annotations=read_only,
    )
    async def studio_brain_contract() -> dict[str, Any]:
        """Export versioned capability schema & active defaults for external orchestrator/brain integration."""
        return await _get_json("/api/v1/brain/contract")

    @mcp.tool(
        name="studio_brain_invoke",
        title="Invoke an Audio Studio capability via Master Brain contract",
        annotations=creates,
    )
    async def studio_brain_invoke(
        capability: str,
        input_data: dict[str, Any] | None = None,
        parameters: dict[str, Any] | None = None,
        model_id: str = "",
        execution_mode: str = "sync",
    ) -> dict[str, Any]:
        """Execute any Audio Studio capability via decoupled versioned v1.0.0 contract."""
        return await _post_json(
            "/api/v1/brain/invoke",
            {
                "capability": capability,
                "input_data": input_data or {},
                "parameters": parameters or {},
                "model_id": model_id,
                "execution_mode": execution_mode,
            },
            timeout=180.0,
        )

    @mcp.tool(
        name="studio_nodes",
        title="List distributed Audio Studio compute nodes",
        annotations=read_only,
    )
    async def studio_nodes() -> dict[str, Any]:
        """Inspect registered remote compute nodes and local node capability advertisement."""
        return await _get_json("/api/v1/nodes")

    @mcp.tool(
        name="studio_node_register",
        title="Register a remote Audio Studio worker node",
        annotations=creates,
    )
    async def studio_node_register(
        node_id: str,
        endpoint_url: str,
        supported_capabilities: list[str] | None = None,
        gpu_vram_mb: int = 0,
    ) -> dict[str, Any]:
        """Register a distributed worker node endpoint for multi-node DAG stage scheduling."""
        return await _post_json(
            "/api/v1/nodes/register",
            {
                "node_id": node_id,
                "endpoint_url": endpoint_url,
                "supported_capabilities": supported_capabilities or ["asr", "tts", "speech_enhancement"],
                "gpu_vram_mb": gpu_vram_mb,
            },
            timeout=15.0,
        )

    @mcp.resource("studio://hardware", name="studio_hardware_resource", mime_type="application/json")
    async def resource_studio_hardware() -> str:
        data = await _get_json("/api/v1/hardware")
        return json.dumps(data, indent=2)

    @mcp.resource("studio://models", name="studio_models_resource", mime_type="application/json")
    async def resource_studio_models() -> str:
        data = await _get_json("/api/v1/models")
        return json.dumps(data, indent=2)

    @mcp.resource("studio://resources/leases", name="studio_leases_resource", mime_type="application/json")
    async def resource_studio_leases() -> str:
        data = await _get_json("/api/v1/resources/leases")
        return json.dumps(data, indent=2)
