"""Versioned capability abstraction, execution-backend matrix, and model configuration profiles."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Capability(str, Enum):
    """Canonical abstract audio & speech capabilities independent of specific models."""

    ASR = "asr"
    STREAMING_ASR = "streaming_asr"
    VAD = "vad"
    TTS = "tts"
    VOICE_CLONING = "voice_cloning"
    SPEAKER_EMBEDDING = "speaker_embedding"
    DIARIZATION = "diarization"
    SPEECH_ENHANCEMENT = "speech_enhancement"
    NOISE_SUPPRESSION = "noise_suppression"
    SOURCE_SEPARATION = "source_separation"
    MUSIC_GENERATION = "music_generation"
    SFX_GENERATION = "sfx_generation"
    AUDIO_CLASSIFICATION = "audio_classification"
    TRANSLATION = "translation"
    FORCED_ALIGNMENT = "forced_alignment"
    DUBBING = "dubbing"
    AUDIOBOOK_GENERATION = "audiobook_generation"
    AUDIO_MASTERING = "audio_mastering"


SUPPORTED_CAPABILITIES: tuple[str, ...] = tuple(c.value for c in Capability)


class ExecutionBackend(str, Enum):
    """Supported runtime execution accelerators/providers."""

    CUDA = "cuda"
    CPU = "cpu"
    ONNX_CPU = "onnx_cpu"
    ONNX_CUDA = "onnx_cuda"
    ONNX_DML = "onnx_dml"
    MPS = "mps"
    ROCM = "rocm"


SUPPORTED_BACKENDS: tuple[str, ...] = tuple(b.value for b in ExecutionBackend)


@dataclass(frozen=True)
class ExecutionCombination:
    """Declared (backend, device, precision) compatibility tuple for a model."""

    backend: str
    device: str
    precision: str
    supported: bool = True
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelAdapterContractV1:
    """Versioned contract (`1.0.0`) describing capability, backend matrix, and resource bounds."""

    contract_version: str = "1.0.0"
    model_id: str = ""
    display_name: str = ""
    version: str = "1.0"
    provider: str = ""
    capabilities: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=lambda: ["en"])
    input_formats: list[str] = field(default_factory=lambda: ["wav", "flac", "mp3", "pcm_f32"])
    output_formats: list[str] = field(default_factory=lambda: ["json"])
    supports_streaming: bool = False
    supports_cloning: bool = False
    supports_diarization: bool = False
    max_duration_s: float | None = None
    execution_combinations: list[ExecutionCombination] = field(default_factory=list)
    quantizations: list[str] = field(default_factory=lambda: ["fp16"])
    min_vram_mb: int = 0
    recommended_vram_mb: int = 0
    min_ram_mb: int = 512
    recommended_ram_mb: int = 1024
    min_cpu_cores: int = 2
    disk_mb: int = 256
    dependencies: list[str] = field(default_factory=list)
    install_method: str = "huggingface_or_staged"
    loading_strategy: str = "managed-worker"
    estimated_cold_start_ms: int = 1500
    expected_rtf: float = 0.25
    known_limitations: list[str] = field(default_factory=list)
    license: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["execution_combinations"] = [c.to_dict() for c in self.execution_combinations]
        return d


@dataclass(frozen=True)
class BackendSelection:
    """Result of evaluating supported combinations against host runtime capabilities."""

    selected_backend: str
    selected_device: str
    selected_precision: str
    fallback_used: bool
    reason: str
    rejected: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_capabilities_for_role(
    role: str,
    *,
    supports_streaming: bool = False,
    supports_cloning: bool = False,
    supports_diarization: bool = False,
) -> list[str]:
    r = (role or "").strip().lower()
    caps: list[str] = []
    if r == "asr":
        caps.append(Capability.ASR.value)
        if supports_streaming:
            caps.append(Capability.STREAMING_ASR.value)
        caps.append(Capability.FORCED_ALIGNMENT.value)
    elif r == "tts":
        caps.append(Capability.TTS.value)
        if supports_cloning:
            caps.append(Capability.VOICE_CLONING.value)
    elif r == "vad":
        caps.append(Capability.VAD.value)
    elif r == "enhancement":
        caps.extend([Capability.SPEECH_ENHANCEMENT.value, Capability.NOISE_SUPPRESSION.value])
    elif r == "diarization":
        caps.extend([Capability.DIARIZATION.value, Capability.SPEAKER_EMBEDDING.value])
    elif r == "stems" or r == "source_separation":
        caps.append(Capability.SOURCE_SEPARATION.value)
    elif r == "music":
        caps.append(Capability.MUSIC_GENERATION.value)
    elif r == "sfx":
        caps.append(Capability.SFX_GENERATION.value)
    elif r == "dsp":
        caps.append(Capability.AUDIO_MASTERING.value)
    else:
        caps.append(r or Capability.ASR.value)
    if supports_cloning and Capability.VOICE_CLONING.value not in caps:
        caps.append(Capability.VOICE_CLONING.value)
    if supports_diarization and Capability.DIARIZATION.value not in caps:
        caps.append(Capability.DIARIZATION.value)
    return caps


def default_execution_matrix(backend: str, quantization: str, vram_est_mb: int) -> list[ExecutionCombination]:
    b = (backend or "pytorch").lower()
    q = (quantization or "fp16").lower()
    combos: list[ExecutionCombination] = []
    if "onnx" in b or "sherpa" in b:
        combos.append(ExecutionCombination(ExecutionBackend.ONNX_CPU.value, "cpu", q or "int8"))
        if vram_est_mb > 0:
            combos.append(ExecutionCombination(ExecutionBackend.ONNX_CUDA.value, "cuda", q or "fp16"))
            combos.append(ExecutionCombination(ExecutionBackend.ONNX_DML.value, "dml", q or "fp16"))
    elif "ctranslate2" in b:
        if vram_est_mb > 0:
            combos.append(ExecutionCombination(ExecutionBackend.CUDA.value, "cuda", q or "int8_float16"))
        combos.append(ExecutionCombination(ExecutionBackend.CPU.value, "cpu", "int8"))
    elif "torch-cpu" in b:
        combos.append(ExecutionCombination(ExecutionBackend.CPU.value, "cpu", q or "fp32"))
    else:
        if vram_est_mb > 0:
            combos.append(ExecutionCombination(ExecutionBackend.CUDA.value, "cuda", q or "fp16"))
        combos.append(ExecutionCombination(ExecutionBackend.CPU.value, "cpu", "fp32" if vram_est_mb == 0 else q))
    return combos


def probe_available_runtime_backends() -> dict[str, bool]:
    """Inspect Python runtime libraries & hardware EPs actually available on this host."""
    avail: dict[str, bool] = {
        ExecutionBackend.CPU.value: True,
        ExecutionBackend.ONNX_CPU.value: False,
        ExecutionBackend.CUDA.value: False,
        ExecutionBackend.ONNX_CUDA.value: False,
        ExecutionBackend.ONNX_DML.value: False,
        ExecutionBackend.MPS.value: False,
        ExecutionBackend.ROCM.value: False,
    }
    try:
        import torch

        if torch.cuda.is_available():
            hip_ver = getattr(torch.version, "hip", None)
            if hip_ver:
                avail[ExecutionBackend.ROCM.value] = True
            else:
                avail[ExecutionBackend.CUDA.value] = True
        mps_mod = getattr(torch.backends, "mps", None)
        if mps_mod is not None and mps_mod.is_available():
            avail[ExecutionBackend.MPS.value] = True
    except Exception:
        pass
    try:
        import onnxruntime as ort

        eps = set(ort.get_available_providers())
        if "CPUExecutionProvider" in eps:
            avail[ExecutionBackend.ONNX_CPU.value] = True
        if "CUDAExecutionProvider" in eps:
            avail[ExecutionBackend.ONNX_CUDA.value] = True
        if "DmlExecutionProvider" in eps:
            avail[ExecutionBackend.ONNX_DML.value] = True
    except Exception:
        pass
    return avail


def select_execution_backend(
    combos: list[ExecutionCombination],
    *,
    preferred_backend: str = "",
    preferred_device: str = "auto",
    preferred_precision: str = "",
    available_vram_mb: int = 0,
    min_vram_mb: int = 0,
    runtime_backends: dict[str, bool] | None = None,
) -> BackendSelection:
    """Choose the best valid (backend, device, precision) with explicit fallback reporting."""
    rt = runtime_backends if runtime_backends is not None else probe_available_runtime_backends()
    rejected: list[dict[str, str]] = []
    pref_b = (preferred_backend or "").strip().lower()
    pref_d = (preferred_device or "auto").strip().lower()
    pref_p = (preferred_precision or "").strip().lower()

    eligible: list[ExecutionCombination] = []
    for c in combos:
        if not c.supported:
            rejected.append({"backend": c.backend, "reason": c.notes or "marked unsupported"})
            continue
        if not rt.get(c.backend, False):
            rejected.append({"backend": c.backend, "reason": f"runtime backend '{c.backend}' unavailable on host"})
            continue
        if c.device == "cuda" and min_vram_mb > 0 and available_vram_mb < int(min_vram_mb * 0.85):
            rejected.append(
                {
                    "backend": c.backend,
                    "reason": f"insufficient free VRAM ({available_vram_mb} MB < required ~{min_vram_mb} MB)",
                }
            )
            continue
        eligible.append(c)

    if not eligible:
        return BackendSelection(
            selected_backend="none",
            selected_device="none",
            selected_precision="none",
            fallback_used=False,
            reason="; ".join(f"{r['backend']}: {r['reason']}" for r in rejected) or "no supported execution combinations",
            rejected=rejected,
        )

    def _score(c: ExecutionCombination) -> tuple[int, int, int, int]:
        b_match = 0 if (not pref_b or c.backend == pref_b) else 1
        d_match = 0 if (pref_d in {"", "auto"} or c.device == pref_d) else 1
        p_match = 0 if (not pref_p or c.precision == pref_p) else 1
        accel_rank = {
            ExecutionBackend.CUDA.value: 0,
            ExecutionBackend.ONNX_CUDA.value: 1,
            ExecutionBackend.ROCM.value: 2,
            ExecutionBackend.MPS.value: 3,
            ExecutionBackend.ONNX_DML.value: 4,
            ExecutionBackend.ONNX_CPU.value: 5,
            ExecutionBackend.CPU.value: 6,
        }.get(c.backend, 9)
        return (b_match, d_match, p_match, accel_rank)

    chosen = sorted(eligible, key=_score)[0]
    fallback_used = bool(
        (pref_d not in {"", "auto"} and chosen.device != pref_d)
        or (pref_b and chosen.backend != pref_b)
        or len(rejected) > 0
    )
    reason = f"Selected {chosen.backend} ({chosen.device}, {chosen.precision})"
    if fallback_used and rejected:
        reason += f"; fallback from {rejected[0]['backend']} ({rejected[0]['reason']})"
    return BackendSelection(
        selected_backend=chosen.backend,
        selected_device=chosen.device,
        selected_precision=chosen.precision,
        fallback_used=fallback_used,
        reason=reason,
        rejected=rejected,
    )


CONFIGURATION_PROFILES: dict[str, dict[str, Any]] = {
    "Low Resource": {
        "name": "Low Resource",
        "description": "Minimum RAM/VRAM footprint using CPU/INT8 quantized models.",
        "preferred_device": "cpu",
        "preferred_precision": "int8",
        "max_concurrent_heavy": 1,
        "defaults": {
            Capability.ASR.value: "studio/qwen3-asr-0.6b-int8",
            Capability.TTS.value: "studio/kokoro-int8-en",
            Capability.VAD.value: "studio/silero-vad-v5",
            Capability.SPEECH_ENHANCEMENT.value: "studio/gtcrn-denoise",
            Capability.DIARIZATION.value: "studio/neural-diarizer",
        },
        "fallbacks": {
            Capability.ASR.value: ["studio/faster-whisper-small"],
            Capability.TTS.value: ["studio/indic-tiny-tts-english", "studio/moss-tts-nano-100m"],
        },
    },
    "Balanced": {
        "name": "Balanced",
        "description": "Quality/speed balance tuned for mid-range laptops (6-12 GB VRAM, 16+ GB RAM).",
        "preferred_device": "auto",
        "preferred_precision": "int8_float16",
        "max_concurrent_heavy": 2,
        "defaults": {
            Capability.ASR.value: "studio/qwen3-asr-0.6b-int8",
            Capability.TTS.value: "studio/kokoro-int8-en",
            Capability.VOICE_CLONING.value: "k2-fsa/OmniVoice",
            Capability.VAD.value: "studio/silero-vad-v5",
            Capability.SPEECH_ENHANCEMENT.value: "studio/gtcrn-denoise",
            Capability.DIARIZATION.value: "studio/neural-diarizer",
            Capability.MUSIC_GENERATION.value: "studio/ace-step-1.5-turbo",
        },
        "fallbacks": {
            Capability.ASR.value: ["studio/faster-whisper-small", "studio/faster-whisper-large-v3-turbo"],
            Capability.TTS.value: ["studio/indic-tiny-tts-english", "k2-fsa/OmniVoice"],
        },
    },
    "High Quality": {
        "name": "High Quality",
        "description": "Prioritizes highest accuracy ASR, expressive zero-shot TTS, and neural diarization.",
        "preferred_device": "cuda",
        "preferred_precision": "fp16",
        "max_concurrent_heavy": 2,
        "defaults": {
            Capability.ASR.value: "studio/faster-whisper-large-v3-turbo",
            Capability.TTS.value: "k2-fsa/OmniVoice",
            Capability.VOICE_CLONING.value: "k2-fsa/OmniVoice",
            Capability.VAD.value: "studio/silero-vad-v5",
            Capability.SPEECH_ENHANCEMENT.value: "studio/gtcrn-denoise",
            Capability.DIARIZATION.value: "studio/neural-diarizer",
            Capability.MUSIC_GENERATION.value: "studio/ace-step-1.5-turbo",
        },
        "fallbacks": {
            Capability.ASR.value: ["studio/faster-whisper-small", "studio/qwen3-asr-0.6b-int8"],
            Capability.TTS.value: ["studio/kokoro-int8-en", "studio/indic-tiny-tts-english"],
        },
    },
    "Fastest Response": {
        "name": "Fastest Response",
        "description": "Lowest cold-start & streaming latency for real-time voice conversations.",
        "preferred_device": "auto",
        "preferred_precision": "int8",
        "max_concurrent_heavy": 2,
        "defaults": {
            Capability.ASR.value: "studio/qwen3-asr-0.6b-int8",
            Capability.STREAMING_ASR.value: "studio/qwen3-asr-0.6b-int8",
            Capability.TTS.value: "studio/kokoro-int8-en",
            Capability.VAD.value: "studio/silero-vad-v5",
            Capability.SPEECH_ENHANCEMENT.value: "studio/gtcrn-denoise",
        },
        "fallbacks": {
            Capability.ASR.value: ["studio/faster-whisper-small"],
            Capability.TTS.value: ["studio/indic-tiny-tts-english"],
        },
    },
    "GPU Intensive": {
        "name": "GPU Intensive",
        "description": "Pins CUDA inference across ASR, TTS, Demucs, and ACE-Step 1.5 where VRAM permits.",
        "preferred_device": "cuda",
        "preferred_precision": "fp16",
        "max_concurrent_heavy": 3,
        "defaults": {
            Capability.ASR.value: "studio/faster-whisper-large-v3-turbo",
            Capability.TTS.value: "k2-fsa/OmniVoice",
            Capability.MUSIC_GENERATION.value: "studio/ace-step-1.5-turbo",
        },
        "fallbacks": {
            Capability.ASR.value: ["studio/faster-whisper-small"],
            Capability.TTS.value: ["studio/kokoro-int8-en"],
        },
    },
    "CPU Only": {
        "name": "CPU Only",
        "description": "Zero GPU dependency; portable across CPU workstations and containers.",
        "preferred_device": "cpu",
        "preferred_precision": "int8",
        "max_concurrent_heavy": 1,
        "defaults": {
            Capability.ASR.value: "studio/qwen3-asr-0.6b-int8",
            Capability.TTS.value: "studio/kokoro-int8-en",
            Capability.VAD.value: "studio/silero-vad-v5",
            Capability.SPEECH_ENHANCEMENT.value: "studio/gtcrn-denoise",
            Capability.DIARIZATION.value: "studio/neural-diarizer",
        },
        "fallbacks": {
            Capability.ASR.value: ["studio/faster-whisper-small"],
            Capability.TTS.value: ["studio/indic-tiny-tts-english"],
        },
    },
    "Custom": {
        "name": "Custom",
        "description": "User-overridden capability defaults and execution backends.",
        "preferred_device": "auto",
        "preferred_precision": "",
        "max_concurrent_heavy": 2,
        "defaults": {},
        "fallbacks": {},
    },
}
