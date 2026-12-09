"""Model manifest catalog, state machine, hardware recommendations, and verified installer."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlparse

import httpx
import yaml

from .adapter_sdk import load_dropin_manifests, validate_custom_manifest_payload
from .artifacts import utc_now_iso
from .capabilities import (
    CONFIGURATION_PROFILES,
    ExecutionCombination,
    ModelAdapterContractV1,
    default_capabilities_for_role,
    default_execution_matrix,
    probe_available_runtime_backends,
    select_execution_backend,
)
from .db import StudioDatabase
from .errors import StudioError
from .hardware import HardwareSnapshot, probe_hardware
from .paths import StudioPaths, resolve_studio_paths

MODEL_STATES: frozenset[str] = frozenset(
    {
        "NOT_INSTALLED",
        "DOWNLOADING",
        "VERIFYING",
        "READY",
        "LOADING",
        "LOADED",
        "BUSY",
        "EVICTING",
        "UNLOADED",
        "FAILED",
        "DISABLED",
    }
)

LEGAL_MODEL_TRANSITIONS: dict[str, frozenset[str]] = {
    "NOT_INSTALLED": frozenset({"DOWNLOADING", "VERIFYING", "READY", "FAILED", "DISABLED"}),
    "DOWNLOADING": frozenset({"VERIFYING", "FAILED", "NOT_INSTALLED"}),
    "VERIFYING": frozenset({"READY", "FAILED", "NOT_INSTALLED"}),
    "READY": frozenset({"LOADING", "DOWNLOADING", "VERIFYING", "NOT_INSTALLED", "FAILED", "DISABLED"}),
    "LOADING": frozenset({"LOADED", "READY", "FAILED", "EVICTING", "UNLOADED"}),
    "LOADED": frozenset({"BUSY", "EVICTING", "UNLOADED", "FAILED"}),
    "BUSY": frozenset({"LOADED", "EVICTING", "UNLOADED", "FAILED"}),
    "EVICTING": frozenset({"UNLOADED", "READY", "FAILED"}),
    "UNLOADED": frozenset({"READY", "LOADING", "NOT_INSTALLED", "FAILED", "DISABLED"}),
    "FAILED": frozenset({"NOT_INSTALLED", "DOWNLOADING", "VERIFYING", "READY", "DISABLED"}),
    "DISABLED": frozenset({"NOT_INSTALLED", "READY", "UNLOADED"}),
}

_TIER_ORDER: dict[str, int] = {"T0": 0, "T1": 1, "T2": 2, "T3": 3, "T4": 4}
_SAFE_DIR_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_model_dirname(model_id: str) -> str:
    return _SAFE_DIR_RE.sub("_", model_id).strip("_.") or "model"


def _atomic_replace_path(src: Path, dst: Path) -> None:
    """Replace `dst` with `src`, retrying briefly if Windows Defender holds a scan lock."""
    last_err: PermissionError | None = None
    for attempt in range(6):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            last_err = exc
            time.sleep(0.15 * (attempt + 1))
    if last_err is not None:
        raise last_err


@dataclass
class ModelManifest:
    """Complete declarative manifest for any Audio Studio model or pipeline bundle."""

    model_id: str
    role: str
    family: str
    variant: str
    repo_or_url: str
    backend: str
    runner_type: str
    format: str
    quantization: str = "fp16"
    languages: list[str] = field(default_factory=lambda: ["en"])
    supports_streaming: bool = False
    supports_cloning: bool = False
    supports_diarization: bool = False
    min_tier: str = "T1"
    vram_est_mb: int = 0
    ram_est_mb: int = 512
    disk_mb: int = 256
    expected_sha256: str = ""
    required_files: list[str] = field(default_factory=list)
    smoke_test_type: str = "load_only"
    license: str = "unknown"
    curated_on: list[str] = field(default_factory=lambda: ["all"])
    label: str = ""
    staged_relpath: str = ""
    adapter_spec: str = ""
    python_executable: str = ""
    contract_version: str = "1.0.0"
    capabilities: list[str] = field(default_factory=list)
    execution_combinations: list[dict[str, Any]] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    known_limitations: list[str] = field(default_factory=list)
    estimated_cold_start_ms: int = 1500

    def __post_init__(self) -> None:
        if not self.capabilities:
            self.capabilities = default_capabilities_for_role(
                self.role,
                supports_streaming=self.supports_streaming,
                supports_cloning=self.supports_cloning,
                supports_diarization=self.supports_diarization,
            )
        if not self.execution_combinations:
            self.execution_combinations = [
                c.to_dict() for c in default_execution_matrix(self.backend, self.quantization, self.vram_est_mb)
            ]

    def to_contract(self) -> ModelAdapterContractV1:
        combos = [
            ExecutionCombination(
                backend=str(c.get("backend") or "cpu"),
                device=str(c.get("device") or "cpu"),
                precision=str(c.get("precision") or "fp32"),
                supported=bool(c.get("supported", True)),
                notes=str(c.get("notes") or ""),
            )
            for c in (self.execution_combinations or [])
            if isinstance(c, dict)
        ]
        return ModelAdapterContractV1(
            contract_version=self.contract_version,
            model_id=self.model_id,
            display_name=self.label or self.model_id,
            version=self.variant,
            provider=self.family,
            capabilities=list(self.capabilities),
            languages=list(self.languages),
            supports_streaming=self.supports_streaming,
            supports_cloning=self.supports_cloning,
            supports_diarization=self.supports_diarization,
            execution_combinations=combos,
            quantizations=[self.quantization],
            min_vram_mb=self.vram_est_mb,
            recommended_vram_mb=int(self.vram_est_mb * 1.25) if self.vram_est_mb else 0,
            min_ram_mb=self.ram_est_mb,
            recommended_ram_mb=int(self.ram_est_mb * 1.25),
            disk_mb=self.disk_mb,
            dependencies=list(self.dependencies),
            loading_strategy=self.runner_type,
            estimated_cold_start_ms=self.estimated_cold_start_ms,
            known_limitations=list(self.known_limitations),
            license=self.license,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ModelManifest:
        return cls(
            model_id=str(raw["model_id"]),
            role=str(raw.get("role") or "asr").lower(),
            family=str(raw.get("family") or raw["model_id"]),
            variant=str(raw.get("variant") or "default"),
            repo_or_url=str(raw.get("repo_or_url") or ""),
            backend=str(raw.get("backend") or "pytorch"),
            runner_type=str(raw.get("runner_type") or "managed-worker"),
            format=str(raw.get("format") or "safetensors"),
            quantization=str(raw.get("quantization") or "fp16"),
            languages=[str(x) for x in (raw.get("languages") or ["en"])],
            supports_streaming=bool(raw.get("supports_streaming", False)),
            supports_cloning=bool(raw.get("supports_cloning", False)),
            supports_diarization=bool(raw.get("supports_diarization", False)),
            min_tier=str(raw.get("min_tier") or "T1").upper(),
            vram_est_mb=int(raw.get("vram_est_mb", 0)),
            ram_est_mb=int(raw.get("ram_est_mb", 512)),
            disk_mb=int(raw.get("disk_mb", 256)),
            expected_sha256=str(raw.get("expected_sha256") or "").lower(),
            required_files=[str(x) for x in (raw.get("required_files") or [])],
            smoke_test_type=str(raw.get("smoke_test_type") or "load_only"),
            license=str(raw.get("license") or "unknown"),
            curated_on=[str(x) for x in (raw.get("curated_on") or ["all"])],
            label=str(raw.get("label") or raw["model_id"]),
            staged_relpath=str(raw.get("staged_relpath") or ""),
            adapter_spec=str(raw.get("adapter_spec") or ""),
            python_executable=str(raw.get("python_executable") or ""),
            contract_version=str(raw.get("contract_version") or "1.0.0"),
            capabilities=[str(x) for x in (raw.get("capabilities") or [])],
            execution_combinations=[dict(x) for x in (raw.get("execution_combinations") or []) if isinstance(x, dict)],
            dependencies=[str(x) for x in (raw.get("dependencies") or [])],
            known_limitations=[str(x) for x in (raw.get("known_limitations") or [])],
            estimated_cold_start_ms=int(raw.get("estimated_cold_start_ms", 1500)),
        )


_CURATED_STUDIO_MANIFESTS: tuple[dict[str, Any], ...] = (
    {
        "model_id": "studio/silero-vad-v5",
        "role": "vad",
        "family": "silero-vad",
        "variant": "v5-onnx",
        "repo_or_url": "https://github.com/snakers4/silero-vad",
        "backend": "onnxruntime",
        "runner_type": "inprocess",
        "format": "onnx",
        "quantization": "fp32",
        "languages": ["multilingual"],
        "supports_streaming": True,
        "min_tier": "T0",
        "vram_est_mb": 0,
        "ram_est_mb": 64,
        "disk_mb": 4,
        "staged_relpath": "vad/silero-vad-v5",
        "required_files": ["silero_vad_v5.onnx"],
        "smoke_test_type": "vad_chunk",
        "license": "MIT",
        "label": "Silero VAD v5 (ONNX streaming voice activity detection)",
    },
    {
        "model_id": "studio/qwen3-asr-0.6b-int8",
        "role": "asr",
        "family": "qwen3-asr",
        "variant": "0.6b-int8",
        "repo_or_url": "Qwen/Qwen3-ASR-0.6B",
        "backend": "sherpa_onnx",
        "runner_type": "managed-worker",
        "format": "onnx",
        "quantization": "int8",
        "languages": ["en", "en-IN", "hi", "multilingual"],
        "supports_streaming": True,
        "min_tier": "T0",
        "vram_est_mb": 0,
        "ram_est_mb": 1400,
        "disk_mb": 840,
        "staged_relpath": "asr/qwen3-asr-0.6b-int8",
        "required_files": ["conv_frontend.onnx", "encoder.int8.onnx", "decoder.int8.onnx", "tokenizer"],
        "adapter_spec": "studio.asr_workers:Qwen3AsrWorkerAdapter",
        "smoke_test_type": "asr_speech",
        "license": "Apache-2.0",
        "label": "Qwen3-ASR 0.6B INT8 (low-latency Indian English & multilingual ASR)",
    },
    {
        "model_id": "studio/faster-whisper-small",
        "role": "asr",
        "family": "faster-whisper",
        "variant": "small",
        "repo_or_url": "Systran/faster-whisper-small",
        "backend": "ctranslate2",
        "runner_type": "managed-worker",
        "format": "ct2",
        "quantization": "int8_float16",
        "languages": ["en", "en-IN", "multilingual"],
        "supports_streaming": False,
        "min_tier": "T0",
        "vram_est_mb": 700,
        "ram_est_mb": 750,
        "disk_mb": 500,
        "staged_relpath": "asr/faster-whisper-small",
        "required_files": ["model.bin", "config.json"],
        "adapter_spec": "studio.asr_workers:FasterWhisperWorkerAdapter",
        "smoke_test_type": "asr_speech",
        "license": "MIT",
        "label": "Faster-Whisper Small (CTranslate2 INT8/FP16)",
    },
    {
        "model_id": "studio/faster-whisper-large-v3-turbo",
        "role": "asr",
        "family": "faster-whisper",
        "variant": "large-v3-turbo",
        "repo_or_url": "deepdml/faster-whisper-large-v3-turbo-ct2",
        "backend": "ctranslate2",
        "runner_type": "managed-worker",
        "format": "ct2",
        "quantization": "int8_float16",
        "languages": ["en", "en-IN", "multilingual"],
        "supports_streaming": False,
        "min_tier": "T1",
        "vram_est_mb": 1800,
        "ram_est_mb": 2200,
        "disk_mb": 1550,
        "required_files": ["model.bin", "config.json", "tokenizer.json"],
        "adapter_spec": "studio.asr_workers:FasterWhisperWorkerAdapter",
        "smoke_test_type": "asr_speech",
        "license": "MIT",
        "label": "Faster-Whisper Large-v3-Turbo (CTranslate2 high-accuracy multilingual)",
    },
    {
        "model_id": "k2-fsa/OmniVoice",
        "role": "tts",
        "family": "omnivoice",
        "variant": "0.6b-zero-shot",
        "repo_or_url": "k2-fsa/OmniVoice",
        "backend": "pytorch",
        "runner_type": "managed-worker",
        "format": "safetensors",
        "quantization": "bf16",
        "languages": ["en", "en-IN", "zh", "multilingual"],
        "supports_streaming": False,
        "supports_cloning": True,
        "min_tier": "T1",
        "vram_est_mb": 2400,
        "ram_est_mb": 1800,
        "disk_mb": 3120,
        "required_files": ["config.json", "model.safetensors", "audio_tokenizer/model.safetensors"],
        "adapter_spec": "studio.tts_workers:OmniVoiceZeroShotWorkerAdapter",
        "smoke_test_type": "tts_short",
        "license": "CC-BY-NC-4.0 (weights) / Apache-2.0 (code) / Llama-3.2 tokenizer",
        "label": "OmniVoice 0.6B Zero-Shot Voice Cloning & Design (k2-fsa)",
    },
    {
        "model_id": "studio/moss-tts-nano-100m",
        "role": "tts",
        "family": "moss-tts-nano",
        "variant": "100m",
        "repo_or_url": "OpenMOSS-Team/MOSS-TTS-Nano-100M",
        "backend": "torch-cpu",
        "runner_type": "managed-worker",
        "format": "pytorch-bin",
        "quantization": "fp32",
        "languages": ["en", "zh", "multilingual"],
        "supports_streaming": False,
        "supports_cloning": True,
        "min_tier": "T0",
        "vram_est_mb": 600,
        "ram_est_mb": 900,
        "disk_mb": 230,
        "required_files": ["config.json", "pytorch_model.bin", "tokenizer.model"],
        "adapter_spec": "studio.tts_workers:MossTtsNanoWorkerAdapter",
        "smoke_test_type": "tts_short",
        "license": "Apache-2.0",
        "label": "MOSS-TTS-Nano 100M (lightweight CPU multilingual TTS)",
    },
    {
        "model_id": "studio/kokoro-int8-en",
        "role": "tts",
        "family": "kokoro",
        "variant": "82m-int8-en",
        "repo_or_url": "hexgrad/Kokoro-82M",
        "backend": "onnxruntime",
        "runner_type": "managed-worker",
        "format": "onnx",
        "quantization": "int8",
        "languages": ["en", "en-IN", "en-US", "en-GB"],
        "supports_streaming": True,
        "supports_cloning": False,
        "min_tier": "T0",
        "vram_est_mb": 0,
        "ram_est_mb": 450,
        "disk_mb": 120,
        "staged_relpath": "tts/kokoro-int8-en",
        "required_files": ["kokoro-v1.0.int8.onnx", "voices-v1.0.bin"],
        "adapter_spec": "studio.tts_workers:KokoroWorkerAdapter",
        "smoke_test_type": "tts_short",
        "license": "Apache-2.0",
        "label": "Kokoro-82M INT8 (ultra-fast conversational English TTS)",
    },
    {
        "model_id": "studio/indic-tiny-tts-english",
        "role": "tts",
        "family": "indic-tiny-tts",
        "variant": "english-onnx",
        "repo_or_url": "ai4bharat/indic-parler-tts",
        "backend": "torch-cpu",
        "runner_type": "managed-worker",
        "format": "safetensors",
        "quantization": "fp32",
        "languages": ["en-IN", "en"],
        "supports_streaming": False,
        "min_tier": "T0",
        "vram_est_mb": 0,
        "ram_est_mb": 350,
        "disk_mb": 110,
        "staged_relpath": "tts/indic-tiny-tts-english",
        "required_files": ["config.json", "model.safetensors", "vocoder.safetensors"],
        "adapter_spec": "studio.tts_workers:IndicTinyTtsWorkerAdapter",
        "smoke_test_type": "tts_short",
        "license": "MIT",
        "label": "Indic Tiny TTS English (lightweight CPU Indian English preset)",
    },
    {
        "model_id": "studio/gtcrn-denoise",
        "role": "enhancement",
        "family": "gtcrn",
        "variant": "simple-onnx",
        "repo_or_url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx",
        "backend": "sherpa_onnx",
        "runner_type": "inprocess",
        "format": "onnx",
        "quantization": "fp32",
        "languages": ["speech"],
        "supports_streaming": False,
        "min_tier": "T0",
        "vram_est_mb": 0,
        "ram_est_mb": 150,
        "disk_mb": 1,
        "required_files": ["gtcrn_simple.onnx"],
        "smoke_test_type": "dsp_denoise",
        "license": "MIT",
        "label": "GTCRN Simple Neural Speech Denoiser (ONNX real-time 16 kHz)",
    },
    {
        "model_id": "studio/deepfilternet3",
        "role": "enhancement",
        "family": "deepfilternet",
        "variant": "v3",
        "repo_or_url": "Rikorose/DeepFilterNet",
        "backend": "torch",
        "runner_type": "managed-worker",
        "format": "tar.gz",
        "quantization": "fp32",
        "languages": ["speech"],
        "supports_streaming": True,
        "min_tier": "T0",
        "vram_est_mb": 250,
        "ram_est_mb": 400,
        "disk_mb": 40,
        "smoke_test_type": "dsp_denoise",
        "license": "MIT/Apache-2.0",
        "label": "DeepFilterNet 3 (real-time speech denoiser / dereverber)",
    },
    {
        "model_id": "studio/neural-diarizer",
        "role": "diarization",
        "family": "sherpa-pyannote-wespeaker",
        "variant": "pyannote-3.0-int8-wespeaker",
        "repo_or_url": "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0",
        "backend": "sherpa_onnx",
        "runner_type": "inprocess",
        "format": "onnx",
        "quantization": "int8",
        "languages": ["multilingual"],
        "supports_diarization": True,
        "min_tier": "T0",
        "vram_est_mb": 0,
        "ram_est_mb": 450,
        "disk_mb": 35,
        "required_files": ["model.int8.onnx", "wespeaker_en_voxceleb_resnet34_LM.onnx"],
        "smoke_test_type": "diarize_short",
        "license": "MIT / Apache-2.0",
        "label": "Neural Speaker Diarizer (pyannote-segmentation-3.0 + WeSpeaker ResNet34 LM)",
    },
    {
        "model_id": "studio/pyannote-diarization-3.1",
        "role": "diarization",
        "family": "pyannote",
        "variant": "3.1",
        "repo_or_url": "pyannote/speaker-diarization-3.1",
        "backend": "torch",
        "runner_type": "managed-worker",
        "format": "safetensors",
        "quantization": "fp16",
        "languages": ["multilingual"],
        "supports_diarization": True,
        "min_tier": "T1",
        "vram_est_mb": 1200,
        "ram_est_mb": 1400,
        "disk_mb": 450,
        "smoke_test_type": "diarize_short",
        "license": "MIT (HF gated)",
        "label": "pyannote.audio 3.1 (speaker diarization + overlap)",
    },
    {
        "model_id": "studio/ace-step-1.5-turbo",
        "role": "music",
        "family": "ace-step",
        "variant": "1.5-2b-turbo",
        "repo_or_url": "ACE-Step/Ace-Step1.5",
        "backend": "torch",
        "runner_type": "managed-worker",
        "format": "safetensors",
        "quantization": "int8",
        "languages": ["en", "multilingual", "instrumental"],
        "min_tier": "T1",
        "vram_est_mb": 4700,
        "ram_est_mb": 2400,
        "disk_mb": 6100,
        "required_files": [
            "acestep-v15-turbo/model.safetensors",
            "vae/diffusion_pytorch_model.safetensors",
            "Qwen3-Embedding-0.6B/model.safetensors",
        ],
        "adapter_spec": "studio.music_workers:AceStepTurboWorkerAdapter",
        "python_executable": ".venv-acestep/Scripts/python.exe",
        "smoke_test_type": "music_short",
        "license": "MIT (ACE-Step 1.5)",
        "label": "ACE-Step 1.5 2B Turbo (INT8 / CPU+DiT offloaded neural music generation)",
    },
)


def _infer_yaml_tier_and_resources(entry: dict[str, Any]) -> tuple[str, int, int]:
    size_gb = float(entry.get("size_gb") or 1.0)
    if size_gb >= 16.0:
        return "T3", int(size_gb * 950), int(size_gb * 1100)
    if size_gb >= 6.0:
        return "T2", int(size_gb * 950), int(size_gb * 1100)
    if size_gb >= 1.5:
        return "T1", int(size_gb * 900), int(size_gb * 1000)
    return "T0", int(max(128, size_gb * 700)), int(max(256, size_gb * 900))


class ModelRegistry:
    """Unified declarative model catalog and persistent lifecycle state store."""

    def __init__(self, db: StudioDatabase, paths: StudioPaths | None = None) -> None:
        self.db = db
        self.paths = paths or resolve_studio_paths()
        self._lock = threading.RLock()
        self._manifests: dict[str, ModelManifest] = {}
        self._load_builtin_manifests()
        self._sync_custom_and_existing_state()

    def _load_builtin_manifests(self) -> None:
        for raw in _CURATED_STUDIO_MANIFESTS:
            m = ModelManifest.from_dict(raw)
            self._manifests[m.model_id] = m

        models_yaml = self.paths.module_root / "backend" / "config" / "models.yaml"
        if models_yaml.is_file():
            raw_cfg = yaml.safe_load(models_yaml.read_text(encoding="utf-8")) or {}
            for entry in raw_cfg.get("models") or []:
                if not isinstance(entry, dict):
                    continue
                mid = str(entry.get("id") or entry.get("repo_id") or "").strip()
                if not mid or mid in self._manifests:
                    continue
                role_raw = str(entry.get("role") or "tts").strip().lower()
                role = "diarization" if "diari" in role_raw else role_raw
                engines = [str(e) for e in (entry.get("engines") or [])]
                min_tier, vram_est, ram_est = _infer_yaml_tier_and_resources(entry)
                size_mb = int(float(entry.get("size_gb") or 1.0) * 1024)
                m = ModelManifest(
                    model_id=mid,
                    role=role,
                    family=mid.split("/")[-1].split(":")[0],
                    variant=mid.split(":")[-1] if ":" in mid else "default",
                    repo_or_url=str(entry.get("repo_id") or mid),
                    backend=engines[0] if engines else "pytorch",
                    runner_type="managed-worker",
                    format="gguf" if "gguf" in mid.lower() else "safetensors",
                    min_tier=min_tier,
                    vram_est_mb=vram_est,
                    ram_est_mb=ram_est,
                    disk_mb=size_mb,
                    required_files=[str(x) for x in (entry.get("required_files") or entry.get("known_files") or [])],
                    curated_on=[str(x) for x in (entry.get("curated_on") or ["all"])],
                    label=str(entry.get("label") or mid),
                    supports_cloning=(role == "tts"),
                    supports_diarization=(role == "diarization" or "diarisation" in (entry.get("families") or [])),
                )
                self._manifests[m.model_id] = m

        for custom_dir in (
            self.paths.models_dir / "_custom_manifests",
            self.paths.data_dir / "models" / "_custom_manifests",
        ):
            for entry in load_dropin_manifests(custom_dir):
                m = ModelManifest.from_dict(entry)
                self._manifests[m.model_id] = m

    def _sync_custom_and_existing_state(self) -> None:
        now = utc_now_iso()
        with self._lock:
            with self.db.transaction() as conn:
                rows = conn.execute("SELECT model_id, state, local_path, manifest_json FROM studio_models_state").fetchall()
                existing = {str(r["model_id"]): dict(r) for r in rows}

                # Load custom registered manifests stored in DB (e.g. from dynamic registration or tests)
                for mid, row in existing.items():
                    if mid not in self._manifests:
                        try:
                            mjson = json.loads(str(row["manifest_json"] or "{}"))
                            if mjson.get("model_id"):
                                self._manifests[mid] = ModelManifest.from_dict(mjson)
                        except Exception:
                            pass

                # Ensure every catalog manifest has a row; reconcile crashed LOADING/DOWNLOADING/BUSY states cleanly
                for mid, m in self._manifests.items():
                    row = existing.get(mid)
                    if row is None:
                        conn.execute(
                            """
                            INSERT INTO studio_models_state (
                                model_id, role, family, variant, state, manifest_json, updated_utc
                            ) VALUES (?, ?, ?, ?, 'NOT_INSTALLED', ?, ?)
                            """,
                            (mid, m.role, m.family, m.variant, json.dumps(m.to_dict()), now),
                        )
                    else:
                        st = str(row["state"])
                        lp = str(row["local_path"] or "")
                        # Sync declarative catalog manifest fields without wiping install state
                        conn.execute(
                            "UPDATE studio_models_state SET manifest_json = ?, role = ?, family = ?, variant = ? WHERE model_id = ?",
                            (json.dumps(m.to_dict()), m.role, m.family, m.variant, mid),
                        )
                        # Recover transient runtime states on process restart and demote missing disk paths
                        if st in {"LOADING", "LOADED", "BUSY", "EVICTING"}:
                            new_st = "READY" if lp and Path(lp).exists() else "NOT_INSTALLED"
                            conn.execute(
                                "UPDATE studio_models_state SET state = ?, updated_utc = ? WHERE model_id = ?",
                                (new_st, now, mid),
                            )
                        elif st == "DOWNLOADING":
                            conn.execute(
                                "UPDATE studio_models_state SET state = 'NOT_INSTALLED', updated_utc = ? WHERE model_id = ?",
                                (now, mid),
                            )
                        elif st == "READY" and (not lp or not Path(lp).exists()):
                            conn.execute(
                                "UPDATE studio_models_state SET state = 'NOT_INSTALLED', updated_utc = ? WHERE model_id = ?",
                                (now, mid),
                            )

    def register_manifest(self, manifest: ModelManifest) -> dict[str, Any]:
        """Register or update a declarative model manifest in registry + SQLite."""
        now = utc_now_iso()
        with self._lock:
            self._manifests[manifest.model_id] = manifest
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO studio_models_state (
                        model_id, role, family, variant, state, manifest_json, updated_utc
                    ) VALUES (?, ?, ?, ?, 'NOT_INSTALLED', ?, ?)
                    ON CONFLICT(model_id) DO UPDATE SET
                        role = excluded.role,
                        family = excluded.family,
                        variant = excluded.variant,
                        manifest_json = excluded.manifest_json,
                        updated_utc = excluded.updated_utc
                    """,
                    (
                        manifest.model_id,
                        manifest.role,
                        manifest.family,
                        manifest.variant,
                        json.dumps(manifest.to_dict()),
                        now,
                    ),
                )
        return self.get_model(manifest.model_id) or manifest.to_dict()

    def get_manifest(self, model_id: str) -> ModelManifest | None:
        with self._lock:
            return self._manifests.get(model_id)

    def _staged_path_for(self, m: ModelManifest) -> Path | None:
        if not m.staged_relpath:
            return None
        p = self.paths.jarvis_root / "_staged_audio_models" / m.staged_relpath
        return p if p.exists() else None

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        with self._lock:
            m = self._manifests.get(model_id)
            with self.db.transaction() as conn:
                row = conn.execute("SELECT * FROM studio_models_state WHERE model_id = ?", (model_id,)).fetchone()
            if m is None and row is None:
                return None
            manifest_dict = m.to_dict() if m else json.loads(str(row["manifest_json"]))  # type: ignore[index]
            state = str(row["state"]) if row else "NOT_INSTALLED"
            local_path = str(row["local_path"]) if row else ""
            staged = self._staged_path_for(m) if m else None
            return {
                **manifest_dict,
                "state": state,
                "registry_state": state,
                "local_path": local_path,
                "staged_available": staged is not None,
                "staged_path": str(staged) if staged else "",
                "sha256_actual": str(row["sha256_actual"]) if row else "",
                "disk_bytes": int(row["disk_bytes"]) if row else 0,
                "error_code": str(row["error_code"]) if row else "",
                "error_message": str(row["error_message"]) if row else "",
                "installed_utc": str(row["installed_utc"]) if row else "",
                "updated_utc": str(row["updated_utc"]) if row else "",
            }

    def list_models(self, *, role: str | None = None, state: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            ids = sorted(self._manifests.keys())
        out: list[dict[str, Any]] = []
        for mid in ids:
            item = self.get_model(mid)
            if not item:
                continue
            if role and item["role"].lower() != role.lower():
                continue
            if state and item["state"].upper() != state.upper():
                continue
            out.append(item)
        return out

    def register_custom_manifest_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate a custom ModelAdapterContractV1 manifest and persist it safely."""
        normalized, warnings = validate_custom_manifest_payload(payload)
        m = ModelManifest.from_dict(normalized)
        res = self.register_manifest(m)
        return {"ok": True, "model": res, "warnings": warnings, "contract": m.to_contract().to_dict()}

    def _get_pref(self, key: str, default: Any) -> Any:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT pref_value_json FROM studio_preferences WHERE pref_key = ?",
                (key,),
            ).fetchone()
        if not row:
            return default
        try:
            return json.loads(str(row["pref_value_json"]))
        except Exception:
            return default

    def _set_pref(self, key: str, val: Any) -> None:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO studio_preferences (pref_key, pref_value_json, updated_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(pref_key) DO UPDATE SET
                    pref_value_json = excluded.pref_value_json,
                    updated_utc = excluded.updated_utc
                """,
                (key, json.dumps(val), now),
            )

    def get_configuration_profile(self) -> dict[str, Any]:
        """Return active configuration profile (`Balanced`, `Low Resource`, etc.) and capability overrides."""
        saved = self._get_pref("active_profile", {"name": "Balanced", "overrides": {}})
        name = str(saved.get("name") or "Balanced")
        if name not in CONFIGURATION_PROFILES:
            name = "Balanced"
        base = dict(CONFIGURATION_PROFILES[name])
        selections = dict(self._get_pref("capability_selections", {}))
        return {
            "ok": True,
            "profile": name,
            "profile_spec": base,
            "available_profiles": list(CONFIGURATION_PROFILES.keys()),
            "capability_selections": selections,
            "overrides": dict(saved.get("overrides") or {}),
        }

    def set_configuration_profile(
        self,
        profile_name: str,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Switch active configuration profile (`Low Resource`, `Balanced`, `High Quality`, etc.)."""
        if profile_name not in CONFIGURATION_PROFILES:
            raise StudioError(
                f"Unknown configuration profile '{profile_name}'",
                error_code="invalid_profile",
                stage="model_registry",
                retryable=False,
                status_code=400,
            )
        self._set_pref("active_profile", {"name": profile_name, "overrides": dict(overrides or {})})
        return self.get_configuration_profile()

    def get_active_selections(self) -> dict[str, dict[str, Any]]:
        """Return merged effective per-capability model/backend selections."""
        prof_info = self.get_configuration_profile()
        spec = prof_info["profile_spec"]
        merged: dict[str, dict[str, Any]] = {}
        for cap, mid in (spec.get("defaults") or {}).items():
            merged[cap] = {
                "model_id": mid,
                "device": spec.get("preferred_device", "auto"),
                "precision": spec.get("preferred_precision", ""),
                "source": f"profile:{prof_info['profile']}",
            }
        for cap, sel in (prof_info.get("capability_selections") or {}).items():
            if isinstance(sel, dict) and sel.get("model_id"):
                merged[cap] = {**sel, "source": "user_selection"}
        return merged

    def resolve_capability(
        self,
        capability: str,
        *,
        preferred_model_id: str = "",
        preferred_device: str = "auto",
        preferred_backend: str = "",
        preferred_precision: str = "",
        hw: HardwareSnapshot | None = None,
    ) -> dict[str, Any]:
        """Resolve best installed/eligible model + valid execution backend for an abstract capability."""
        cap = (capability or "asr").strip().lower()
        snap = hw or probe_hardware(self.paths)
        runtime_backends = probe_available_runtime_backends()
        active_map = self.get_active_selections()
        active_entry = active_map.get(cap) or {}

        requested_id = (preferred_model_id or "").strip()
        if requested_id and requested_id != "auto":
            candidate_ids = [requested_id]
        else:
            candidate_ids = []
            if active_entry.get("model_id"):
                candidate_ids.append(str(active_entry["model_id"]))
            # Add installed models advertising this capability, then staged/registered ones
            for m_info in sorted(
                self.list_models(),
                key=lambda x: (
                    0 if x["state"] in {"LOADED", "READY", "UNLOADED"} else (1 if x.get("staged_available") else 2),
                    x.get("vram_est_mb", 0),
                ),
            ):
                caps = m_info.get("capabilities") or []
                if cap in caps or m_info.get("role") == cap:
                    if m_info["model_id"] not in candidate_ids:
                        candidate_ids.append(m_info["model_id"])

        free_ram = int(snap.free_ram_mb or 0)
        fallback_match: dict[str, Any] | None = None
        for cid in candidate_ids:
            m = self.get_manifest(cid)
            info = self.get_model(cid)
            if m is None or info is None:
                continue
            if (requested_id in {"", "auto"}) and info["state"] not in {"READY", "LOADED", "UNLOADED"} and not info.get("staged_available"):
                continue
            contract = m.to_contract()
            bsel = select_execution_backend(
                contract.execution_combinations,
                preferred_backend=preferred_backend or str(active_entry.get("backend") or ""),
                preferred_device=(preferred_device if preferred_device != "auto" else str(active_entry.get("device") or "auto")),
                preferred_precision=preferred_precision or str(active_entry.get("precision") or ""),
                available_vram_mb=snap.free_vram_mb if snap.nvidia_gpu_found else 0,
                min_vram_mb=contract.min_vram_mb,
                runtime_backends=runtime_backends,
            )
            if bsel.selected_backend == "none":
                continue
            match_payload = {
                "ok": True,
                "capability": cap,
                "model_id": cid,
                "state": info["state"],
                "backend_selection": bsel.to_dict(),
                "contract": contract.to_dict(),
                "fallback_from": requested_id if requested_id and requested_id != cid else "",
            }
            if (requested_id in {"", "auto"}) and free_ram > 0 and contract.min_ram_mb > max(256, free_ram - 150):
                if fallback_match is None:
                    fallback_match = match_payload
                continue
            return match_payload

        if fallback_match is not None:
            return fallback_match

        raise StudioError(
            f"No compatible model found for capability '{cap}' on current hardware/runtime",
            error_code="capability_unavailable",
            stage="capability_resolve",
            retryable=False,
            status_code=404,
            details={"capability": cap, "requested_model": preferred_model_id},
        )

    def swap_capability_model(
        self,
        capability: str,
        new_model_id: str,
        *,
        worker_supervisor: Any | None = None,
        device: str = "auto",
        backend: str = "",
        precision: str = "",
        test_load: bool = True,
    ) -> dict[str, Any]:
        """Atomically swap the active model for `capability`, rolling back safely if loading fails."""
        cap = (capability or "").strip().lower()
        target_info = self.get_model(new_model_id)
        target_manifest = self.get_manifest(new_model_id)
        if target_info is None or target_manifest is None:
            raise StudioError(
                f"Unknown model_id '{new_model_id}'",
                error_code="model_not_found",
                stage="model_swap",
                retryable=False,
                status_code=404,
            )
        if target_info["state"] not in {"READY", "LOADED", "UNLOADED"}:
            raise StudioError(
                f"Cannot activate '{new_model_id}' while in state {target_info['state']}; install first",
                error_code="model_not_ready",
                stage="model_swap",
                retryable=False,
                status_code=409,
            )

        with self._lock:
            selections = dict(self._get_pref("capability_selections", {}))
            previous = dict(selections.get(cap) or {})
            prev_model_id = str(previous.get("model_id") or "")

            bsel = select_execution_backend(
                target_manifest.to_contract().execution_combinations,
                preferred_backend=backend,
                preferred_device=device,
                preferred_precision=precision,
                available_vram_mb=999999,  # checked dynamically if worker loads
                min_vram_mb=target_manifest.vram_est_mb,
            )
            if bsel.selected_backend == "none":
                raise StudioError(
                    f"Model '{new_model_id}' is incompatible with host runtime backends: {bsel.reason}",
                    error_code="backend_incompatible",
                    stage="model_swap",
                    retryable=False,
                    status_code=409,
                )

            # Check whether previous worker is busy before attempting unload
            if worker_supervisor is not None and prev_model_id and prev_model_id != new_model_id:
                prev_info = self.get_model(prev_model_id)
                if prev_info and prev_info["state"] == "BUSY":
                    raise StudioError(
                        f"Active model '{prev_model_id}' is currently BUSY; swap aborted safely",
                        error_code="model_in_use",
                        stage="model_swap",
                        retryable=True,
                        status_code=409,
                    )

            unloaded_prev = False
            if worker_supervisor is not None:
                if prev_model_id and prev_model_id != new_model_id:
                    unloaded_prev = bool(worker_supervisor.unload_model(prev_model_id).get("unloaded"))
                if test_load:
                    try:
                        worker_supervisor.load_model(new_model_id, device=bsel.selected_device, task_type=cap)
                    except Exception as exc:
                        # Rollback cleanly: restore previous selection and attempt reload if previously loaded
                        if unloaded_prev and prev_model_id:
                            try:
                                worker_supervisor.load_model(
                                    prev_model_id,
                                    device=str(previous.get("device") or "auto"),
                                    task_type=cap,
                                )
                            except Exception:
                                pass
                        raise StudioError(
                            f"Atomic model swap to '{new_model_id}' failed; rolled back cleanly: {exc}",
                            error_code="model_swap_failed",
                            stage="model_swap",
                            retryable=True,
                            status_code=500,
                        ) from exc

            new_entry = {
                "model_id": new_model_id,
                "backend": bsel.selected_backend,
                "device": bsel.selected_device,
                "precision": bsel.selected_precision,
                "swapped_utc": utc_now_iso(),
            }
            selections[cap] = new_entry
            self._set_pref("capability_selections", selections)
            return {
                "ok": True,
                "capability": cap,
                "previous_selection": previous,
                "active_selection": new_entry,
                "backend_selection": bsel.to_dict(),
            }

    def transition_state(
        self,
        model_id: str,
        new_state: str,
        *,
        local_path: str | None = None,
        sha256_actual: str | None = None,
        disk_bytes: int | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        installed_utc: str | None = None,
    ) -> dict[str, Any]:
        target = new_state.upper()
        if target not in MODEL_STATES:
            raise StudioError(
                f"Invalid model state '{new_state}'",
                error_code="invalid_model_state",
                stage="model_registry",
                retryable=False,
                status_code=400,
            )
        now = utc_now_iso()
        with self._lock:
            with self.db.transaction() as conn:
                row = conn.execute("SELECT * FROM studio_models_state WHERE model_id = ?", (model_id,)).fetchone()
                if not row:
                    raise StudioError(
                        f"Unknown model_id '{model_id}'",
                        error_code="model_not_found",
                        stage="model_registry",
                        retryable=False,
                        status_code=404,
                    )
                cur = str(row["state"])
                allowed = LEGAL_MODEL_TRANSITIONS.get(cur, frozenset())
                if target != cur and target not in allowed:
                    raise StudioError(
                        f"Illegal model state transition {cur} -> {target} for '{model_id}'",
                        error_code="illegal_model_transition",
                        stage="model_registry",
                        retryable=False,
                        status_code=409,
                        details={"current_state": cur, "target_state": target},
                    )
                conn.execute(
                    """
                    UPDATE studio_models_state
                    SET state = ?,
                        local_path = COALESCE(?, local_path),
                        sha256_actual = COALESCE(?, sha256_actual),
                        disk_bytes = COALESCE(?, disk_bytes),
                        error_code = COALESCE(?, error_code),
                        error_message = COALESCE(?, error_message),
                        installed_utc = COALESCE(?, installed_utc),
                        updated_utc = ?
                    WHERE model_id = ?
                    """,
                    (
                        target,
                        local_path,
                        sha256_actual,
                        disk_bytes,
                        error_code,
                        error_message,
                        installed_utc,
                        now,
                        model_id,
                    ),
                )
        return self.get_model(model_id) or {}

    def _compute_dir_or_file_digest(self, path: Path) -> tuple[str, int]:
        if path.is_file():
            h = hashlib.sha256()
            with path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(chunk)
            return h.hexdigest(), path.stat().st_size
        total = 0
        h = hashlib.sha256()
        for child in sorted(p for p in path.rglob("*") if p.is_file()):
            rel = child.relative_to(path).as_posix().encode("utf-8")
            h.update(rel)
            h.update(b"\x00")
            with child.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(chunk)
            total += child.stat().st_size
        return h.hexdigest(), total

    def _download_http_resumable(self, url: str, part_path: Path, expected_bytes: int | None = None) -> None:
        headers: dict[str, str] = {}
        existing_size = part_path.stat().st_size if part_path.is_file() else 0
        if existing_size > 0:
            headers["Range"] = f"bytes={existing_size}-"

        with httpx.Client(trust_env=False, timeout=60.0, follow_redirects=True) as client:
            with client.stream("GET", url, headers=headers) as resp:
                if resp.status_code == 416 and existing_size > 0:
                    return
                if resp.status_code not in {200, 206}:
                    raise StudioError(
                        f"Model download failed with HTTP {resp.status_code} for {url}",
                        error_code="model_download_failed",
                        stage="model_install",
                        retryable=True,
                        status_code=502,
                        details={"url": url, "http_status": resp.status_code},
                    )
                mode = "ab" if resp.status_code == 206 and existing_size > 0 else "wb"
                with part_path.open(mode) as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)
        _ = expected_bytes

    def install_model(
        self,
        model_id: str,
        *,
        source_path: Path | None = None,
        smoke_fn: Callable[[ModelManifest, Path], bool] | None = None,
    ) -> dict[str, Any]:
        """Install/stage/download and cryptographically verify a model cleanly."""
        m = self.get_manifest(model_id)
        if m is None:
            raise StudioError(
                f"Unknown model_id '{model_id}'",
                error_code="model_not_found",
                stage="model_install",
                retryable=False,
                status_code=404,
            )

        self.paths.models_dir.mkdir(parents=True, exist_ok=True)
        dest_dir = self.paths.models_dir / _safe_model_dirname(model_id)
        stage_tmp = self.paths.models_dir / f".staging_{_safe_model_dirname(model_id)}_{uuid.uuid4().hex[:8]}"

        self.transition_state(
            model_id,
            "DOWNLOADING",
            error_code="",
            error_message="",
        )
        try:
            src: Path | None = source_path
            if src is None and m.repo_or_url.startswith("file://"):
                parsed = urlparse(m.repo_or_url)
                file_str = unquote(parsed.path)
                if len(file_str) >= 3 and file_str[0] == "/" and file_str[2] == ":":
                    file_str = file_str[1:]
                src = Path(file_str)
            elif src is None:
                local_candidate = Path(m.repo_or_url)
                if m.repo_or_url and (local_candidate.is_absolute() or m.repo_or_url.startswith(".")) and local_candidate.exists():
                    src = local_candidate
            if src is None:
                src = self._staged_path_for(m)

            if src is not None:
                if not src.exists():
                    raise StudioError(
                        f"Local model source not found: {src}",
                        error_code="model_source_missing",
                        stage="model_install",
                        retryable=False,
                        status_code=404,
                    )
                if src.is_file():
                    stage_tmp.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, stage_tmp / src.name)
                else:
                    shutil.copytree(src, stage_tmp, dirs_exist_ok=True)
            elif m.repo_or_url.startswith(("http://", "https://")):
                stage_tmp.mkdir(parents=True, exist_ok=True)
                filename = Path(urlparse(m.repo_or_url).path).name or "weights.bin"
                part_file = self.paths.models_dir / f".{_safe_model_dirname(model_id)}.part"
                self._download_http_resumable(m.repo_or_url, part_file)
                os.replace(part_file, stage_tmp / filename)
            else:
                # HuggingFace Hub snapshot download fallback
                try:
                    for proxy_var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy", "HF_HUB_OFFLINE"):
                        os.environ.pop(proxy_var, None)
                    os.environ["HF_HUB_DISABLE_XET"] = "1"
                    import huggingface_hub  # type: ignore[import-untyped]
                    from huggingface_hub import snapshot_download  # type: ignore[import-untyped]

                    huggingface_hub.set_client_factory(
                        lambda: httpx.Client(trust_env=False, follow_redirects=True, timeout=180.0)
                    )
                except ImportError as exc:
                    raise StudioError(
                        "huggingface_hub is not available for hub download",
                        error_code="missing_dependency",
                        stage="model_install",
                        retryable=False,
                        status_code=500,
                    ) from exc
                stage_tmp.mkdir(parents=True, exist_ok=True)
                snapshot_download(repo_id=m.repo_or_url, local_dir=str(stage_tmp))
                shutil.rmtree(stage_tmp / ".cache", ignore_errors=True)

            self.transition_state(model_id, "VERIFYING")

            # Verify required files when listed
            for rel in m.required_files:
                if not (stage_tmp / rel).exists():
                    raise StudioError(
                        f"Required model file missing after download: {rel}",
                        error_code="incomplete_model",
                        stage="model_verify",
                        retryable=True,
                        status_code=422,
                        details={"missing_file": rel},
                    )

            # Verify cryptographic SHA-256 digest before atomic promote
            files = sorted(p for p in stage_tmp.rglob("*") if p.is_file())
            if len(files) == 1:
                actual_sha, total_bytes = self._compute_dir_or_file_digest(files[0])
            else:
                actual_sha, total_bytes = self._compute_dir_or_file_digest(stage_tmp)

            if m.expected_sha256 and actual_sha.lower() != m.expected_sha256.lower():
                raise StudioError(
                    f"SHA-256 checksum mismatch for '{model_id}': expected {m.expected_sha256}, got {actual_sha}",
                    error_code="checksum_mismatch",
                    stage="model_verify",
                    retryable=True,
                    status_code=422,
                    details={"expected_sha256": m.expected_sha256, "actual_sha256": actual_sha},
                )

            if smoke_fn is not None and not smoke_fn(m, stage_tmp):
                raise StudioError(
                    f"Post-install smoke acceptance test failed for '{model_id}'",
                    error_code="smoke_test_failed",
                    stage="model_verify",
                    retryable=True,
                    status_code=422,
                )

            # Atomic replace into destination directory
            if dest_dir.exists():
                backup_dir = self.paths.models_dir / f".backup_{_safe_model_dirname(model_id)}_{uuid.uuid4().hex[:6]}"
                _atomic_replace_path(dest_dir, backup_dir)
                try:
                    _atomic_replace_path(stage_tmp, dest_dir)
                finally:
                    shutil.rmtree(backup_dir, ignore_errors=True)
            else:
                _atomic_replace_path(stage_tmp, dest_dir)

            return self.transition_state(
                model_id,
                "READY",
                local_path=str(dest_dir),
                sha256_actual=actual_sha,
                disk_bytes=total_bytes,
                installed_utc=utc_now_iso(),
                error_code="",
                error_message="",
            )
        except StudioError as exc:
            shutil.rmtree(stage_tmp, ignore_errors=True)
            self.transition_state(
                model_id,
                "FAILED",
                error_code=exc.error_code,
                error_message=exc.message,
            )
            raise
        except Exception as exc:
            shutil.rmtree(stage_tmp, ignore_errors=True)
            self.transition_state(
                model_id,
                "FAILED",
                error_code="install_failed",
                error_message=str(exc),
            )
            raise StudioError(
                f"Model install failed for '{model_id}': {exc}",
                error_code="install_failed",
                stage="model_install",
                retryable=True,
                status_code=500,
            ) from exc

    def uninstall_model(self, model_id: str) -> dict[str, Any]:
        """Remove an installed model directory cleanly (refuses while loaded/busy)."""
        info = self.get_model(model_id)
        if info is None:
            raise StudioError(
                f"Unknown model_id '{model_id}'",
                error_code="model_not_found",
                stage="model_registry",
                retryable=False,
                status_code=404,
            )
        if info["state"] in {"LOADING", "LOADED", "BUSY", "EVICTING"}:
            raise StudioError(
                f"Cannot uninstall '{model_id}' while in state {info['state']}; unload first",
                error_code="model_in_use",
                stage="model_registry",
                retryable=True,
                status_code=409,
            )
        lp = info.get("local_path") or ""
        if lp:
            shutil.rmtree(lp, ignore_errors=True)
        return self.transition_state(
            model_id,
            "NOT_INSTALLED",
            local_path="",
            sha256_actual="",
            disk_bytes=0,
            error_code="",
            error_message="",
        )

    def recommend_models(
        self,
        hw: HardwareSnapshot | None = None,
        *,
        priority: str = "balanced",
    ) -> dict[str, Any]:
        """Recommend optimal models per role given measured hardware tier, backends, & VRAM/RAM budget."""
        from .recommender import recommend_models_for_hardware

        snap = hw or probe_hardware(self.paths)
        out = recommend_models_for_hardware(self.list_models(), snap, priority=priority)
        for role_entry in (out.get("recommendations") or {}).values():
            if isinstance(role_entry, dict) and role_entry.get("primary") is None:
                alts = role_entry.get("alternatives") or []
                if alts:
                    role_entry["primary"] = alts[0]
        return out
