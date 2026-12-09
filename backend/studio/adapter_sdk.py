"""Custom Model Adapter SDK & third-party manifest loader (`Contract v1.0.0`).

Enables registering third-party model manifests (`.json` / `.yaml`) and
Python WorkerAdapter plugins without modifying Audio Studio core files.
"""

from __future__ import annotations

import importlib
import json
import threading
from pathlib import Path
from typing import Any

import yaml

from .capabilities import (
    SUPPORTED_BACKENDS,
    SUPPORTED_CAPABILITIES,
    ExecutionCombination,
    ModelAdapterContractV1,
    default_capabilities_for_role,
    default_execution_matrix,
)
from .errors import StudioError


def validate_custom_adapter_spec(spec: str, *, allow_import: bool = False) -> tuple[bool, str]:
    """Validate `module.sub:ClassName` adapter spec format and optionally verify WorkerAdapter methods."""
    clean = (spec or "").strip()
    if not clean:
        return True, ""
    if ":" not in clean:
        return False, f"Invalid adapter_spec '{clean}'; expected 'module.path:ClassName'"
    mod_name, cls_name = clean.split(":", 1)
    if not mod_name or not cls_name or not cls_name.isidentifier():
        return False, f"Malformed module/class in adapter_spec '{clean}'"
    if not allow_import:
        return True, ""
    try:
        mod = importlib.import_module(mod_name)
        cls = getattr(mod, cls_name)
    except Exception as exc:
        return False, f"Cannot import adapter '{clean}': {exc}"
    for req_method in ("load", "unload", "infer", "cancel"):
        if not callable(getattr(cls, req_method, None)):
            return False, f"Adapter class '{clean}' missing callable method '{req_method}()'"
    return True, ""


def validate_custom_manifest_payload(raw: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Validate and normalize a declarative custom manifest against `ModelAdapterContractV1`."""
    if not isinstance(raw, dict):
        raise StudioError("Manifest payload must be a JSON/YAML object", error_code="invalid_manifest", stage="adapter_sdk", status_code=400)
    mid = str(raw.get("model_id") or "").strip()
    if not mid or "/" not in mid:
        raise StudioError(
            "Manifest requires 'model_id' formatted as 'namespace/model-name'",
            error_code="invalid_manifest",
            stage="adapter_sdk",
            status_code=400,
        )

    role = str(raw.get("role") or "asr").strip().lower()
    warnings: list[str] = []

    raw_caps = [str(c).strip().lower() for c in (raw.get("capabilities") or []) if str(c).strip()]
    if not raw_caps:
        raw_caps = default_capabilities_for_role(
            role,
            supports_streaming=bool(raw.get("supports_streaming", False)),
            supports_cloning=bool(raw.get("supports_cloning", False)),
            supports_diarization=bool(raw.get("supports_diarization", False)),
        )
        warnings.append("No explicit 'capabilities' provided; inferred from role.")
    else:
        bad_caps = [c for c in raw_caps if c not in SUPPORTED_CAPABILITIES]
        if bad_caps:
            warnings.append(f"Non-standard capabilities declared: {bad_caps}")

    ok_spec, spec_msg = validate_custom_adapter_spec(str(raw.get("adapter_spec") or ""), allow_import=False)
    if not ok_spec:
        raise StudioError(spec_msg, error_code="invalid_adapter_spec", stage="adapter_sdk", status_code=400)

    combos_raw = raw.get("execution_combinations") or []
    combos: list[ExecutionCombination] = []
    if isinstance(combos_raw, list) and combos_raw:
        for item in combos_raw:
            if not isinstance(item, dict):
                continue
            b = str(item.get("backend") or "cpu").strip().lower()
            d = str(item.get("device") or "cpu").strip().lower()
            p = str(item.get("precision") or "fp32").strip().lower()
            if b not in SUPPORTED_BACKENDS:
                warnings.append(f"Backend '{b}' is outside standard SUPPORTED_BACKENDS")
            combos.append(
                ExecutionCombination(
                    backend=b,
                    device=d,
                    precision=p,
                    supported=bool(item.get("supported", True)),
                    notes=str(item.get("notes") or ""),
                )
            )
    else:
        combos = default_execution_matrix(
            str(raw.get("backend") or "pytorch"),
            str(raw.get("quantization") or "fp16"),
            int(raw.get("vram_est_mb") or 0),
        )

    normalized = {
        "contract_version": str(raw.get("contract_version") or "1.0.0"),
        "model_id": mid,
        "role": role,
        "family": str(raw.get("family") or mid.split("/")[-1]),
        "variant": str(raw.get("variant") or "custom"),
        "repo_or_url": str(raw.get("repo_or_url") or ""),
        "backend": str(raw.get("backend") or combos[0].backend),
        "runner_type": str(raw.get("runner_type") or "managed-worker"),
        "format": str(raw.get("format") or "safetensors"),
        "quantization": str(raw.get("quantization") or "fp16"),
        "languages": [str(x) for x in (raw.get("languages") or ["en"])],
        "supports_streaming": bool(raw.get("supports_streaming", False)),
        "supports_cloning": bool(raw.get("supports_cloning", False)),
        "supports_diarization": bool(raw.get("supports_diarization", False)),
        "min_tier": str(raw.get("min_tier") or "T1").upper(),
        "vram_est_mb": int(raw.get("vram_est_mb") or 0),
        "ram_est_mb": int(raw.get("ram_est_mb") or 512),
        "disk_mb": int(raw.get("disk_mb") or 256),
        "expected_sha256": str(raw.get("expected_sha256") or "").lower(),
        "required_files": [str(x) for x in (raw.get("required_files") or [])],
        "smoke_test_type": str(raw.get("smoke_test_type") or "load_only"),
        "license": str(raw.get("license") or "unknown"),
        "label": str(raw.get("label") or mid),
        "adapter_spec": str(raw.get("adapter_spec") or ""),
        "capabilities": raw_caps,
        "execution_combinations": [c.to_dict() for c in combos],
        "dependencies": [str(x) for x in (raw.get("dependencies") or [])],
        "known_limitations": [str(x) for x in (raw.get("known_limitations") or [])],
        "estimated_cold_start_ms": int(raw.get("estimated_cold_start_ms") or 1500),
    }
    return normalized, warnings


def load_dropin_manifests(custom_dir: Path) -> list[dict[str, Any]]:
    """Scan a directory of JSON/YAML plugin manifests and return validated entries."""
    if not custom_dir.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for path in sorted(custom_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".json", ".yaml", ".yml"}:
            continue
        raw = (
            json.loads(path.read_text(encoding="utf-8"))
            if path.suffix.lower() == ".json"
            else yaml.safe_load(path.read_text(encoding="utf-8"))
        )
        items = raw if isinstance(raw, list) else ([raw] if isinstance(raw, dict) else [])
        for item in items:
            normalized, _ = validate_custom_manifest_payload(item)
            entries.append(normalized)
    return entries


class ExampleCustomCapabilityAdapter:
    """Reference WorkerAdapter plugin demonstrating the ModelAdapterContractV1 SDK."""

    contract = ModelAdapterContractV1(
        model_id="plugin/example-asr-adapter",
        display_name="Example Plugin ASR Adapter",
        version="1.0.0",
        provider="custom-plugin",
        capabilities=["asr"],
        languages=["en"],
        execution_combinations=[ExecutionCombination("cpu", "cpu", "fp32", notes="Reference sample")],
        min_vram_mb=0,
        min_ram_mb=128,
        license="MIT",
    )

    def __init__(self) -> None:
        self.loaded = False
        self.model_id = ""
        self.device = "cpu"

    def load(self, model_id: str, local_path: str, device: str, params: dict[str, Any]) -> dict[str, Any]:
        self.model_id = model_id
        self.device = device
        self.loaded = True
        return {"loaded": True, "contract_version": self.contract.contract_version, "device": device}

    def unload(self) -> dict[str, Any]:
        self.loaded = False
        return {"unloaded": True}

    def infer(self, payload: dict[str, Any], cancel_event: threading.Event) -> dict[str, Any]:
        if cancel_event.is_set():
            raise InterruptedError("Cancelled")
        return {
            "ok": True,
            "model_id": self.model_id,
            "text": str(payload.get("test_text") or "example custom adapter output"),
        }

    def cancel(self) -> None:
        return
