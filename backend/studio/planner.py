"""Resource-Aware DAG Execution Planner with Concurrency & Substitution Policies."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .capabilities import probe_available_runtime_backends, select_execution_backend
from .hardware import HardwareSnapshot, probe_hardware
from .model_registry import ModelRegistry

CONCURRENCY_POLICIES: tuple[str, ...] = (
    "exclusive",
    "shared",
    "cpu_fallback",
    "deferred",
    "priority_scheduled",
)

STAGE_DEFAULT_CAPABILITY: dict[str, str] = {
    "extract_audio": "audio_mastering",
    "vad": "vad",
    "asr": "asr",
    "diarize": "diarization",
    "translate": "translation",
    "tts": "tts",
    "enhance": "speech_enhancement",
    "denoise": "noise_suppression",
    "stem_separate": "source_separation",
    "music_generate": "music_generation",
    "sfx_generate": "sfx_generation",
    "dub_mix": "dubbing",
    "audiobook_render": "audiobook_generation",
    "master": "audio_mastering",
}


@dataclass
class PlannedStage:
    """Concrete execution plan produced for a single pipeline stage."""

    stage_id: str
    stage_type: str
    capability: str
    depends_on: list[str]
    requested_model: str
    selected_model: str
    substituted: bool
    substitution_reason: str
    selected_backend: str
    selected_device: str
    selected_precision: str
    execution_node: str
    concurrency_policy: str
    parallel_group: int
    estimated_vram_mb: int
    estimated_ram_mb: int
    estimated_duration_ms: int
    fallback_strategy: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionPlan:
    """Inspectable, user-overrideable DAG execution plan produced before running a pipeline."""

    pipeline_id: str
    pipeline_name: str
    tier: str
    hardware_profile: str
    interactive: bool
    streaming_required: bool
    stages: list[PlannedStage] = field(default_factory=list)
    peak_estimated_vram_mb: int = 0
    peak_estimated_ram_mb: int = 0
    total_estimated_duration_ms: int = 0
    warnings: list[str] = field(default_factory=list)
    substitutions: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline_id": self.pipeline_id,
            "pipeline_name": self.pipeline_name,
            "tier": self.tier,
            "hardware_profile": self.hardware_profile,
            "interactive": self.interactive,
            "streaming_required": self.streaming_required,
            "stages": [s.to_dict() for s in self.stages],
            "peak_estimated_vram_mb": self.peak_estimated_vram_mb,
            "peak_estimated_ram_mb": self.peak_estimated_ram_mb,
            "total_estimated_duration_ms": self.total_estimated_duration_ms,
            "warnings": list(self.warnings),
            "substitutions": list(self.substitutions),
        }


def topological_layers(stages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Validate acyclic DAG dependencies and partition stages into parallel topological layers."""
    by_id: dict[str, dict[str, Any]] = {}
    for st in stages:
        sid = str(st.get("stage_id") or "").strip()
        if not sid:
            raise ValueError("Every stage requires a non-empty 'stage_id'")
        if sid in by_id:
            raise ValueError(f"Duplicate stage_id '{sid}'")
        by_id[sid] = st

    in_deg: dict[str, int] = {sid: 0 for sid in by_id}
    children: dict[str, list[str]] = {sid: [] for sid in by_id}
    for sid, st in by_id.items():
        deps = [str(d) for d in (st.get("depends_on") or [])]
        for d in deps:
            if d not in by_id:
                raise ValueError(f"Stage '{sid}' depends on unknown stage '{d}'")
            in_deg[sid] += 1
            children[d].append(sid)

    layers: list[list[dict[str, Any]]] = []
    ready = sorted([sid for sid, deg in in_deg.items() if deg == 0])
    visited = 0
    while ready:
        layer_ids = list(ready)
        layers.append([by_id[sid] for sid in layer_ids])
        visited += len(layer_ids)
        nxt: list[str] = []
        for sid in layer_ids:
            for ch in children[sid]:
                in_deg[ch] -= 1
                if in_deg[ch] == 0:
                    nxt.append(ch)
        ready = sorted(nxt)

    if visited != len(by_id):
        raise ValueError("Pipeline DAG contains a cycle")
    return layers


class ExecutionPlanner:
    """Computes safe concurrency groups, hardware-fitted models, and fallback plans for DAG pipelines."""

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry

    def create_plan(
        self,
        spec: dict[str, Any],
        *,
        hw: HardwareSnapshot | None = None,
        model_overrides: dict[str, str] | None = None,
        device_overrides: dict[str, str] | None = None,
        node_overrides: dict[str, str] | None = None,
        interactive: bool = False,
        streaming_required: bool = False,
    ) -> ExecutionPlan:
        """Build an inspectable ExecutionPlan for a PipelineSpec without running inference yet."""
        snap = hw or probe_hardware(self.registry.paths)
        runtime_backends = snap.available_backends or probe_available_runtime_backends()
        overrides = dict(model_overrides or {})
        dev_overrides = dict(device_overrides or {})
        node_map = dict(node_overrides or {})

        raw_stages = list(spec.get("stages") or [])
        layers = topological_layers(raw_stages)

        planned_stages: list[PlannedStage] = []
        warnings: list[str] = []
        substitutions: list[dict[str, str]] = []
        free_vram = snap.free_vram_mb if snap.nvidia_gpu_found else 0
        free_ram = max(snap.usable_ram_budget_mb, snap.free_ram_mb)

        parallel_group_idx = 0
        peak_vram = 0
        peak_ram = 0
        total_dur_ms = 0

        for layer in layers:
            # Determine if stages within this topological layer can truly run in parallel
            layer_vram_sum = 0
            layer_ram_sum = 0
            layer_durations: list[int] = []

            layer_planned: list[PlannedStage] = []
            for st in layer:
                sid = str(st["stage_id"])
                stype = str(st.get("stage_type") or "asr").lower()
                cap = str(st.get("capability") or STAGE_DEFAULT_CAPABILITY.get(stype, "asr")).lower()
                req_model = str(overrides.get(sid) or st.get("model_id") or "").strip()
                pref_dev = str(dev_overrides.get(sid) or st.get("device") or "auto").strip().lower()
                exec_node = str(node_map.get(sid) or st.get("execution_node") or "local").strip()

                # Non-model deterministic utilities (extract_audio / dub_mix / master / sfx / audiobook utilities)
                non_model_stage = stype in {"extract_audio", "translate", "dub_mix", "audiobook_render", "master", "sfx_generate"} and not req_model
                if non_model_stage:
                    sel_model = ""
                    subst = False
                    subst_reason = ""
                    sel_backend = "cpu"
                    sel_device = "cpu"
                    sel_prec = "fp32"
                    vram_est = 0
                    ram_est = 256 if stype != "stem_separate" else 900
                    cold_ms = 500
                    fallback_strat = "inprocess_cpu_dsp"
                else:
                    # Resolve via capability + handle missing model substitution automatically
                    resolved_mid = ""
                    subst = False
                    subst_reason = ""
                    if req_model and req_model != "auto":
                        info = self.registry.get_model(req_model)
                        if info and (info["state"] in {"READY", "LOADED", "UNLOADED"} or info.get("staged_available")):
                            resolved_mid = req_model
                        else:
                            # Auto-substitute installed/compatible alternative implementing `cap`
                            try:
                                cap_res = self.registry.resolve_capability(cap, preferred_device=pref_dev, hw=snap)
                                resolved_mid = str(cap_res["model_id"])
                                subst = True
                                subst_reason = f"Requested model '{req_model}' unavailable; substituted '{resolved_mid}' for capability '{cap}'."
                                substitutions.append({"stage_id": sid, "requested": req_model, "substituted": resolved_mid, "reason": subst_reason})
                                warnings.append(subst_reason)
                            except Exception:
                                resolved_mid = req_model
                                warnings.append(f"Stage '{sid}' requested '{req_model}' which is not installed locally.")
                    else:
                        try:
                            cap_res = self.registry.resolve_capability(cap, preferred_device=pref_dev, hw=snap)
                            resolved_mid = str(cap_res["model_id"])
                        except Exception:
                            resolved_mid = "auto"

                    m_obj = self.registry.get_manifest(resolved_mid)
                    if m_obj is not None:
                        contract = m_obj.to_contract()
                        bsel = select_execution_backend(
                            contract.execution_combinations,
                            preferred_device=pref_dev,
                            available_vram_mb=free_vram,
                            min_vram_mb=contract.min_vram_mb,
                            runtime_backends=runtime_backends,
                        )
                        sel_model = resolved_mid
                        sel_backend = bsel.selected_backend if bsel.selected_backend != "none" else "cpu"
                        sel_device = bsel.selected_device if bsel.selected_device != "none" else "cpu"
                        sel_prec = bsel.selected_precision if bsel.selected_precision != "none" else "fp32"
                        vram_est = int(contract.min_vram_mb if sel_device == "cuda" else 0)
                        ram_est = int(contract.min_ram_mb)
                        cold_ms = int(contract.estimated_cold_start_ms)
                        fallback_strat = bsel.reason
                    else:
                        sel_model = resolved_mid or "builtin"
                        sel_backend = "cpu"
                        sel_device = "cpu"
                        sel_prec = "fp32"
                        vram_est = 0
                        ram_est = 400
                        cold_ms = 800
                        fallback_strat = "deterministic_fallback"

                # Concurrency policy evaluation inside layer
                if stype == "music_generate" or vram_est >= 4000:
                    conc_policy = "exclusive"
                elif len(layer) > 1 and (layer_vram_sum + vram_est > max(512, free_vram) and vram_est > 0):
                    conc_policy = "priority_scheduled"
                    warnings.append(
                        f"Layer GPU contention detected at '{sid}'; serializing CUDA allocation within layer."
                    )
                elif len(layer) > 1 and (layer_ram_sum + ram_est > max(1024, free_ram)):
                    conc_policy = "deferred"
                    warnings.append(
                        f"Host RAM budget tight ({free_ram} MB); deferring parallel stage '{sid}' sequentially."
                    )
                else:
                    conc_policy = str(st.get("concurrency_policy") or ("shared" if len(layer) > 1 else "exclusive"))

                if interactive and conc_policy == "deferred":
                    conc_policy = "priority_scheduled"

                est_dur = cold_ms + (2500 if vram_est > 0 else 1200)
                layer_vram_sum = max(layer_vram_sum, vram_est) if conc_policy in {"exclusive", "priority_scheduled"} else (layer_vram_sum + vram_est)
                layer_ram_sum += ram_est if conc_policy == "shared" else 0
                peak_ram = max(peak_ram, ram_est if conc_policy != "shared" else layer_ram_sum)
                layer_durations.append(est_dur)

                layer_planned.append(
                    PlannedStage(
                        stage_id=sid,
                        stage_type=stype,
                        capability=cap,
                        depends_on=[str(d) for d in (st.get("depends_on") or [])],
                        requested_model=req_model or "auto",
                        selected_model=sel_model,
                        substituted=subst,
                        substitution_reason=subst_reason,
                        selected_backend=sel_backend,
                        selected_device=sel_device,
                        selected_precision=sel_prec,
                        execution_node=exec_node,
                        concurrency_policy=conc_policy,
                        parallel_group=parallel_group_idx,
                        estimated_vram_mb=vram_est,
                        estimated_ram_mb=ram_est,
                        estimated_duration_ms=est_dur,
                        fallback_strategy=fallback_strat,
                    )
                )

            # Split parallel groups cleanly if a stage requires exclusive/deferred serialization
            if any(p.concurrency_policy in {"exclusive", "deferred", "priority_scheduled"} for p in layer_planned) and len(layer_planned) > 1:
                for p in layer_planned:
                    p.parallel_group = parallel_group_idx
                    parallel_group_idx += 1
                    planned_stages.append(p)
                total_dur_ms += sum(layer_durations)
            else:
                for p in layer_planned:
                    p.parallel_group = parallel_group_idx
                    planned_stages.append(p)
                parallel_group_idx += 1
                total_dur_ms += max(layer_durations) if layer_durations else 0

            peak_vram = max(peak_vram, layer_vram_sum)

        return ExecutionPlan(
            pipeline_id=str(spec.get("pipeline_id") or "ad_hoc"),
            pipeline_name=str(spec.get("name") or spec.get("pipeline_id") or "Pipeline"),
            tier=snap.tier,
            hardware_profile=snap.hardware_profile,
            interactive=interactive,
            streaming_required=streaming_required,
            stages=planned_stages,
            peak_estimated_vram_mb=peak_vram,
            peak_estimated_ram_mb=peak_ram,
            total_estimated_duration_ms=total_dur_ms,
            warnings=warnings,
            substitutions=substitutions,
        )

