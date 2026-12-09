"""Distributed multi-node execution foundation for Adaptive Local AI Audio Studio.

Provides transport-independent contracts (`RemoteStageRequestV1` / `RemoteStageResultV1`),
node capability advertisement, HMAC-SHA256 authentication with replay-nonce protection,
cost-aware node scheduling (compute + transfer latency), chunked SHA-256 artifact
transfer, idempotent stage execution, and disconnect recovery.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from .planner import STAGE_DEFAULT_CAPABILITY
from .errors import StudioError
from .hardware import probe_hardware
from .paths import StudioPaths


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

REMOTE_PROTOCOL_VERSION = "1.0.0"


@dataclass
class NodeIdentity:
    node_id: str
    name: str
    endpoint_url: str
    os_name: str = ""
    arch: str = ""
    role: str = "worker"  # orchestrator | worker | hybrid


@dataclass
class NodeCapabilityAdvertisement:
    node_id: str
    name: str
    endpoint_url: str
    os: str
    arch: str
    role: str = "worker"
    cpu_cores: int = 1
    ram_total_mb: int = 0
    ram_free_mb: int = 0
    gpu_name: str = ""
    gpu_vram_mb: int = 0
    vram_free_mb: int = 0
    installed_models: list[str] = field(default_factory=list)
    supported_capabilities: list[str] = field(default_factory=list)
    supported_backends: list[str] = field(default_factory=lambda: ["cpu"])
    queue_length: int = 0
    active_jobs: int = 0
    estimated_rtt_ms: float = 1.0
    bandwidth_mbps: float = 1000.0
    health: str = "online"  # online | degraded | offline | revoked
    protocol_version: str = REMOTE_PROTOCOL_VERSION
    last_heartbeat_epoch: float = field(default_factory=time.time)
    last_heartbeat_utc: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RemoteStageRequestV1:
    """Transport-independent stage execution specification."""

    request_id: str
    job_id: str
    stage_id: str
    stage_type: str
    capability: str
    model_id: str = ""
    input_refs: dict[str, Any] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)
    resource_constraints: dict[str, Any] = field(default_factory=dict)
    priority: int = 50
    idempotency_key: str = ""
    protocol_version: str = REMOTE_PROTOCOL_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RemoteStageResultV1:
    """Verified stage execution result returned by a remote worker node."""

    request_id: str
    job_id: str
    stage_id: str
    node_id: str
    status: str  # completed | failed | cancelled
    output_refs: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    resource_usage: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    error_message: str = ""
    retryable: bool = False
    artifact_checksums: dict[str, str] = field(default_factory=dict)
    protocol_version: str = REMOTE_PROTOCOL_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class NodeAuthSigner:
    """HMAC-SHA256 request signer and replay-nonce validator for inter-node RPC."""

    def __init__(self, secret: str | None = None, *, max_clock_skew_s: float = 120.0) -> None:
        raw = (secret or os.environ.get("OMNIVOICE_NODE_SECRET") or "jarvis-studio-default-cluster-key").encode("utf-8")
        self._secret = raw
        self._max_skew = float(max_clock_skew_s)
        self._lock = threading.Lock()
        self._seen_nonces: dict[str, float] = {}

    def sign_headers(self, method: str, path: str, body_bytes: bytes, *, ts: float | None = None, nonce: str = "") -> dict[str, str]:
        ts_val = f"{ts if ts is not None else time.time():.3f}"
        nonce_val = nonce or secrets.token_hex(12)
        body_hash = hashlib.sha256(body_bytes).hexdigest()
        canonical = f"{method.upper()}\n{path}\n{body_hash}\n{ts_val}\n{nonce_val}".encode("utf-8")
        sig = hmac.new(self._secret, canonical, hashlib.sha256).hexdigest()
        return {
            "X-Studio-Node-Timestamp": ts_val,
            "X-Studio-Node-Nonce": nonce_val,
            "X-Studio-Node-Signature": sig,
        }

    def verify_headers(self, method: str, path: str, body_bytes: bytes, headers: dict[str, str]) -> None:
        norm = {k.lower(): v for k, v in headers.items()}
        ts_str = norm.get("x-studio-node-timestamp", "")
        nonce = norm.get("x-studio-node-nonce", "")
        sig = norm.get("x-studio-node-signature", "")
        if not ts_str or not nonce or not sig:
            raise StudioError(
                "Missing inter-node authentication headers",
                error_code="missing_node_signature",
                stage="distributed_auth",
                status_code=401,
            )
        try:
            ts_val = float(ts_str)
        except ValueError as exc:
            raise StudioError("Invalid node timestamp header", error_code="invalid_signature", stage="distributed_auth", status_code=401) from exc

        now = time.time()
        if abs(now - ts_val) > self._max_skew:
            raise StudioError(
                "Expired inter-node request timestamp",
                error_code="signature_expired",
                stage="distributed_auth",
                status_code=401,
            )

        body_hash = hashlib.sha256(body_bytes).hexdigest()
        canonical = f"{method.upper()}\n{path}\n{body_hash}\n{ts_str}\n{nonce}".encode("utf-8")
        expected = hmac.new(self._secret, canonical, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, sig):
            raise StudioError(
                "Invalid inter-node HMAC signature",
                error_code="invalid_signature",
                stage="distributed_auth",
                status_code=401,
            )

        with self._lock:
            cutoff = now - (self._max_skew * 2)
            stale = [n for n, t in self._seen_nonces.items() if t < cutoff]
            for n in stale:
                self._seen_nonces.pop(n, None)
            if nonce in self._seen_nonces:
                raise StudioError(
                    "Replay nonce detected on inter-node request",
                    error_code="replay_detected",
                    stage="distributed_auth",
                    status_code=401,
                )
            self._seen_nonces[nonce] = ts_val


class NodeRegistry:
    """Thread-safe cluster node directory with heartbeat monitoring and revocation."""

    def __init__(self, *, heartbeat_timeout_s: float = 30.0) -> None:
        self._lock = threading.RLock()
        self._nodes: dict[str, NodeCapabilityAdvertisement] = {}
        self._revoked: set[str] = set()
        self._heartbeat_timeout_s = float(heartbeat_timeout_s)

    def register(self, payload: dict[str, Any]) -> NodeCapabilityAdvertisement:
        nid = str(payload.get("node_id") or f"node_{uuid.uuid4().hex[:8]}").strip()
        with self._lock:
            if nid in self._revoked:
                raise StudioError(
                    f"Node '{nid}' is revoked and must be unrevoked before re-registering",
                    error_code="node_revoked",
                    stage="distributed_registry",
                    status_code=403,
                )
            adv = NodeCapabilityAdvertisement(
                node_id=nid,
                name=str(payload.get("name") or nid),
                endpoint_url=str(payload.get("endpoint_url") or "").rstrip("/"),
                os=str(payload.get("os") or "unknown"),
                arch=str(payload.get("arch") or "unknown"),
                role=str(payload.get("role") or "worker"),
                cpu_cores=int(payload.get("cpu_cores") or 1),
                ram_total_mb=int(payload.get("ram_total_mb") or 0),
                ram_free_mb=int(payload.get("ram_free_mb") or payload.get("ram_total_mb") or 0),
                gpu_name=str(payload.get("gpu_name") or ""),
                gpu_vram_mb=int(payload.get("gpu_vram_mb") or 0),
                vram_free_mb=int(payload.get("vram_free_mb") or payload.get("gpu_vram_mb") or 0),
                installed_models=[str(x) for x in (payload.get("installed_models") or [])],
                supported_capabilities=[str(x) for x in (payload.get("supported_capabilities") or [])],
                supported_backends=[str(x) for x in (payload.get("supported_backends") or ["cpu"])],
                queue_length=int(payload.get("queue_length") or 0),
                active_jobs=int(payload.get("active_jobs") or 0),
                estimated_rtt_ms=float(payload.get("estimated_rtt_ms") or 2.0),
                bandwidth_mbps=float(payload.get("bandwidth_mbps") or 1000.0),
                health="online",
                last_heartbeat_epoch=time.time(),
                last_heartbeat_utc=utc_now_iso(),
            )
            self._nodes[nid] = adv
            return adv

    def heartbeat(self, node_id: str, patch: dict[str, Any] | None = None) -> NodeCapabilityAdvertisement:
        with self._lock:
            if node_id in self._revoked:
                raise StudioError(
                    f"Node '{node_id}' is revoked",
                    error_code="node_revoked",
                    stage="distributed_registry",
                    status_code=403,
                )
            node = self._nodes.get(node_id)
            if node is None:
                raise StudioError(
                    f"Unknown node '{node_id}'",
                    error_code="node_not_found",
                    stage="distributed_registry",
                    status_code=404,
                )
            p = patch or {}
            for int_field in ("ram_free_mb", "vram_free_mb", "queue_length", "active_jobs"):
                if int_field in p:
                    setattr(node, int_field, int(p[int_field]))
            if "estimated_rtt_ms" in p:
                node.estimated_rtt_ms = float(p["estimated_rtt_ms"])
            if "installed_models" in p:
                node.installed_models = [str(x) for x in p["installed_models"]]
            node.health = str(p.get("health") or "online")
            node.last_heartbeat_epoch = time.time()
            node.last_heartbeat_utc = utc_now_iso()
            return node

    def revoke(self, node_id: str) -> dict[str, Any]:
        with self._lock:
            self._revoked.add(node_id)
            if node_id in self._nodes:
                self._nodes[node_id].health = "revoked"
            return {"ok": True, "node_id": node_id, "revoked": True}

    def list_nodes(self, *, refresh_health: bool = True) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock:
            out: list[dict[str, Any]] = []
            for n in self._nodes.values():
                if refresh_health and n.health not in {"revoked", "offline"}:
                    if (now - n.last_heartbeat_epoch) > self._heartbeat_timeout_s:
                        n.health = "offline"
                d = n.to_dict()
                d["status"] = n.health
                out.append(d)
            return out

    def get(self, node_id: str) -> NodeCapabilityAdvertisement | None:
        self.list_nodes(refresh_health=True)
        with self._lock:
            return self._nodes.get(node_id)


def local_node_advertisement(paths: StudioPaths, registry: Any) -> dict[str, Any]:
    """Build current host's NodeCapabilityAdvertisement summary."""
    hw = probe_hardware(paths).to_dict()
    installed = [m["model_id"] for m in registry.list_models(state="INSTALLED")] if registry else []
    ready_caps = sorted({c for c in STAGE_DEFAULT_CAPABILITY.values()})
    return {
        "node_id": os.environ.get("OMNIVOICE_NODE_ID") or "local",
        "name": os.environ.get("COMPUTERNAME") or "Local Audio Studio Node",
        "endpoint_url": "local://in-process",
        "os": hw.get("os", "windows"),
        "arch": hw.get("arch", "x86_64"),
        "role": "orchestrator",
        "cpu_cores": int(hw.get("physical_cores") or hw.get("cpu_count") or 1),
        "ram_total_mb": int(hw.get("total_ram_mb") or 0),
        "ram_free_mb": int(hw.get("free_ram_mb") or 0),
        "gpu_name": str(hw.get("gpu_name") or ""),
        "gpu_vram_mb": int(hw.get("total_vram_mb") or 0),
        "vram_free_mb": int(hw.get("free_vram_mb") or 0),
        "installed_models": installed,
        "supported_capabilities": ready_caps,
        "supported_backends": [b for b, ok in (hw.get("available_backends") or {}).items() if ok],
        "health": "online",
    }


class NodeScheduler:
    """Cost-aware node selector accounting for compute capability, queue load, and artifact transfer time."""

    def __init__(self, registry: NodeRegistry) -> None:
        self.registry = registry

    def select_node(
        self,
        *,
        stage_type: str,
        capability: str = "",
        model_id: str = "",
        required_vram_mb: int = 0,
        input_bytes: int = 0,
        preferred_node: str = "",
        exclude_nodes: set[str] | None = None,
    ) -> dict[str, Any]:
        cap = (capability or STAGE_DEFAULT_CAPABILITY.get(stage_type, stage_type)).lower()
        excluded = exclude_nodes or set()
        candidates = [
            n
            for n in self.registry.list_nodes(refresh_health=True)
            if n["health"] == "online" and n["node_id"] not in excluded
        ]

        if preferred_node and preferred_node not in {"", "auto", "local"}:
            exact = [n for n in candidates if n["node_id"] == preferred_node]
            if not exact:
                raise StudioError(
                    f"Preferred execution node '{preferred_node}' is offline, revoked, or unregistered",
                    error_code="node_unavailable",
                    stage="distributed_scheduler",
                    retryable=True,
                    status_code=503,
                )
            return {
                "selected_node": preferred_node,
                "reason": "Explicitly assigned execution_node",
                "node": exact[0],
                "estimated_total_ms": exact[0].get("estimated_rtt_ms", 2.0),
            }

        best: dict[str, Any] | None = None
        best_cost = float("inf")
        best_reason = ""

        for node in candidates:
            caps = [c.lower() for c in (node.get("supported_capabilities") or [])]
            if caps and cap not in caps:
                continue
            if required_vram_mb > 0 and int(node.get("vram_free_mb") or 0) < required_vram_mb:
                continue
            bw_bytes_per_ms = max(1000.0, (float(node.get("bandwidth_mbps") or 1000.0) * 125_000.0) / 1000.0)
            transfer_ms = float(input_bytes) / bw_bytes_per_ms
            queue_penalty_ms = int(node.get("queue_length") or 0) * 1500.0 + int(node.get("active_jobs") or 0) * 800.0
            model_bonus_ms = -500.0 if (model_id and model_id in (node.get("installed_models") or [])) else 400.0
            gpu_bonus_ms = -300.0 if int(node.get("vram_free_mb") or 0) >= 2000 else 0.0
            cost = float(node.get("estimated_rtt_ms") or 2.0) + transfer_ms + queue_penalty_ms + model_bonus_ms + gpu_bonus_ms
            if cost < best_cost:
                best_cost = cost
                best = node
                best_reason = (
                    f"Selected {node['node_id']} (est_cost={round(cost, 1)}ms: "
                    f"transfer={round(transfer_ms, 1)}ms, queue={node.get('queue_length', 0)})"
                )

        if best is None:
            return {
                "selected_node": "local",
                "reason": "No remote node matched requirements; running locally",
                "node": None,
                "estimated_total_ms": 0.0,
            }
        return {
            "selected_node": best["node_id"],
            "reason": best_reason,
            "node": best,
            "estimated_total_ms": round(max(0.0, best_cost), 2),
        }


class DistributedCoordinator:
    """Orchestrator-side remote stage dispatcher, chunked artifact transporter, and fail-over manager."""

    def __init__(
        self,
        paths: StudioPaths,
        registry: NodeRegistry,
        signer: NodeAuthSigner | None = None,
        *,
        local_stage_executor: Callable[[RemoteStageRequestV1], RemoteStageResultV1] | None = None,
    ) -> None:
        self.paths = paths
        self.nodes = registry
        self.scheduler = NodeScheduler(registry)
        self.signer = signer or NodeAuthSigner()
        self.local_stage_executor = local_stage_executor
        self._lock = threading.Lock()
        self._idempotency_cache: dict[str, dict[str, Any]] = {}
        self.transfer_dir = paths.data_dir / "distributed_artifacts"
        self.transfer_dir.mkdir(parents=True, exist_ok=True)

    def _signed_post(self, endpoint_url: str, path: str, payload: dict[str, Any], *, timeout: float = 120.0) -> dict[str, Any]:
        body_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            **self.signer.sign_headers("POST", path, body_bytes),
        }
        with httpx.Client(trust_env=False, timeout=timeout) as client:
            resp = client.post(f"{endpoint_url.rstrip('/')}{path}", content=body_bytes, headers=headers)
        if resp.status_code >= 400:
            raise StudioError(
                f"Remote node RPC {path} returned HTTP {resp.status_code}: {resp.text[:240]}",
                error_code="remote_rpc_failed",
                stage="distributed_execution",
                retryable=resp.status_code in {408, 429, 500, 502, 503, 504},
                status_code=502,
            )
        return resp.json()

    def push_artifact_chunked(self, endpoint_url: str, local_path: Path, *, chunk_bytes: int = 256 * 1024) -> dict[str, Any]:
        """Stream a local file to a worker node in verified SHA-256 chunks."""
        if not local_path.is_file():
            raise StudioError(f"Missing artifact for remote push: {local_path}", error_code="artifact_missing", status_code=404)
        total_sha = compute_file_sha256(local_path)
        size = local_path.stat().st_size
        remote_name = f"{total_sha[:12]}_{local_path.name}"
        offset = 0
        resp: dict[str, Any] = {}
        with open(local_path, "rb") as fh:
            idx = 0
            while True:
                buf = fh.read(chunk_bytes)
                if not buf and idx > 0:
                    break
                is_last = (offset + len(buf)) >= size
                payload = {
                    "artifact_name": remote_name,
                    "chunk_index": idx,
                    "offset": offset,
                    "total_size": size,
                    "expected_sha256": total_sha,
                    "chunk_sha256": hashlib.sha256(buf).hexdigest(),
                    "data_b64": base64.b64encode(buf).decode("ascii"),
                    "is_last": is_last,
                }
                resp = self._signed_post(endpoint_url, "/api/v1/nodes/artifacts/chunk", payload, timeout=60.0)
                offset += len(buf)
                idx += 1
                if is_last:
                    break
        return resp

    def pull_artifact(self, endpoint_url: str, remote_name: str, expected_sha256: str = "") -> Path:
        """Download a remote stage output file and verify SHA-256 checksum."""
        dest = self.transfer_dir / f"pulled_{uuid.uuid4().hex[:8]}_{Path(remote_name).name}"
        path = f"/api/v1/nodes/artifacts/{remote_name}"
        headers = self.signer.sign_headers("GET", path, b"")
        with httpx.Client(trust_env=False, timeout=120.0) as client:
            resp = client.get(f"{endpoint_url.rstrip('/')}{path}", headers=headers)
        if resp.status_code != 200:
            raise StudioError(
                f"Failed to pull remote artifact '{remote_name}': HTTP {resp.status_code}",
                error_code="artifact_pull_failed",
                status_code=502,
            )
        dest.write_bytes(resp.content)
        actual_sha = compute_file_sha256(dest)
        if expected_sha256 and actual_sha != expected_sha256:
            dest.unlink(missing_ok=True)
            raise StudioError(
                f"Remote artifact SHA-256 mismatch for {remote_name}: expected {expected_sha256}, got {actual_sha}",
                error_code="checksum_mismatch",
                stage="distributed_artifact_verify",
                retryable=True,
                status_code=502,
            )
        return dest

    def receive_artifact_chunk(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Server-side chunk receiver verifying chunk + final file SHA-256 atomically."""
        name = Path(str(payload.get("artifact_name") or "")).name
        if not name:
            raise StudioError("artifact_name is required", error_code="invalid_artifact_name", status_code=400)
        buf = base64.b64decode(str(payload.get("data_b64") or ""))
        chunk_sha = hashlib.sha256(buf).hexdigest()
        expected_chunk_sha = str(payload.get("chunk_sha256") or "")
        if expected_chunk_sha and chunk_sha != expected_chunk_sha:
            raise StudioError("Artifact chunk SHA-256 mismatch", error_code="chunk_checksum_mismatch", status_code=400)

        part_path = self.transfer_dir / f".{name}.part"
        final_path = self.transfer_dir / name
        idx = int(payload.get("chunk_index") or 0)
        mode = "wb" if idx == 0 else "ab"
        with open(part_path, mode) as fh:
            fh.write(buf)

        if bool(payload.get("is_last")):
            total_expected = str(payload.get("expected_sha256") or "")
            actual_total = compute_file_sha256(part_path)
            if total_expected and actual_total != total_expected:
                part_path.unlink(missing_ok=True)
                raise StudioError(
                    f"Reassembled artifact SHA-256 mismatch: expected {total_expected}, got {actual_total}",
                    error_code="checksum_mismatch",
                    status_code=400,
                )
            shutil.move(str(part_path), str(final_path))
            return {"ok": True, "artifact_name": name, "path": str(final_path), "sha256": actual_total, "complete": True}

        return {"ok": True, "artifact_name": name, "chunk_index": idx, "complete": False}

    def execute_stage_locally_as_worker(self, req: RemoteStageRequestV1) -> dict[str, Any]:
        """Worker-node side handler executing an incoming signed `RemoteStageRequestV1` idempotently."""
        if req.idempotency_key:
            with self._lock:
                cached = self._idempotency_cache.get(req.idempotency_key)
                if cached is not None:
                    return {**cached, "idempotent_replay": True}

        if self.local_stage_executor is None:
            raise StudioError("Worker node has no local stage executor configured", error_code="no_worker_executor", status_code=501)

        result = self.local_stage_executor(req)
        # Compute SHA-256 for any produced local audio/video files so orchestrator verifies integrity!
        checksums = dict(result.artifact_checksums)
        out_refs = dict(result.output_refs)
        for key in ("audio_path", "output_path", "video_path"):
            p_str = str(out_refs.get(key) or "")
            if p_str and Path(p_str).is_file():
                p = Path(p_str)
                sha = compute_file_sha256(p)
                staged_name = f"{sha[:12]}_{p.name}"
                staged_dest = self.transfer_dir / staged_name
                if p.resolve() != staged_dest.resolve():
                    shutil.copy2(p, staged_dest)
                checksums[staged_name] = sha
                out_refs[f"{key}_remote_name"] = staged_name
        result.artifact_checksums = checksums
        result.output_refs = out_refs
        payload = result.to_dict()
        if req.idempotency_key and result.status == "completed":
            with self._lock:
                self._idempotency_cache[req.idempotency_key] = payload
        return payload

    def dispatch_planned_stage(self, planned: Any, ctx: dict[str, Any], *, max_failover: int = 2) -> dict[str, Any]:
        """PipelineEngine `remote_executor` implementation with failover and SHA-256 verification."""
        run_inputs = dict(ctx.get("run_inputs") or {})
        upstream = dict(ctx.get("upstream") or {})
        params = dict(ctx.get("parameters") or {})
        merged_inputs: dict[str, Any] = {**run_inputs}
        for dep in getattr(planned, "depends_on", []):
            up = upstream.get(dep) or {}
            if up.get("output_path"):
                merged_inputs["audio_path"] = up["output_path"]
            elif up.get("audio_path"):
                merged_inputs["audio_path"] = up["audio_path"]

        input_path_str = str(merged_inputs.get("audio_path") or merged_inputs.get("media_path") or "")
        input_size = Path(input_path_str).stat().st_size if input_path_str and Path(input_path_str).is_file() else 0

        tried_nodes: set[str] = set()
        last_err: Exception | None = None
        for attempt in range(max_failover + 1):
            pref = planned.execution_node if attempt == 0 else "auto"
            sel = self.scheduler.select_node(
                stage_type=planned.stage_type,
                capability=planned.capability,
                model_id=planned.selected_model,
                required_vram_mb=planned.estimated_vram_mb,
                input_bytes=input_size,
                preferred_node=pref,
                exclude_nodes=tried_nodes,
            )
            node = sel.get("node")
            if node is None:
                break
            nid = node["node_id"]
            tried_nodes.add(nid)
            endpoint = node["endpoint_url"]

            remote_refs = dict(merged_inputs)
            try:
                if input_path_str and Path(input_path_str).is_file():
                    push_res = self.push_artifact_chunked(endpoint, Path(input_path_str))
                    remote_refs["audio_path"] = push_res["path"]

                req = RemoteStageRequestV1(
                    request_id=f"rreq_{uuid.uuid4().hex[:10]}",
                    job_id=str(ctx.get("run_id") or planned.stage_id),
                    stage_id=planned.stage_id,
                    stage_type=planned.stage_type,
                    capability=planned.capability,
                    model_id=planned.selected_model,
                    input_refs=remote_refs,
                    parameters=params,
                    resource_constraints={
                        "vram_est_mb": planned.estimated_vram_mb,
                        "ram_est_mb": planned.estimated_ram_mb,
                    },
                    idempotency_key=f"{planned.stage_id}:{hashlib.sha256(json.dumps(merged_inputs, sort_keys=True, default=str).encode()).hexdigest()[:16]}",
                )
                resp = self._signed_post(endpoint, "/api/v1/remote/execute", req.to_dict(), timeout=180.0)
                if resp.get("status") != "completed":
                    raise StudioError(
                        str(resp.get("error_message") or "Remote stage execution failed"),
                        error_code="remote_stage_failed",
                        stage=planned.stage_id,
                        retryable=bool(resp.get("retryable", True)),
                        status_code=502,
                    )
                out_refs = dict(resp.get("output_refs") or {})
                checksums = dict(resp.get("artifact_checksums") or {})
                for key in ("audio_path", "output_path", "video_path"):
                    rname = str(out_refs.get(f"{key}_remote_name") or "")
                    if rname:
                        pulled = self.pull_artifact(endpoint, rname, expected_sha256=checksums.get(rname, ""))
                        out_refs[key] = str(pulled)
                out_refs["executed_node"] = nid
                out_refs["scheduler_reason"] = sel.get("reason", "")
                return out_refs
            except Exception as exc:
                last_err = exc
                node_obj = self.nodes.get(nid)
                if node_obj is not None:
                    node_obj.health = "offline"
                continue

        if last_err is not None:
            raise StudioError(
                f"Distributed stage '{planned.stage_id}' failed across nodes {sorted(tried_nodes)}: {last_err}",
                error_code="distributed_dispatch_failed",
                stage=planned.stage_id,
                retryable=True,
                status_code=502,
            )
        raise StudioError(
            f"No healthy distributed node available for stage '{planned.stage_id}'",
            error_code="no_healthy_nodes",
            stage=planned.stage_id,
            status_code=503,
        )
