# Distributed Multi-Node Execution Architecture

Implemented in `modules/audio-engine/backend/studio/distributed.py` and wired into `PipelineEngine.remote_executor` and `/api/v1/nodes/*`.

## Architecture Overview

1. **Transport-Independent Contracts (`REMOTE_PROTOCOL_VERSION = "1.0.0"`):**
   - `NodeIdentity` and `NodeCapabilityAdvertisement` describe OS, architecture, CPU cores, free/total RAM, GPU VRAM, installed models, supported capabilities/backends, queue depth, estimated RTT, bandwidth, and health (`online` / `degraded` / `offline` / `revoked`).
   - `RemoteStageRequestV1` and `RemoteStageResultV1` decouple job specs and output/checksum payloads from transport (initial implementation uses signed HTTPS/HTTP REST + chunked transfer).
2. **Security (`NodeAuthSigner` & Transport Encryption Boundary):**
   - All `/api/v1/remote/execute`, `/api/v1/nodes/artifacts/chunk`, and `/api/v1/nodes/artifacts/{name}` RPCs require `X-Studio-Node-Timestamp`, `X-Studio-Node-Nonce`, and `X-Studio-Node-Signature` computed via HMAC-SHA256 over `METHOD\nPATH\nBODY_SHA256\nTIMESTAMP\nNONCE`.
   - Enforces a +/-120s clock-skew window, rejects replayed nonces (`401 replay_detected`), and blocks revoked nodes (`403 node_revoked`).
   - **HMAC is authentication/integrity, NOT encryption:** On untrusted LAN or WAN networks, remote node URLs must terminate TLS (`https://`) or traverse an encrypted VPN/mesh (e.g. WireGuard). Plain `http://` is permitted only on localhost or isolated loopback/VPN interfaces.

## Validation Scope & Status

- **Same-Host Multi-Process Execution:** **VERIFIED** (multi-worker signing, replay rejection, revocation, chunked artifact checksum verification, idempotency, and mid-stage node failover tested locally across separate processes).
- **LAN Multi-Machine Execution:** **PARTIAL** (protocol and TLS/VPN boundary documented; not yet executed across separate physical LAN hosts).
- **WAN Multi-Machine Execution:** **PARTIAL** (transport-independent contract and signed failover implemented; physical cross-WAN validation remains unexecuted without remote hardware).
3. **Cost-Aware Node Scheduling (`NodeScheduler`):**
   - Evaluates online eligible nodes by combining RTT latency, estimated artifact transfer time (`input_bytes / bandwidth`), current queue/active job penalties, model residency bonus, and GPU VRAM availability.
4. **Verified Chunked Artifact Sync, Idempotency & Failover:**
   - Transfers stage inputs and outputs with per-chunk and whole-file SHA-256 verification before committing stage outputs (`checksum_mismatch` aborts corrupt transfers).
   - Worker execution tracks `idempotency_key` to prevent duplicate side effects on retries.
   - If an assigned worker disconnects mid-stage, `DistributedCoordinator.dispatch_planned_stage` marks the unreachable node `offline` and automatically fails over to another healthy node supporting the stage's capability.
