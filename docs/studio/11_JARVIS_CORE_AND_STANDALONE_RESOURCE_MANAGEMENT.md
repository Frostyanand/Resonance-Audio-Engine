# Jarvis Core & Standalone Resource Management

Implemented in `modules/audio-engine/backend/studio/resource_adapter.py`.

## Unified `ResourceManager` Abstraction

Every backend service (`WorkerSupervisor`, `StudioDspService`, `MeetingDiarizationService`, `RealtimeConversationManager`, `TelephonyService`, `MusicAndSfxService`, `DubbingAndLongformService`, `StudioJobManager`) depends exclusively on `ResourceManager` (`create_resource_manager`).

- **`CoreResourceAdapter` (Jarvis Core Online):**
  - Strictly authoritative whenever `jarvis-core.exe` (`127.0.0.1:11440`) responds on `/health`.
  - Acquires priority leases (`/v1/runtime/acquire`), sends periodic heartbeats + RAM/VRAM telemetry (`/v1/runtime/report`), enforces `protected_p0` guards (`busy_with_p0`) for real-time voice and telephony calls, triggers cooperative preemption snapshots (`snap-*`), and restores snapshots on release (`/v1/runtime/restore`).
  - **Safety Invariant (`test_unified_resource_manager_standalone_http_and_never_bypasses_core`):** If Jarvis Core rejects a lease with HTTP `409 Conflict`, `UnifiedResourceManager` propagates the denial rather than falling back locally.
- **`LocalStandaloneResourceManager` (Jarvis Core Offline):**
  - Activates automatically ONLY when Core is unreachable (`core_unavailable`), enabling full standalone Audio Studio usage.
  - Enforces thread-safe host RAM/VRAM caps (`probe_hardware()`), P0 protection, exclusive workload serialization, snapshot eviction/auto-restore, and TTL expiration locally without needing a Core daemon.
  - `/api/v1/resources/leases` and `/api/v1/resources/status` return HTTP `200` with `standalone_mode: true` (`mode: "standalone"`) rather than HTTP `503`.
