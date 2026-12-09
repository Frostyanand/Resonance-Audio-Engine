# Security, Licensing & Troubleshooting

## Security Controls

- **Inter-Node RPC (`distributed.py`):** HMAC-SHA256 signatures (`X-Studio-Node-Signature`), +/-120s timestamp window, single-use nonce replay ledger, and instant node revocation (`POST /api/v1/nodes/{id}/revoke`). **Transport Boundary:** HMAC-SHA256 provides request authentication and integrity only, not payload confidentiality; multi-machine LAN/WAN deployments must use TLS (`https://`) or an encrypted VPN tunnel (same-host multi-process is verified; physical LAN/WAN multi-machine remains `PARTIAL`).
- **Artifact & Path Safety:** Strict path traversal guards on `/api/v1/artifacts/*` and `/api/v1/nodes/artifacts/*`, SHA-256 verification before committing chunked transfers or model downloads, and home-path/token redaction on MCP responses.
- **Database Integrity:** SQLite WAL mode with online backup/restore (`/api/v1/admin/backup`, `/api/v1/admin/restore`) safely excluding locked journal files.

## License Governance

- **VoiceStudio Application:** Licensed under **AGPLv3** — upstream source attribution and modifications are preserved in [UPSTREAM_MODIFICATIONS.md](file:///C:/Vault%201/Frosty%20Coder/Projects/Jarvis-Automation/modules/audio-engine/docs/UPSTREAM_MODIFICATIONS.md).
- **Model Licenses:** Mixed licenses tracked per manifest (`Apache-2.0` for Qwen3-ASR/Kokoro/Silero/GTCRN/ACE-Step/WeSpeaker/Demucs; **non-commercial `CC-BY-NC-4.0`** for `k2-fsa/OmniVoice`; MIT for Whisper). Private personal/local deployment is compliant; commercial redistribution requires excluding or relicensing `CC-BY-NC-4.0` weights and honoring AGPLv3 obligations.

## Known Platform Notes & Troubleshooting

1. **Windows PortAudio Threadpool (`PaErrorCode -9999`):** Inside background HTTP worker threads, Windows WASAPI input streams may fail with `GLE 0x490`. `audio_devices.py` automatically falls back to Windows MME / DirectSound for reliable background mic tests while keeping WASAPI loopback single-threaded via `stream_callback`.
2. **Windows WDDM Per-PID VRAM Telemetry:** NVIDIA driver `621.47` returns `usedGpuMemory = None` per PID via NVML; `worker_host.py` uses device delta tracking + `torch.cuda.max_memory_reserved()` as fallback.
3. **Corporate/System `HTTP_PROXY` Variables:** Clear `HTTP_PROXY`/`HTTPS_PROXY` in shell tests or rely on `trust_env=False` already built into `CoreResourceAdapter`, `WorkerSupervisor`, `DistributedCoordinator`, `cli.py`, and `mcp_server.py`.
4. **Windows Subprocess Stderr Pipes:** Avoid capturing large unconsumed `stderr=subprocess.PIPE` buffers when launching `headless_host` / `uvicorn` children (use log file handles instead to avoid 4 KB OS pipe deadlocks).
