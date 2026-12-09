# Telephony Integration & Compliance Boundary

Implemented in `modules/audio-engine/backend/studio/telephony.py`.

## Safeguards Enforced Locally

1. **Mandatory Approval Gate (`CallBrief` FSM):** Calls cannot transition to active streaming without structured goal/purpose approval (`POST /api/v1/telephony/calls/{call_id}/approve`).
2. **AI Disclosure & Policy Guardrails:** Mandatory AI identity disclosure at call start, strict DNC list enforcement, prompt-injection detection on inbound transcripts, zero unauthorized financial/contractual commitments, and call log redaction.
3. **Consent Policy:** Blocks cloned user voices unless explicitly permitted by call consent scope, defaulting to preset system voices.
4. **Audio Coding:** Supports 8 kHz G.711 u-law / PCM conversions tested via local `loopback_sim`.

## Status & External Prerequisites (`BLOCKED` for Live PSTN)

- **Local Adapter & Loopback Simulation (`COMPLETE`):** State machine, DNC checks, AI disclosure, prompt-injection defense, G.711 codec framing, and local HTTP/MCP call turn lifecycle verified cleanly.
- **Live Outbound Exotel PSTN Calling (`BLOCKED`):** Requires user-supplied Exotel SID/token credentials, provisioned Exophone number, public HTTPS/WSS webhook relay, and Indian TRAI/DoT transactional/promotional telecom compliance registration. No credentials are hardcoded or simulated as live PSTN success.
