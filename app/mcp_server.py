from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from .config import get_audio_server_port, get_paths


MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "jarvis-audio-engine", "version": "0.1.0"}


TOOLS: list[dict[str, Any]] = [
    {
        "name": "audio.capabilities",
        "description": "Inspect active audio hardware profile, installed ASR/TTS/VAD models, voices, and Jarvis Core status.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "audio.session_start",
        "description": "Start a live bidirectional voice session, acquiring a P0 Jarvis Core lease and returning a local authenticated WebSocket URL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["voice_command", "conversation"], "default": "voice_command"},
                "voice_id": {"type": "string", "default": ""},
                "master_mode": {"type": "string", "enum": ["external", "ollama"], "default": "external"},
                "master_model": {"type": "string", "default": "qwen3.5:9b"},
                "dry_run_audio": {"type": "boolean", "default": False},
                "warm_models": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "audio.session_stop",
        "description": "Stop an active live voice session and release its Jarvis Core lease.",
        "inputSchema": {
            "type": "object",
            "properties": {"session_id": {"type": "string"}},
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "audio.transcribe",
        "description": "Transcribe an audio:// URI or local audio file path using the configured local ASR engine.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "audio_uri": {"type": "string", "default": ""},
                "file_path": {"type": "string", "default": ""},
                "model": {"type": "string"},
                "hotwords": {"type": "string", "default": ""},
                "language": {"type": "string", "default": "en"},
                "async_job": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "audio.speak",
        "description": "Synthesize speech to an audio:// artifact using optional prosody / delivery_plan and optionally play it aloud or stream into an active session.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "default": ""},
                "model": {"type": "string"},
                "voice_id": {"type": "string", "default": ""},
                "speed": {"type": "number", "default": 1.0},
                "lang": {"type": "string", "default": "en-us"},
                "emotion": {"type": "string", "default": "auto"},
                "intensity": {"type": "number", "default": 0.35},
                "pause_ms": {"type": "integer"},
                "delivery_plan": {"type": "object"},
                "context": {"type": "string", "default": "conversation"},
                "allow_fallback": {"type": "boolean", "default": True},
                "play_now": {"type": "boolean", "default": False},
                "session_id": {"type": "string", "default": ""},
                "dry_run_audio": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "audio.voice_profiles_list",
        "description": "List all active managed voice presets, consented cloned voice profiles, and backend expressive readiness.",
        "inputSchema": {
            "type": "object",
            "properties": {"include_deleted": {"type": "boolean", "default": False}},
            "additionalProperties": False,
        },
    },
    {
        "name": "audio.voice_profile_register",
        "description": "Register a consented reference voice cloning profile with mandatory owner, permission_source, consent_scope, and explicit_consent=True.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "display_name": {"type": "string"},
                "owner": {"type": "string"},
                "permission_source": {"type": "string"},
                "consent_scope": {"type": "string", "enum": ["personal_output", "narration", "demo", "accessibility"], "default": "personal_output"},
                "explicit_consent": {"type": "boolean"},
                "reference_audio": {"type": "string"},
                "reference_transcript": {"type": "string", "default": ""},
                "language": {"type": "string", "default": "en-US"},
                "backend_model": {"type": "string", "default": ""},
                "retention_policy": {"type": "string", "default": "user_managed"},
                "voice_id": {"type": "string", "default": ""},
                "fallback_voice_id": {"type": "string", "default": "jarvis_warm_en"},
            },
            "required": ["display_name", "owner", "permission_source", "explicit_consent", "reference_audio"],
            "additionalProperties": False,
        },
    },
    {
        "name": "audio.voice_profile_delete",
        "description": "Delete a custom/cloned voice profile, purging reference audio files and invalidating cached synthesized outputs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "voice_id": {"type": "string"},
                "purge_files": {"type": "boolean", "default": True},
            },
            "required": ["voice_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "audio.call_prepare",
        "description": "Validate an outbound Call Brief Contract, recipient E.164 format, opt-out list, approved synthetic voice, and telephony readiness without dialing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "brief": {"type": "object"},
                "provider": {"type": "string", "enum": ["loopback_sim", "exotel"], "default": "loopback_sim"},
                "use_llm": {"type": "boolean", "default": False},
                "llm_model": {"type": "string", "default": "qwen3.5:9b"},
            },
            "required": ["brief"],
            "additionalProperties": False,
        },
    },
    {
        "name": "audio.call_start",
        "description": "Start an explicitly user-approved outbound call, acquiring P0 Core lease and initiating media stream.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "call_id": {"type": "string"},
                "approved": {"type": "boolean"},
                "approval_token": {"type": "string"},
                "warm_models": {"type": "boolean", "default": True},
            },
            "required": ["call_id", "approved", "approval_token"],
            "additionalProperties": False,
        },
    },
    {
        "name": "audio.call_status",
        "description": "Query active or finalized call state, disclosure status, and turn/note counts.",
        "inputSchema": {
            "type": "object",
            "properties": {"call_id": {"type": "string"}},
            "required": ["call_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "audio.call_hangup",
        "description": "Idempotently hang up an outbound call, finalize transcript/notes, and release P0 lease.",
        "inputSchema": {
            "type": "object",
            "properties": {"call_id": {"type": "string"}},
            "required": ["call_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "audio.call_result",
        "description": "Retrieve finalized call outcome, transcript audio:// URI, notes, opt-out flag, and permitted recording URI.",
        "inputSchema": {
            "type": "object",
            "properties": {"call_id": {"type": "string"}},
            "required": ["call_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "audio.play",
        "description": "Play an existing audio:// artifact or local audio file through local speakers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "audio_uri": {"type": "string"},
                "dry_run_audio": {"type": "boolean", "default": False},
            },
            "required": ["audio_uri"],
            "additionalProperties": False,
        },
    },
    {
        "name": "audio.stop_playback",
        "description": "Immediately interrupt playback on a live session or standalone speaker queue and return truncated heard/unheard text.",
        "inputSchema": {
            "type": "object",
            "properties": {"session_id": {"type": "string", "default": ""}},
            "additionalProperties": False,
        },
    },
    {
        "name": "audio.job_status",
        "description": "Fetch status and progress of an asynchronous audio job.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "audio.cancel_job",
        "description": "Request cancellation of an asynchronous audio job.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "audio.meeting_transcribe",
        "description": "Submit a long-form or multi-speaker recording (WAV/FLAC/OGG/MP3) for asynchronous transcription and diarization (returns job_id, then inspect transcript URIs via audio.job_status).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "audio_uri": {"type": "string", "default": ""},
                "file_path": {"type": "string", "default": ""},
                "language": {"type": "string", "default": "en"},
                "channel_mode": {"type": "string", "enum": ["auto", "separate_channels", "mix_mono"], "default": "auto"},
                "asr_model": {"type": "string"},
                "exclusive_gpu": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "audio.music_generate",
        "description": "Submit a structured music, instrumental, or UI sound-effect brief (mode='song'|'instrumental'|'sfx'). Requests P0-safe exclusive GPU resources when using ACE-Step 1.5 and returns an async job_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "brief": {"type": "object"},
                "allow_fallback": {"type": "boolean", "default": True},
                "require_core_lease": {"type": "boolean"},
            },
            "required": ["brief"],
            "additionalProperties": False,
        },
    },
]


class AudioServerClient:
    def __init__(self, base_url: str | None = None) -> None:
        port = get_audio_server_port()
        self.base_url = (base_url or f"http://127.0.0.1:{port}").rstrip("/")
        self.paths = get_paths()

    def is_healthy(self) -> bool:
        try:
            with httpx.Client(trust_env=False, timeout=2.0) as client:
                r = client.get(f"{self.base_url}/health")
                return r.status_code == 200 and bool(r.json().get("ok"))
        except Exception:
            return False

    def ensure_server(self, timeout_sec: float = 25.0) -> None:
        if self.is_healthy():
            return

        self.paths.logs_dir.mkdir(parents=True, exist_ok=True)
        stdout_log = open(self.paths.logs_dir / "audio_server.stdout.log", "a", encoding="utf-8")
        stderr_log = open(self.paths.logs_dir / "audio_server.stderr.log", "a", encoding="utf-8")

        py_exe = self.paths.module_root / ".venv-speech" / "Scripts" / "python.exe"
        if not py_exe.is_file():
            py_exe = Path(sys.executable)  # pragma: no cover

        flags = 0
        if os.name == "nt":
            flags = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200
            )

        subprocess.Popen(
            [str(py_exe), "-m", "app.server"],
            cwd=str(self.paths.module_root),
            stdin=subprocess.DEVNULL,
            stdout=stdout_log,
            stderr=stderr_log,
            creationflags=flags,
            close_fds=True,
        )

        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            if self.is_healthy():
                return
            time.sleep(0.25)
        raise RuntimeError(f"Audio engine HTTP server failed to become healthy on {self.base_url} within {timeout_sec}s")

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.ensure_server()
        args = arguments or {}
        with httpx.Client(trust_env=False, timeout=120.0) as client:
            if name == "audio.capabilities":
                r = client.get(f"{self.base_url}/v1/capabilities")
            elif name == "audio.session_start":
                r = client.post(f"{self.base_url}/v1/sessions/start", json=args)
            elif name == "audio.session_stop":
                sid = args["session_id"]
                r = client.post(f"{self.base_url}/v1/sessions/{sid}/stop")
            elif name == "audio.transcribe":
                r = client.post(f"{self.base_url}/v1/transcribe", json=args)
            elif name == "audio.speak":
                r = client.post(f"{self.base_url}/v1/speak", json=args)
            elif name == "audio.play":
                r = client.post(f"{self.base_url}/v1/play", json=args)
            elif name == "audio.stop_playback":
                r = client.post(f"{self.base_url}/v1/playback/stop", json=args)
            elif name == "audio.job_status":
                jid = args["job_id"]
                r = client.get(f"{self.base_url}/v1/jobs/{jid}")
            elif name == "audio.cancel_job":
                jid = args["job_id"]
                r = client.post(f"{self.base_url}/v1/jobs/{jid}/cancel")
            elif name == "audio.meeting_transcribe":
                r = client.post(f"{self.base_url}/v1/meetings/transcribe", json=args)
            elif name == "audio.voice_profiles_list":
                inc = bool(args.get("include_deleted", False))
                r = client.get(f"{self.base_url}/v1/voices", params={"include_deleted": str(inc).lower()})
            elif name == "audio.voice_profile_register":
                r = client.post(f"{self.base_url}/v1/voices/register", json=args)
            elif name == "audio.voice_profile_delete":
                vid = args["voice_id"]
                purge = bool(args.get("purge_files", True))
                r = client.delete(f"{self.base_url}/v1/voices/{vid}", params={"purge_files": str(purge).lower()})
            elif name == "audio.call_prepare":
                r = client.post(f"{self.base_url}/v1/calls/prepare", json=args)
            elif name == "audio.call_start":
                cid = args["call_id"]
                body = {k: v for k, v in args.items() if k != "call_id"}
                r = client.post(f"{self.base_url}/v1/calls/{cid}/start", json=body)
            elif name == "audio.call_status":
                cid = args["call_id"]
                r = client.get(f"{self.base_url}/v1/calls/{cid}")
            elif name == "audio.call_hangup":
                cid = args["call_id"]
                r = client.post(f"{self.base_url}/v1/calls/{cid}/hangup")
            elif name == "audio.call_result":
                cid = args["call_id"]
                r = client.get(f"{self.base_url}/v1/calls/{cid}/result")
            elif name == "audio.music_generate":
                r = client.post(f"{self.base_url}/v1/music/generate", json=args)
            else:
                raise KeyError(f"Unknown tool: {name}")

        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text}")
        return r.json()


def _write_json_line(obj: dict[str, Any]) -> None:
    payload = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
    sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()


def handle_rpc_request(req: dict[str, Any], client: AudioServerClient) -> dict[str, Any] | None:
    method = req.get("method", "")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "notifications/initialized" or req_id is None and method.startswith("notifications/"):
        return None

    try:
        if method == "initialize":
            result = {
                "protocolVersion": params.get("protocolVersion") or MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            try:
                data = client.call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}],
                        "structuredContent": data,
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": str(exc)}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    except Exception as exc:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32000, "message": str(exc)},
        }


def main() -> int:
    client = AudioServerClient()
    while True:
        raw = sys.stdin.buffer.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _write_json_line({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}})
            continue
        resp = handle_rpc_request(req, client)
        if resp is not None:
            _write_json_line(resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
