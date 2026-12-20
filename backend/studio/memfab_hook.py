"""Optional fire-and-forget Memory Fabric hook for live voice conversations (audio-engine).

Reads the `audio-engine` bearer token from `workspaces/memory-fabric/clients/audio-engine.token`
(or `MEMFAB_TOKEN_FILE` / `MEMFAB_TOKEN`). Completely silent no-op if the token is missing,
`MEMFAB_OFF=1` is set, or Memory Fabric (`127.0.0.1:11442`) is unreachable.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import urllib.request
from pathlib import Path
from typing import Any

_DEFAULT_URL = "http://127.0.0.1:11442"
_lock = threading.Lock()
_inited = False
_enabled = False
_base = _DEFAULT_URL
_token = ""
_streams: dict[str, str] = {}
_q: queue.Queue[tuple[str, list[dict[str, Any]]]] = queue.Queue(maxsize=200)


def _find_token_file() -> Path | None:
    env = os.environ.get("MEMFAB_TOKEN_FILE")
    if env:
        p = Path(env)
        return p if p.is_file() else None
    cur = Path(__file__).resolve()
    for parent in cur.parents:
        cand = parent / "workspaces" / "memory-fabric" / "clients" / "audio-engine.token"
        if cand.is_file():
            return cand
    return None


def _post(path: str, body: dict[str, Any], timeout: float = 3.0) -> dict[str, Any] | None:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{_base}{path}",
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {_token}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _worker() -> None:
    while True:
        session_id, events = _q.get()
        try:
            sid = _streams.get(session_id)
            if not sid:
                res = _post(
                    "/v1/streams",
                    {
                        "namespace": "master",
                        "kind": "voice",
                        "external_ref": f"audio-voice:{session_id}",
                    },
                )
                if res and res.get("stream_id"):
                    sid = str(res["stream_id"])
                    _streams[session_id] = sid
            if not sid:
                continue
            for ev in events:
                ev["stream_id"] = sid
            _post("/v1/events", {"events": events})
        except Exception:
            pass


def _init() -> None:
    global _inited, _enabled, _base, _token
    _inited = True
    if os.environ.get("MEMFAB_OFF") == "1":
        return
    if os.environ.get("MEMFAB_ENABLED", "").strip().lower() in ("0", "false", "no", "off"):
        return
    url = os.environ.get("MEMFAB_URL")
    if url:
        _base = url.rstrip("/")
    tok = os.environ.get("MEMFAB_TOKEN", "").strip()
    if not tok:
        tf = _find_token_file()
        if tf is not None:
            try:
                tok = tf.read_text(encoding="utf-8").strip()
            except Exception:
                return
    if not tok:
        return
    _token = tok
    _enabled = True
    threading.Thread(target=_worker, name="audio-memfab", daemon=True).start()


def log_voice_turn(session_id: str, user_text: str | None, assistant_text: str | None, turn_idx: int | None = None) -> None:
    """Queue a completed live-voice turn (`voice_user` / `voice_assistant`) for async logging."""
    try:
        with _lock:
            if not _inited:
                _init()
            if not _enabled:
                return
        events: list[dict[str, Any]] = []
        suffix = f":{turn_idx}" if turn_idx is not None else ""
        if user_text and user_text.strip():
            events.append({
                "role": "voice_user",
                "kind": "message",
                "content": user_text.strip(),
                "idem_key": f"audio:{session_id}{suffix}:u",
            })
        if assistant_text and assistant_text.strip():
            events.append({
                "role": "voice_assistant",
                "kind": "message",
                "content": assistant_text.strip(),
                "idem_key": f"audio:{session_id}{suffix}:a",
            })
        if not events:
            return
        try:
            _q.put_nowait((session_id, events))
        except queue.Full:
            pass
    except Exception:
        pass
