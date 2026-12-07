from __future__ import annotations

import argparse
import asyncio
import base64
import json
import queue
import sys
import threading
from typing import Any

import httpx
import numpy as np
import sounddevice as sd
import websockets

from .mcp_server import AudioServerClient


async def run_ptt_session(voice_id: str = "", master_model: str = "qwen3.5:9b") -> int:
    srv = AudioServerClient()
    print("[PTT] Ensuring Jarvis Audio Engine server is online...", flush=True)
    srv.ensure_server()

    async with httpx.AsyncClient(trust_env=False, timeout=120.0) as http:
        r = await http.post(
            f"{srv.base_url}/v1/sessions/start",
            json={
                "mode": "conversation",
                "voice_id": voice_id,
                "master_mode": "ollama",
                "master_model": master_model,
                "dry_run_audio": True,
                "warm_models": True,
            },
        )
        r.raise_for_status()
        sess = r.json()

    ws_url = sess["ws_url"]
    session_id = sess["session_id"]
    print(
        f"[PTT] Session ready ({session_id}, profile={sess.get('profile')}, voice={sess.get('voice_id')}).\n"
        "[PTT] Press ENTER to start speaking, ENTER again to send, or type 'q' + ENTER to quit.\n",
        flush=True,
    )

    async with websockets.connect(ws_url, max_size=2 * 1024 * 1024) as ws:
        ready = json.loads(await ws.recv())
        print(f"[WS] {ready.get('type')} -> voice={ready.get('voice_id')}", flush=True)

        loop = asyncio.get_running_loop()
        stop_flag = False

        async def _recv_until_done() -> None:
            while True:
                msg = json.loads(await ws.recv())
                mtype = msg.get("type", "")
                if mtype == "transcript.final":
                    print(f"\n[You] {msg.get('transcript', '')} ({msg.get('asr_latency_ms')} ms)", flush=True)
                elif mtype == "assistant.response.started":
                    print(f"[Jarvis] {msg.get('text', '')}", flush=True)
                elif mtype == "assistant.audio.chunk":
                    pcm_bytes = base64.b64decode(msg.get("payload_b64", ""))
                    sr = int(msg.get("sample_rate", 24000))
                    audio = np.frombuffer(pcm_bytes, dtype=np.float32)
                    await asyncio.to_thread(sd.play, audio, sr, blocking=True)
                elif mtype == "assistant.response.completed":
                    break
                elif mtype == "playback.stopped":
                    await asyncio.to_thread(sd.stop)
                elif mtype == "session.error":
                    print(f"[Error] {msg.get('error')}", file=sys.stderr, flush=True)
                    break

        while not stop_flag:
            cmd = await asyncio.to_thread(input, "\n[Press ENTER to talk | 'q' to quit] > ")
            if cmd.strip().lower() in {"q", "quit", "exit"}:
                stop_flag = True
                break

            q: queue.Queue[bytes] = queue.Queue()
            rec_done = threading.Event()

            def _cb(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
                if not rec_done.is_set():
                    pcm16 = (np.clip(indata[:, 0], -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                    q.put(pcm16)

            print("[Mic] Listening... Press ENTER to finish turn.", flush=True)
            with sd.InputStream(samplerate=16000, channels=1, dtype="float32", blocksize=512, callback=_cb):
                waiter = asyncio.create_task(asyncio.to_thread(input, ""))
                while not waiter.done():
                    while not q.empty():
                        chunk = q.get_nowait()
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "audio.input.chunk",
                                    "sample_rate": 16000,
                                    "payload_b64": base64.b64encode(chunk).decode("ascii"),
                                }
                            )
                        )
                    await asyncio.sleep(0.03)
                rec_done.set()
                while not q.empty():
                    chunk = q.get_nowait()
                    await ws.send(
                        json.dumps(
                            {
                                "type": "audio.input.chunk",
                                "sample_rate": 16000,
                                "payload_b64": base64.b64encode(chunk).decode("ascii"),
                            }
                        )
                    )

            await ws.send(json.dumps({"type": "audio.input.end"}))
            await _recv_until_done()

        await ws.send(json.dumps({"type": "session.close"}))
        try:
            _ = await asyncio.wait_for(ws.recv(), timeout=3.0)
        except Exception:
            pass
    print("[PTT] Session closed cleanly.", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Jarvis Audio Engine Push-to-Talk Client")
    parser.add_argument("--voice", default="", help="Optional TTS voice id")
    parser.add_argument("--model", default="qwen3.5:9b", help="Local Ollama master model")
    args = parser.parse_args()
    return asyncio.run(run_ptt_session(voice_id=args.voice, master_model=args.model))


if __name__ == "__main__":
    raise SystemExit(main())
