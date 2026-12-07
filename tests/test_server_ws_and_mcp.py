from __future__ import annotations

import base64
import json
import subprocess
import time
import unittest
from pathlib import Path

import httpx
import numpy as np
from fastapi.testclient import TestClient

from app.config import get_paths
from app.server import AudioRuntimeContainer, create_app


def _resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    n_out = int(round(len(audio) * (dst_sr / float(src_sr))))
    x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


class TestServerWebSocketAndMcp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = get_paths()
        cls.container = AudioRuntimeContainer(cls.paths)
        cls.container.core.ensure_running()
        cls.app = create_app(cls.container)
        cls.client = TestClient(cls.app)

    def test_http_endpoints_speak_transcribe_async_job_and_ws(self) -> None:
        # 1. Health & capabilities
        r_h = self.client.get("/health")
        self.assertEqual(r_h.status_code, 200)
        self.assertTrue(r_h.json()["ok"])

        r_c = self.client.get("/v1/capabilities")
        self.assertEqual(r_c.status_code, 200)
        self.assertEqual(r_c.json()["selected_profile"], "laptop_6gb")

        # 2. Speak -> returns audio:// artifact
        r_s = self.client.post(
            "/v1/speak",
            json={"text": "Checking web socket pipeline in Jarvis audio server.", "play_now": False},
        )
        self.assertEqual(r_s.status_code, 200)
        art_uri = r_s.json()["artifact_uri"]
        self.assertTrue(art_uri.startswith("audio://artifacts/"))

        # 3. Play (dry_run)
        r_p = self.client.post("/v1/play", json={"audio_uri": art_uri, "dry_run_audio": True})
        self.assertEqual(r_p.status_code, 200)
        self.assertTrue(r_p.json()["playback_id"])

        # 4. Synchronous transcribe & Async Job transcribe
        r_t = self.client.post("/v1/transcribe", json={"audio_uri": art_uri})
        self.assertEqual(r_t.status_code, 200)
        self.assertIn("jarvis", r_t.json()["text"].lower())

        r_aj = self.client.post("/v1/transcribe", json={"audio_uri": art_uri, "async_job": True})
        self.assertEqual(r_aj.status_code, 200)
        jid = r_aj.json()["job"]["job_id"]
        done_job = None
        for _ in range(40):
            rj = self.client.get(f"/v1/jobs/{jid}").json()["job"]
            if rj["status"] in ("completed", "failed", "cancelled"):
                done_job = rj
                break
            time.sleep(0.1)
        self.assertIsNotNone(done_job)
        self.assertEqual(done_job["status"], "completed")
        self.assertIn("jarvis", done_job["result"]["text"].lower())

        # 5. Live WebSocket session flow
        # Invalid token must be rejected
        with self.assertRaises(Exception):
            with self.client.websocket_connect("/ws/sessions/nonexistent?token=bad") as ws_bad:
                ws_bad.receive_json()

        r_ss = self.client.post(
            "/v1/sessions/start",
            json={"mode": "voice_command", "master_mode": "external", "dry_run_audio": True, "warm_models": True},
        )
        self.assertEqual(r_ss.status_code, 200)
        sid = r_ss.json()["session_id"]
        tok = r_ss.json()["token"]

        # Synthesize 16k audio array to stream in WS chunks
        tts_arr = self.container.tts.synthesize_array("Open portable workspace.", model_id="kokoro-int8-en")
        pcm_16k = np.concatenate(
            [
                np.zeros(3200, dtype=np.float32),
                _resample_linear(tts_arr.samples, tts_arr.sample_rate, 16000),
                np.zeros(9600, dtype=np.float32),
            ]
        )

        with self.client.websocket_connect(f"/ws/sessions/{sid}?token={tok}") as ws:
            ready = ws.receive_json()
            self.assertEqual(ready["type"], "session.ready")

            # Stream 2048-sample PCM16 frames
            pcm16_all = (np.clip(pcm_16k, -1.0, 1.0) * 32767.0).astype("<i2")
            transcripts = []
            for i in range(0, len(pcm16_all), 2048):
                chunk = pcm16_all[i : i + 2048].tobytes()
                ws.send_json(
                    {
                        "type": "audio.input.chunk",
                        "sample_rate": 16000,
                        "payload_b64": base64.b64encode(chunk).decode("ascii"),
                    }
                )
            ws.send_json({"type": "audio.input.end"})

            # Interrupt test inside WS
            ws.send_json({"type": "playback.interrupt"})
            ws.send_json({"type": "session.close"})

            got_stopped = False
            # Drain messages until session.closed
            while True:
                msg = ws.receive_json()
                if msg["type"] == "transcript.final":
                    transcripts.append(msg["transcript"])
                elif msg["type"] == "playback.stopped":
                    got_stopped = True
                elif msg["type"] == "session.closed":
                    break

            self.assertTrue(transcripts, "Expected transcript.final from WS session")
            self.assertIn("workspace", transcripts[0].lower())
            self.assertTrue(got_stopped)

    def test_live_mcp_stdio_and_bat_lifecycle(self) -> None:
        mod_root = self.paths.module_root
        start_bat = mod_root / "START.bat"
        stop_bat = mod_root / "STOP.bat"
        mcp_bat = mod_root / "MCP_SERVER.bat"

        try:
            # Start live HTTP/WS server via START.bat (write stdout/stderr to files so detached daemon never holds pipe open)
            log_out = self.paths.logs_dir / "test_start_bat.out.log"
            log_err = self.paths.logs_dir / "test_start_bat.err.log"
            with open(log_out, "w", encoding="utf-8") as fout, open(log_err, "w", encoding="utf-8") as ferr:
                sp = subprocess.run(
                    ["cmd.exe", "/c", str(start_bat)],
                    cwd=str(mod_root),
                    stdin=subprocess.DEVNULL,
                    stdout=fout,
                    stderr=ferr,
                    timeout=60,
                )
            self.assertEqual(sp.returncode, 0, f"START.bat failed: {log_out.read_text()} / {log_err.read_text()}")

            # Exercise MCP_SERVER.bat over stdio JSON-RPC 2.0
            rpc_messages = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "ping"},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
                {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "audio.capabilities", "arguments": {}}},
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "audio.speak", "arguments": {"text": "MCP tool verification is green.", "play_now": False}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {
                        "name": "audio.session_start",
                        "arguments": {"mode": "voice_command", "dry_run_audio": True, "warm_models": True},
                    },
                },
            ]
            stdin_payload = "\n".join(json.dumps(m) for m in rpc_messages) + "\n"
            proc = subprocess.run(
                ["cmd.exe", "/c", str(mcp_bat)],
                cwd=str(mod_root),
                input=stdin_payload,
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertEqual(proc.returncode, 0, f"MCP_SERVER.bat failed: {proc.stderr}")

            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            responses = {json.loads(ln)["id"]: json.loads(ln) for ln in lines}
            self.assertEqual(responses[1]["result"]["serverInfo"]["name"], "jarvis-audio-engine")
            self.assertEqual(responses[2]["result"], {})
            tool_names = [t["name"] for t in responses[3]["result"]["tools"]]
            self.assertIn("audio.transcribe", tool_names)
            self.assertIn("audio.speak", tool_names)
            self.assertFalse(responses[4]["result"]["isError"], responses[4])
            self.assertFalse(responses[5]["result"]["isError"], responses[5])
            speak_data = responses[5]["result"]["structuredContent"]
            self.assertTrue(speak_data["artifact_uri"].startswith("audio://artifacts/"))
            sess_data = responses[6]["result"]["structuredContent"]
            sid = sess_data["session_id"]

            # Follow-up MCP call: transcribe the artifact & stop the session
            rpc2 = [
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {"name": "audio.transcribe", "arguments": {"audio_uri": speak_data["artifact_uri"]}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "tools/call",
                    "params": {"name": "audio.session_stop", "arguments": {"session_id": sid}},
                },
            ]
            proc2 = subprocess.run(
                ["cmd.exe", "/c", str(mcp_bat)],
                cwd=str(mod_root),
                input="\n".join(json.dumps(m) for m in rpc2) + "\n",
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc2.returncode, 0)
            resp2 = {json.loads(ln)["id"]: json.loads(ln) for ln in proc2.stdout.splitlines() if ln.strip()}
            self.assertIn("green", resp2[7]["result"]["structuredContent"]["text"].lower())
            self.assertTrue(resp2[8]["result"]["structuredContent"]["ok"])
        finally:
            st = subprocess.run(["cmd.exe", "/c", str(stop_bat)], cwd=str(mod_root), capture_output=True, text=True, timeout=30)
            self.assertEqual(st.returncode, 0, f"STOP.bat failed: {st.stdout}\n{st.stderr}")

        # Verify audio server is down and zero audio leases remain on Core
        with self.assertRaises(Exception):
            httpx.get("http://127.0.0.1:11460/health", timeout=1.0, trust_env=False)
        h_core = httpx.get("http://127.0.0.1:11440/v1/leases", timeout=2.0, trust_env=False).json()
        audio_leases = [l for l in (h_core.get("leases") or []) if str(l.get("module", "")).startswith("audio")]
        self.assertEqual(audio_leases, [])


if __name__ == "__main__":
    unittest.main()
