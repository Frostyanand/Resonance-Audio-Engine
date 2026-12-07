from __future__ import annotations

import json
import subprocess
import time
import unittest

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.config import get_paths
from app.server import AudioRuntimeContainer, create_app


class TestPhase5MusicAndSfx(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = get_paths()
        cls.container = AudioRuntimeContainer(cls.paths)
        cls.container.core.ensure_running()
        cls.client = TestClient(create_app(cls.container))

    def _poll_job(self, job_id: str, timeout_s: float = 30.0) -> dict:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            r = self.client.get(f"/v1/jobs/{job_id}")
            self.assertEqual(r.status_code, 200)
            job = r.json()["job"]
            if job["status"] in {"completed", "failed", "cancelled", "needs_user_action"}:
                return job
            time.sleep(0.1)
        self.fail(f"Music job {job_id} timed out")

    def test_composition_brief_validation_and_impersonation_guard(self) -> None:
        # Missing prompt rejected
        self.assertEqual(
            self.client.post("/v1/music/generate", json={"brief": {"mode": "instrumental", "prompt": ""}}).status_code,
            400,
        )
        # Invalid duration rejected
        self.assertEqual(
            self.client.post(
                "/v1/music/generate",
                json={"brief": {"mode": "song", "prompt": "Upbeat techno", "duration_seconds": 999}},
            ).status_code,
            400,
        )
        # Invalid tempo rejected
        self.assertEqual(
            self.client.post(
                "/v1/music/generate",
                json={"brief": {"mode": "instrumental", "prompt": "Calm ambient", "tempo_bpm": 15}},
            ).status_code,
            400,
        )
        # Copyrighted artist voice imitation rejected (403)
        self.assertEqual(
            self.client.post(
                "/v1/music/generate",
                json={"brief": {"mode": "song", "prompt": "Sound just like a famous singer in pop style."}},
            ).status_code,
            403,
        )

    def test_ui_sfx_generation_postprocess_and_cache(self) -> None:
        brief = {
            "mode": "sfx",
            "sfx_spec": {"event": "success", "unobtrusive": True},
            "duration_seconds": 0.55,
            "output_format": "wav",
        }
        r1 = self.client.post("/v1/music/generate", json={"brief": brief})
        self.assertEqual(r1.status_code, 200)
        j1 = self._poll_job(r1.json()["job"]["job_id"])
        self.assertEqual(j1["status"], "completed", j1.get("error"))
        res1 = j1["result"]
        self.assertEqual(res1["model_id"], "ui-sfx-synth")
        self.assertFalse(res1["clipping_detected"])
        self.assertTrue(res1["raw_uri"].startswith("audio://jobs/"))
        self.assertTrue(res1["master_uri"].startswith("audio://jobs/"))
        self.assertTrue(res1["metadata_uri"].startswith("audio://jobs/"))

        master_path = self.container.storage.resolve_uri_to_path(res1["master_uri"])
        arr, sr = sf.read(str(master_path), dtype="float32")
        self.assertEqual(sr, 44100)
        self.assertEqual(arr.ndim, 2)
        self.assertLessEqual(float(np.max(np.abs(arr))), 0.92)

        # Second identical SFX reuses cached deliverable smoothly
        r2 = self.client.post("/v1/music/generate", json={"brief": brief})
        j2 = self._poll_job(r2.json()["job"]["job_id"])
        self.assertEqual(j2["status"], "completed")

    def test_p0_conflict_and_exclusive_music_eviction_cycle(self) -> None:
        brief = {
            "mode": "instrumental",
            "prompt": "Uplifting ambient electronic tech demo background theme",
            "mood": ["hopeful", "uplifting"],
            "genre": ["electronic", "ambient"],
            "duration_seconds": 4.0,
            "tempo_bpm": 116,
            "output_format": "wav",
            "quality_profile": "local_music_exclusive",
        }

        # 1. While P0 live voice session is active, exclusive music MUST NOT preempt P0 -> needs_user_action
        sess = self.container.sessions.start_session(
            mode="voice_command",
            master_mode="external",
            dry_run_audio=True,
            warm_models=False,
        )
        try:
            r_blk = self.client.post("/v1/music/generate", json={"brief": brief, "require_core_lease": True})
            self.assertEqual(r_blk.status_code, 200)
            j_blk = self._poll_job(r_blk.json()["job"]["job_id"])
            self.assertEqual(j_blk["status"], "needs_user_action")
            self.assertIn("busy_with_p0", j_blk.get("error", ""))
        finally:
            self.container.sessions.stop_session(sess.session_id)

        # 2. Lower-priority normal worker gets evicted when exclusive music acquires slot, then released cleanly
        low_lease = self.container.core.acquire(
            module="dummy-low-prio",
            engine="gpu-slot",
            model="dummy",
            domain="audio",
            priority=40,
            vram_est_mb=500,
        )
        low_id = low_lease["lease_id"]

        r_ok = self.client.post(
            "/v1/music/generate",
            json={"brief": brief, "allow_fallback": True, "require_core_lease": True},
        )
        self.assertEqual(r_ok.status_code, 200)
        j_ok = self._poll_job(r_ok.json()["job"]["job_id"])
        self.assertEqual(j_ok["status"], "completed", j_ok.get("error"))
        res_ok = j_ok["result"]
        self.assertEqual(res_ok["duration_s"], 4.0)
        self.assertFalse(res_ok["clipping_detected"])
        self.assertTrue(self.container.storage.resolve_uri_to_path(res_ok["raw_uri"]).is_file())
        self.assertTrue(self.container.storage.resolve_uri_to_path(res_ok["master_uri"]).is_file())
        meta = json.loads(self.container.storage.resolve_uri_to_path(res_ok["metadata_uri"]).read_text(encoding="utf-8"))
        self.assertEqual(meta["brief"]["tempo_bpm"], 116)

        # Confirm dummy low-priority lease was evicted AND exclusive music lease was released afterward!
        remaining_ids = [l.get("lease_id") for l in self.container.core.leases()]
        self.assertNotIn(low_id, remaining_ids)
        mus_leases = [l for l in self.container.core.leases() if l.get("module") == "audio-music-exclusive"]
        self.assertEqual(mus_leases, [])

        # 3. Strict allow_fallback=False fails clearly when ACE-Step 1.5 weights aren't installed
        r_strict = self.client.post(
            "/v1/music/generate",
            json={"brief": brief, "allow_fallback": False, "require_core_lease": False},
        )
        j_strict = self._poll_job(r_strict.json()["job"]["job_id"])
        self.assertEqual(j_strict["status"], "failed")
        self.assertIn("ACE-Step 1.5", j_strict.get("error", ""))

    def test_mcp_music_generate_end_to_end(self) -> None:
        mod_root = self.paths.module_root
        start_bat = mod_root / "START.bat"
        stop_bat = mod_root / "STOP.bat"
        mcp_bat = mod_root / "MCP_SERVER.bat"
        try:
            log_out = self.paths.logs_dir / "test_p5_start.out.log"
            log_err = self.paths.logs_dir / "test_p5_start.err.log"
            with open(log_out, "w", encoding="utf-8") as fout, open(log_err, "w", encoding="utf-8") as ferr:
                sp = subprocess.run(
                    ["cmd.exe", "/c", str(start_bat)],
                    cwd=str(mod_root),
                    stdin=subprocess.DEVNULL,
                    stdout=fout,
                    stderr=ferr,
                    timeout=60,
                )
            self.assertEqual(sp.returncode, 0)

            rpc = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "audio.music_generate",
                        "arguments": {
                            "brief": {
                                "mode": "instrumental",
                                "prompt": "Clean gentle acoustic synth pulse for software demo",
                                "duration_seconds": 3.0,
                                "output_format": "ogg",
                            },
                            "allow_fallback": True,
                            "require_core_lease": False,
                        },
                    },
                },
            ]
            p1 = subprocess.run(
                ["cmd.exe", "/c", str(mcp_bat)],
                cwd=str(mod_root),
                input="\n".join(json.dumps(m) for m in rpc) + "\n",
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(p1.returncode, 0, p1.stderr)
            r1 = {json.loads(ln)["id"]: json.loads(ln) for ln in p1.stdout.splitlines() if ln.strip()}
            t_names = [t["name"] for t in r1[2]["result"]["tools"]]
            self.assertIn("audio.music_generate", t_names)
            self.assertFalse(r1[3]["result"]["isError"], r1[3])
            jid = r1[3]["result"]["structuredContent"]["job"]["job_id"]

            done_job = None
            for _ in range(30):
                p_st = subprocess.run(
                    ["cmd.exe", "/c", str(mcp_bat)],
                    cwd=str(mod_root),
                    input=json.dumps(
                        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "audio.job_status", "arguments": {"job_id": jid}}}
                    )
                    + "\n",
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(p_st.returncode, 0)
                jdata = json.loads(p_st.stdout.splitlines()[0])["result"]["structuredContent"]["job"]
                if jdata["status"] in {"completed", "failed", "cancelled"}:
                    done_job = jdata
                    break
                time.sleep(0.25)
            self.assertIsNotNone(done_job)
            self.assertEqual(done_job["status"], "completed", done_job.get("error"))
            self.assertEqual(done_job["result"]["exported_format"], "ogg")
        finally:
            subprocess.run(["cmd.exe", "/c", str(stop_bat)], cwd=str(mod_root), capture_output=True, text=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
