from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.config import get_paths
from app.server import AudioRuntimeContainer, create_app
from app.storage import sha256_file
from app.telephony_codec import resample_float32


class TestPhase4MeetingDiarization(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = get_paths()
        cls.container = AudioRuntimeContainer(cls.paths)
        cls.container.core.ensure_running()
        cls.container.asr.warmup()
        cls.container.tts.warmup()
        cls.client = TestClient(create_app(cls.container))
        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="jarvis_p4_test_"))

        # Helper to synthesize 16k audio for a speaker
        def _spk16k(text: str, voice_id: str) -> np.ndarray:
            t = cls.container.tts.synthesize_array(text, voice_id=voice_id)
            return resample_float32(t.samples, t.sample_rate, 16000)

        sil_short = np.zeros(int(16000 * 0.65), dtype=np.float32)
        s1 = _spk16k("Welcome everyone, let us review the deployment timeline today.", "af_heart")
        s2 = _spk16k("Hardware scaling runs smoothly on laptop and workstation tiers.", "am_adam")
        s3 = _spk16k("Perfect, let us ship the milestone right away.", "af_heart")

        cls.mono_wav = cls.tmp_dir / "team_sync_mono.wav"
        mono_audio = np.concatenate([sil_short, s1, sil_short, s2, sil_short, s3, sil_short])
        sf.write(str(cls.mono_wav), mono_audio, 16000)
        cls.mono_sha = sha256_file(cls.mono_wav)

        # Stereo dual-channel overlapping recording (ch0 vs ch1 overlapping in the middle!)
        ch0_voice = _spk16k("I am checking the telemetry panel on left channel now.", "af_heart")
        ch1_voice = _spk16k("I confirm the audio server started on right channel.", "am_michael")
        lead0 = np.zeros(int(16000 * 0.3), dtype=np.float32)
        lead1 = np.zeros(int(16000 * 1.4), dtype=np.float32)
        end_pad = int(16000 * 0.7)
        c0_full = np.concatenate([lead0, ch0_voice])
        c1_full = np.concatenate([lead1, ch1_voice])
        total_len = max(len(c0_full), len(c1_full)) + end_pad
        stereo = np.zeros((total_len, 2), dtype=np.float32)
        stereo[: len(c0_full), 0] = c0_full
        stereo[: len(c1_full), 1] = c1_full
        cls.stereo_wav = cls.tmp_dir / "overlap_stereo.wav"
        sf.write(str(cls.stereo_wav), stereo, 16000)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def _poll_job(self, job_id: str, timeout_s: float = 45.0) -> dict:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            r = self.client.get(f"/v1/jobs/{job_id}")
            self.assertEqual(r.status_code, 200)
            job = r.json()["job"]
            if job["status"] in {"completed", "failed", "cancelled", "needs_user_action"}:
                return job
            time.sleep(0.15)
        self.fail(f"Job {job_id} did not settle within {timeout_s}s")

    def test_mono_multi_speaker_diarization_and_speaker_mapping(self) -> None:
        r = self.client.post(
            "/v1/meetings/transcribe",
            json={"file_path": str(self.mono_wav), "language": "en", "channel_mode": "auto", "exclusive_gpu": False},
        )
        self.assertEqual(r.status_code, 200)
        jid = r.json()["job"]["job_id"]
        job = self._poll_job(jid)
        self.assertEqual(job["status"], "completed", job.get("error"))

        # Original source WAV MUST remain untouched
        self.assertEqual(sha256_file(self.mono_wav), self.mono_sha)

        res = job["result"]
        self.assertGreaterEqual(res["segments_count"], 3)
        self.assertGreaterEqual(len(res["speakers"]), 2)
        self.assertTrue(res["transcript_json_uri"].startswith("audio://jobs/"))
        self.assertTrue(res["transcript_md_uri"].startswith("audio://jobs/"))

        # Verify structured JSON transcript & uncalibrated confidence rule
        tr_resp = self.client.get(f"/v1/meetings/{jid}/transcript")
        self.assertEqual(tr_resp.status_code, 200)
        pkg = tr_resp.json()["transcript"]
        self.assertEqual(pkg["source_sha256"], self.mono_sha)
        for seg in pkg["segments"]:
            self.assertIsNone(seg["confidence"])
            self.assertEqual(seg["confidence_status"], "model_confidence_unavailable")
            self.assertGreater(seg["end_ms"], seg["start_ms"])

        md_text = self.container.storage.resolve_uri_to_path(res["transcript_md_uri"]).read_text(encoding="utf-8")
        self.assertIn("SPEAKER_00", md_text)

        # User-confirmed speaker mapping + correction history
        r_map = self.client.post(
            f"/v1/meetings/{jid}/speakers",
            json={"speaker_map": {"SPEAKER_00": "Priya", "SPEAKER_01": "Anurag"}, "note": "Confirmed by host"},
        )
        self.assertEqual(r_map.status_code, 200)
        mapped = r_map.json()["transcript"]
        self.assertEqual(mapped["speaker_map"]["SPEAKER_00"], "Priya")
        self.assertEqual(len(mapped["correction_history"]), 1)

    def test_stereo_channel_preservation_and_overlap_flagging(self) -> None:
        r = self.client.post(
            "/v1/meetings/transcribe",
            json={"file_path": str(self.stereo_wav), "language": "en", "channel_mode": "auto", "exclusive_gpu": False},
        )
        self.assertEqual(r.status_code, 200)
        jid = r.json()["job"]["job_id"]
        job = self._poll_job(jid)
        self.assertEqual(job["status"], "completed", job.get("error"))
        self.assertEqual(job["result"]["channel_strategy"], "separate_channels_auto")

        pkg = self.client.get(f"/v1/meetings/{jid}/transcript").json()["transcript"]
        channels_seen = {s["channel"] for s in pkg["segments"]}
        self.assertEqual(channels_seen, {0, 1})
        overlaps = [s for s in pkg["segments"] if "overlap" in s.get("flags", [])]
        self.assertGreaterEqual(len(overlaps), 2, "Expected overlapping stereo segments flagged with 'overlap'")

    def test_p0_conflict_defers_exclusive_meeting_and_cancel_works(self) -> None:
        # 1. Active P0 voice session blocks exclusive meeting job cleanly (needs_user_action / busy_with_p0)
        sess = self.container.sessions.start_session(
            mode="voice_command",
            master_mode="external",
            dry_run_audio=True,
            warm_models=False,
        )
        try:
            r = self.client.post(
                "/v1/meetings/transcribe",
                json={"file_path": str(self.mono_wav), "exclusive_gpu": True},
            )
            self.assertEqual(r.status_code, 200)
            jid = r.json()["job"]["job_id"]
            job = self._poll_job(jid)
            self.assertEqual(job["status"], "needs_user_action")
            self.assertIn("busy_with_p0", job.get("error", ""))
        finally:
            self.container.sessions.stop_session(sess.session_id)

        # 2. Submit and immediately request cancellation
        r2 = self.client.post(
            "/v1/meetings/transcribe",
            json={"file_path": str(self.mono_wav), "exclusive_gpu": False},
        )
        jid2 = r2.json()["job"]["job_id"]
        self.client.post(f"/v1/jobs/{jid2}/cancel")
        settled = self._poll_job(jid2)
        self.assertIn(settled["status"], {"cancelled", "completed"})

        # Verify 0 lingering meeting leases on Core
        mtg_leases = [l for l in self.container.core.leases() if l.get("module") == "audio-meeting-diarize"]
        self.assertEqual(mtg_leases, [])

    def test_mcp_meeting_transcribe_tool_end_to_end(self) -> None:
        mod_root = self.paths.module_root
        start_bat = mod_root / "START.bat"
        stop_bat = mod_root / "STOP.bat"
        mcp_bat = mod_root / "MCP_SERVER.bat"
        try:
            log_out = self.paths.logs_dir / "test_p4_start.out.log"
            log_err = self.paths.logs_dir / "test_p4_start.err.log"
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
                        "name": "audio.meeting_transcribe",
                        "arguments": {"file_path": str(self.stereo_wav), "channel_mode": "auto", "exclusive_gpu": False},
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
            self.assertIn("audio.meeting_transcribe", t_names)
            self.assertFalse(r1[3]["result"]["isError"], r1[3])
            jid = r1[3]["result"]["structuredContent"]["job"]["job_id"]

            # Poll completion cleanly via audio.job_status MCP tool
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
                time.sleep(0.5)
            self.assertIsNotNone(done_job)
            self.assertEqual(done_job["status"], "completed", done_job.get("error"))
            self.assertTrue(done_job["result"]["transcript_json_uri"].startswith("audio://jobs/"))
        finally:
            subprocess.run(["cmd.exe", "/c", str(stop_bat)], cwd=str(mod_root), capture_output=True, text=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
