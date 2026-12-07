from __future__ import annotations

import shutil
import tempfile
import unittest
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from app.config import get_paths
from app.storage import AudioStorage


class TestStorageAndUris(unittest.TestCase):
    def setUp(self) -> None:
        self.paths = get_paths()
        self.storage = AudioStorage(self.paths)
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="jarvis_audio_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_artifact_registration_and_uri_resolution(self) -> None:
        wav_path = self.tmp_dir / "tone.wav"
        t = np.linspace(0, 0.25, 4000, endpoint=False, dtype=np.float32)
        sf.write(str(wav_path), 0.1 * np.sin(2 * np.pi * 440.0 * t), 16000)

        art = self.storage.register_artifact(
            wav_path,
            kind="test_tone",
            sample_rate=16000,
            channels=1,
            duration_s=0.25,
            metadata={"source": "unit_test"},
        )
        self.assertTrue(art["uri"].startswith("audio://artifacts/"))
        resolved = self.storage.resolve_uri_to_path(art["uri"])
        self.assertEqual(resolved, wav_path.resolve())
        fetched = self.storage.get_artifact(art["uri"])
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched["metadata"]["source"], "unit_test")

    def test_unknown_uri_and_missing_file_rejected(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.storage.resolve_uri_to_path("audio://artifacts/does_not_exist_12345")
        with self.assertRaises(FileNotFoundError):
            self.storage.resolve_uri_to_path(str(self.tmp_dir / "nonexistent.wav"))

    def test_session_turns_and_jobs_crud(self) -> None:
        sid = f"sess_test_{uuid.uuid4().hex[:8]}"
        self.storage.create_session(
            session_id=sid,
            mode="voice_command",
            profile="laptop_6gb",
            voice_id="af_heart",
            token="tok_abc",
            lease_id="lease_1",
        )
        sess = self.storage.get_session(sid)
        self.assertIsNotNone(sess)
        self.assertEqual(sess["status"], "active")

        tid = f"turn_{uuid.uuid4().hex[:8]}"
        self.storage.add_turn(
            turn_id=tid,
            session_id=sid,
            role="assistant",
            raw_text="Full sentence one. Full sentence two.",
            normalized_text="Full sentence one.",
            heard_text="Full sentence one.",
            interrupted=True,
            tts_model="kokoro-int8-en",
        )
        turns = self.storage.get_session_turns(sid)
        self.assertEqual(len(turns), 1)
        self.assertTrue(turns[0]["interrupted"])
        self.assertEqual(turns[0]["heard_text"], "Full sentence one.")

        self.storage.update_session_status(sid, "stopped", lease_id="")
        self.assertEqual(self.storage.get_session(sid)["status"], "stopped")

        jid = f"job_test_{uuid.uuid4().hex[:8]}"
        self.storage.create_job(job_id=jid, task_type="transcribe", resource_profile="laptop_6gb", input_data={"k": "v"})
        self.storage.update_job(jid, status="completed", progress=1.0, result={"text": "ok"})
        j = self.storage.get_job(jid)
        self.assertEqual(j["status"], "completed")
        self.assertEqual(j["result"]["text"], "ok")


if __name__ == "__main__":
    unittest.main()
