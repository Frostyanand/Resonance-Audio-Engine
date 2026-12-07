from __future__ import annotations

import time
import unittest

import numpy as np

from app.asr import AsrManager
from app.config import get_paths
from app.core_client import CoreClientError, JarvisCoreClient
from app.session import SessionManager
from app.storage import AudioStorage
from app.tts import TtsManager


class TestBargeInAndSessionLifecycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = get_paths()
        cls.storage = AudioStorage(cls.paths)
        cls.core = JarvisCoreClient(cls.paths)
        cls.core.ensure_running()
        cls.asr = AsrManager(cls.paths, cls.storage)
        cls.tts = TtsManager(cls.paths, cls.storage)
        cls.sessions = SessionManager(cls.paths, cls.storage, cls.core, cls.asr, cls.tts)

    def test_p0_lease_protection_barge_in_and_clean_release(self) -> None:
        # Release any leftover audio leases first
        self.core.release(module="audio-live-p0", unload=True)

        sess = self.sessions.start_session(
            mode="conversation",
            voice_id="af_heart",
            master_mode="external",
            dry_run_audio=True,
            warm_models=True,
        )
        sid = sess.session_id
        try:
            self.assertTrue(sess.lease_id)

            # Gate: Exclusive low-priority request MUST be blocked with 409 busy_with_p0 while P0 voice is active
            with self.assertRaises(CoreClientError) as ctx:
                self.core.acquire(
                    module="audio-heavy-test",
                    engine="gpu-slot",
                    model="moss-transcribe-diarize",
                    domain="audio",
                    priority=40,
                    exclusive=True,
                    min_ram_mb=500,
                )
            self.assertEqual(ctx.exception.status_code, 409)
            self.assertEqual(ctx.exception.code, "busy_with_p0")

            # Enqueue 4 long clauses into dry-run playback queue so we can interrupt deterministically mid-stream
            long_text = (
                "Clause one establishes our live audio control plane cleanly. "
                "Clause two verifies deterministic clause boundary queuing in the speaker buffer. "
                "Clause three should be interrupted halfway during barge in testing. "
                "Clause four must remain completely unheard after the stop signal fires."
            )
            speak_res = self.sessions.speak_in_session(sess, long_text)
            self.assertGreaterEqual(speak_res["clauses"], 3)

            # Wait briefly so clause 1+ plays while clause 3/4 remain queued
            time.sleep(0.35)
            self.assertTrue(sess.playback.is_playing(), "Expected dry-run queue to still be playing before barge-in")

            # Trigger barge-in via incoming user speech amplitude (or explicit interrupt)
            loud_speech_like = 0.25 * np.sin(2 * np.pi * 220.0 * np.linspace(0, 0.2, 3200, dtype=np.float32))
            # Even before VAD emits speech_end, explicit interrupt guarantees <250ms stop + truncation
            intr = self.sessions.interrupt_session_playback(sid)
            self.assertLess(intr["stop_latency_ms"], 250.0)
            self.assertGreater(intr["played_ms"], 0.0)
            self.assertTrue(intr["heard_text"], "Expected partial heard_text")
            self.assertTrue(intr["unheard_text"], "Expected non-empty unheard_text after mid-speech barge-in")
            self.assertFalse(sess.playback.is_playing())

            # Verify SQLite turns reflect interrupted status & truncated heard_text
            turns = self.storage.get_session_turns(sid)
            self.assertEqual(len(turns), 1)
            self.assertTrue(turns[0]["interrupted"])
            self.assertEqual(turns[0]["heard_text"], intr["heard_text"])
            self.assertNotIn("completely unheard", turns[0]["heard_text"])

            # Verify in-memory LLM history also has [interrupted by user]
            self.assertIn("[interrupted by user]", sess.history[-1]["content"])
            _ = loud_speech_like
        finally:
            stop_res = self.sessions.stop_session(sid)
            self.assertTrue(stop_res["ok"])

        # After session stop, Core must have 0 audio-live-p0 leases
        audio_leases = [l for l in self.core.leases() if l.get("module") == "audio-live-p0"]
        self.assertEqual(audio_leases, [])


if __name__ == "__main__":
    unittest.main()
