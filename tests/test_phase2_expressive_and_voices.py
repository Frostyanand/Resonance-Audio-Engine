from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.config import get_paths
from app.prosody import build_delivery_plan, map_segment_for_adapter, parse_delivery_plan
from app.server import AudioRuntimeContainer, create_app
from app.storage import AudioStorage
from app.tts import TtsManager
from app.voices import VoiceRegistry


class TestPhase2ExpressiveAndVoices(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = get_paths()
        cls.storage = AudioStorage(cls.paths)
        cls.voices = VoiceRegistry(cls.paths, cls.storage)
        cls.tts = TtsManager(cls.paths, cls.storage, voices=cls.voices)
        cls.tts.warmup()
        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="jarvis_phase2_test_"))

        # Generate a clean 2.5s synthetic speech WAV as reference sample
        ref_tts = cls.tts.synthesize_array(
            "This reference sample confirms voice cloning provenance checks.",
            voice_id="jarvis_warm_en",
        )
        cls.ref_wav = cls.tmp_dir / "owner_ref.wav"
        sf.write(str(cls.ref_wav), ref_tts.samples, ref_tts.sample_rate)

        # Short 0.5s invalid reference sample
        cls.short_wav = cls.tmp_dir / "too_short.wav"
        sf.write(str(cls.short_wav), np.zeros(8000, dtype=np.float32), 16000)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_delivery_plan_prosody_and_word_preservation(self) -> None:
        raw_text = "Hi. That makes complete sense! Ready to inspect the logs?"
        plan = build_delivery_plan(raw_text, voice_id="jarvis_warm_en", emotion="auto", rate=1.02)
        self.assertGreaterEqual(len(plan.segments), 2)
        # Look-ahead should merge tiny 'Hi.' with 'That makes complete sense!'
        self.assertTrue(plan.segments[0].text.startswith("Hi. That makes"))
        self.assertEqual(plan.full_text(), raw_text)
        self.assertEqual(plan.segments[-1].emotion, "curious")

        # Validate clamping and explicit adapter mapping
        explicit = parse_delivery_plan(
            {
                "voice_id": "companion_expressive_en",
                "language": "en-US",
                "segments": [
                    {"text": "Segment one.", "emotion": "calm", "intensity": 2.5, "rate": 0.9, "pause_after_ms": 300},
                    {"text": "Segment two?", "emotion": "excited", "intensity": 0.6, "rate": 1.05, "pause_after_ms": 0},
                ],
            }
        )
        self.assertEqual(explicit.segments[0].intensity, 1.0)
        qwen_map = map_segment_for_adapter(explicit.segments[0], "qwen3-tts-0.6b-custom")
        self.assertIn("emotion_instruct", qwen_map["supported"])
        self.assertIn("calm", qwen_map["instruct"].lower())

        kok_map = map_segment_for_adapter(explicit.segments[0], "kokoro-int8-en")
        self.assertIn("rate", kok_map["supported"])
        self.assertIn("emotion_numeric_timbre", kok_map["ignored"])

        # Synthesize delivery plan with measurable pause gap
        res = self.tts.synthesize_delivery_plan(explicit, allow_fallback=True, use_cache=False)
        self.assertTrue(res.artifact_uri.startswith("audio://artifacts/"))
        self.assertEqual(res.adapter_used, "kokoro-int8-en")
        self.assertIn("not_installed", res.fallback_reason)
        self.assertEqual(len(res.delivery_report), 2)
        self.assertGreater(res.duration_s, 1.5)

    def test_voice_registry_consent_provenance_phone_guardrail_and_delete(self) -> None:
        # 1. Missing explicit consent rejected
        with self.assertRaises(ValueError):
            self.voices.register_cloned_profile(
                display_name="Unauthorized Voice",
                owner="Anurag",
                permission_source="self",
                consent_scope="personal_output",
                explicit_consent=False,
                reference_audio=str(self.ref_wav),
            )

        # 2. Forbidden scope rejected
        with self.assertRaises(PermissionError):
            self.voices.register_cloned_profile(
                display_name="Impersonate",
                owner="Anurag",
                permission_source="self",
                consent_scope="impersonation",
                explicit_consent=True,
                reference_audio=str(self.ref_wav),
            )

        # 3. Too-short reference audio rejected
        with self.assertRaises(ValueError):
            self.voices.register_cloned_profile(
                display_name="Short Ref",
                owner="Anurag",
                permission_source="self_recorded_consent_2026",
                consent_scope="personal_output",
                explicit_consent=True,
                reference_audio=str(self.short_wav),
            )

        # 4. Valid registration passes with full provenance & private audio://voice-refs URI
        prof = self.voices.register_cloned_profile(
            display_name="Anurag Personal Clone",
            owner="Anurag",
            permission_source="self_recorded_consent_2026",
            consent_scope="personal_output",
            explicit_consent=True,
            reference_audio=str(self.ref_wav),
            reference_transcript="This reference sample confirms voice cloning provenance checks.",
            language="en-US",
        )
        vid = prof["voice_id"]
        try:
            self.assertEqual(prof["kind"], "cloned")
            self.assertTrue(prof["explicit_consent"])
            self.assertTrue(prof["reference_audio_uri"].startswith("audio://voice-refs/"))
            self.assertFalse(prof["allow_phone_calls"])
            ref_local = self.storage.resolve_uri_to_path(prof["reference_audio_uri"])
            self.assertTrue(ref_local.is_file())

            # Phone call guardrail MUST block cloned profile
            with self.assertRaises(PermissionError):
                self.voices.resolve_voice(vid, context="phone_call")
            # Built-in preset MUST be allowed on phone call
            self.assertEqual(self.voices.resolve_voice("jarvis_warm_en", context="phone_call")["kind"], "preset")

            # Strict allow_fallback=False fails clearly when cloning runtime isn't installed
            with self.assertRaises(RuntimeError):
                self.tts.synthesize_to_artifact("Strict check.", voice_id=vid, allow_fallback=False)

            # Fallback synthesis works AND never caches cloned speech in shared tts_cache
            out1 = self.tts.synthesize_to_artifact("Personal narration check.", voice_id=vid, allow_fallback=True)
            out2 = self.tts.synthesize_to_artifact("Personal narration check.", voice_id=vid, allow_fallback=True)
            self.assertEqual(out1.adapter_used, "kokoro-int8-en")
            self.assertFalse(out2.cache_hit)
        finally:
            del_res = self.voices.delete_voice_profile(vid, purge_files=True)
            self.assertTrue(del_res["ok"])
            self.assertFalse((self.paths.workspace_root / "voice_profiles" / vid).exists())
            with self.assertRaises(KeyError):
                self.voices.resolve_voice(vid)

        # Built-in system preset cannot be deleted
        with self.assertRaises(PermissionError):
            self.voices.delete_voice_profile("jarvis_warm_en")

    def test_http_and_mcp_voice_tools_end_to_end(self) -> None:
        container = AudioRuntimeContainer(self.paths)
        client = TestClient(create_app(container))

        # HTTP list + register + speak delivery_plan + delete
        r_list = client.get("/v1/voices")
        self.assertEqual(r_list.status_code, 200)
        ids = {p["voice_id"] for p in r_list.json()["profiles"]}
        self.assertIn("jarvis_warm_en", ids)
        self.assertIn("companion_expressive_en", ids)

        r_bad = client.post(
            "/v1/voices/register",
            json={
                "display_name": "Bad",
                "owner": "Test",
                "permission_source": "test",
                "consent_scope": "impersonation",
                "explicit_consent": True,
                "reference_audio": str(self.ref_wav),
            },
        )
        self.assertEqual(r_bad.status_code, 403)

        r_reg = client.post(
            "/v1/voices/register",
            json={
                "display_name": "HTTP Demo Voice",
                "owner": "Anurag",
                "permission_source": "self_test_consent",
                "consent_scope": "demo",
                "explicit_consent": True,
                "reference_audio": str(self.ref_wav),
            },
        )
        self.assertEqual(r_reg.status_code, 200)
        vid = r_reg.json()["profile"]["voice_id"]

        # Cloned voice blocked in phone_call context via HTTP
        r_phone_blk = client.post("/v1/speak", json={"text": "Blocked call.", "voice_id": vid, "context": "phone_call"})
        self.assertEqual(r_phone_blk.status_code, 403)

        # DeliveryPlan HTTP speak works cleanly
        r_sp = client.post(
            "/v1/speak",
            json={
                "delivery_plan": {
                    "voice_id": "jarvis_warm_en",
                    "language": "en-US",
                    "segments": [
                        {"text": "Hello!", "emotion": "warm", "intensity": 0.4, "rate": 1.0, "pause_after_ms": 180},
                        {"text": "How can I help?", "emotion": "curious", "intensity": 0.5, "rate": 1.0, "pause_after_ms": 0},
                    ],
                }
            },
        )
        self.assertEqual(r_sp.status_code, 200)
        self.assertEqual(len(r_sp.json()["delivery_report"]), 2)

        r_del = client.delete(f"/v1/voices/{vid}")
        self.assertEqual(r_del.status_code, 200)

        # Live MCP_SERVER.bat smoke test for Phase 2 tools
        mod_root = self.paths.module_root
        start_bat = mod_root / "START.bat"
        stop_bat = mod_root / "STOP.bat"
        mcp_bat = mod_root / "MCP_SERVER.bat"
        try:
            log_out = self.paths.logs_dir / "test_p2_start.out.log"
            log_err = self.paths.logs_dir / "test_p2_start.err.log"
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
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "audio.voice_profiles_list", "arguments": {}}},
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "audio.voice_profile_register",
                        "arguments": {
                            "display_name": "MCP Test Clone",
                            "owner": "Anurag",
                            "permission_source": "self_test_consent",
                            "consent_scope": "demo",
                            "explicit_consent": True,
                            "reference_audio": str(self.ref_wav),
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
            resp1 = {json.loads(ln)["id"]: json.loads(ln) for ln in p1.stdout.splitlines() if ln.strip()}
            t_names = [t["name"] for t in resp1[2]["result"]["tools"]]
            self.assertIn("audio.voice_profiles_list", t_names)
            self.assertIn("audio.voice_profile_register", t_names)
            self.assertIn("audio.voice_profile_delete", t_names)
            self.assertFalse(resp1[3]["result"]["isError"])
            self.assertFalse(resp1[4]["result"]["isError"], resp1[4])
            mcp_vid = resp1[4]["result"]["structuredContent"]["profile"]["voice_id"]

            # Clean up registered voice via MCP
            rpc2 = [
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "audio.voice_profile_delete", "arguments": {"voice_id": mcp_vid}},
                }
            ]
            p2 = subprocess.run(
                ["cmd.exe", "/c", str(mcp_bat)],
                cwd=str(mod_root),
                input="\n".join(json.dumps(m) for m in rpc2) + "\n",
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(p2.returncode, 0)
            resp2 = {json.loads(ln)["id"]: json.loads(ln) for ln in p2.stdout.splitlines() if ln.strip()}
            self.assertFalse(resp2[5]["result"]["isError"])
            self.assertEqual(resp2[5]["result"]["structuredContent"]["status"], "deleted")
        finally:
            subprocess.run(["cmd.exe", "/c", str(stop_bat)], cwd=str(mod_root), capture_output=True, text=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
