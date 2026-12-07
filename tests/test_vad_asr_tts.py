from __future__ import annotations

import math
import unittest

import numpy as np

from app.asr import AsrManager
from app.config import get_paths
from app.storage import AudioStorage
from app.tts import TtsManager
from app.vad import SileroVadEndpoint


def _resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return audio.astype(np.float32)
    n_out = int(round(len(audio) * (dst_sr / float(src_sr))))
    if n_out <= 1:
        return np.zeros(1, dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


class TestVadAsrTtsPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = get_paths()
        cls.storage = AudioStorage(cls.paths)
        cls.asr = AsrManager(cls.paths, cls.storage)
        cls.tts = TtsManager(cls.paths, cls.storage)
        cls.asr.warmup()
        cls.tts.warmup()

    def test_kokoro_tts_no_oov_and_cache(self) -> None:
        phrase = "Agentic DevKit port 11440 passed all automated checks cleanly."
        first = self.tts.synthesize_to_artifact(phrase, model_id="kokoro-int8-en", voice_id="af_heart")
        self.assertGreater(first.duration_s, 1.5)
        self.assertTrue(first.artifact_uri.startswith("audio://artifacts/"))
        wav_path = self.storage.resolve_uri_to_path(first.artifact_uri)
        self.assertTrue(wav_path.is_file())

        # Second identical request must hit cache
        second = self.tts.synthesize_to_artifact(phrase, model_id="kokoro-int8-en", voice_id="af_heart")
        self.assertTrue(second.cache_hit)
        self.assertEqual(second.artifact_uri, first.artifact_uri)

        # Clause streaming should yield >= 2 clauses for multi-sentence text
        clauses = list(
            self.tts.synthesize_stream_clauses(
                "First sentence confirms fast start. Second sentence validates clause splitting!",
                model_id="kokoro-int8-en",
            )
        )
        self.assertGreaterEqual(len(clauses), 2)

    def test_indic_tiny_tts_works(self) -> None:
        res = self.tts.synthesize_array(
            "Hello Anurag, runtime telemetry is nominal.",
            model_id="indic-tiny-tts-english",
        )
        self.assertGreater(res.duration_s, 1.0)
        self.assertGreater(res.sample_rate, 16000)

    def test_tts_to_vad_to_asr_roundtrip_and_cache(self) -> None:
        # 1. Synthesize clean speech with Kokoro
        spoken_text = "Run unit tests in portable agentic workspace now."
        tts_res = self.tts.synthesize_array(spoken_text, model_id="kokoro-int8-en", voice_id="af_heart")
        pcm_16k = _resample_linear(tts_res.samples, tts_res.sample_rate, 16000)

        # 2. Pad leading & trailing silence and stream into real Silero VAD v5
        vad = SileroVadEndpoint(
            self.paths.models_audio_root / "vad" / "silero-vad-v5" / "silero_vad_v5.onnx",
            sample_rate=16000,
            threshold=0.45,
            min_silence_duration=0.40,
            min_speech_duration=0.20,
        )
        lead_sil = np.zeros(int(16000 * 0.25), dtype=np.float32)
        trail_sil = np.zeros(int(16000 * 0.70), dtype=np.float32)
        stream = np.concatenate([lead_sil, pcm_16k, trail_sil])

        events = []
        chunk_sz = 512
        for i in range(0, len(stream), chunk_sz):
            events.extend(vad.feed(stream[i : i + chunk_sz]))

        self.assertTrue(any(e.speech_started for e in events), "Expected speech_started event")
        end_segs = [e.segment_audio for e in events if e.segment_audio is not None and len(e.segment_audio) > 0]
        if not end_segs:
            flushed = vad.flush()
            if flushed is not None and len(flushed) > 0:
                end_segs.append(flushed)
        self.assertEqual(len(end_segs), 1)

        # 3. Transcribe VAD-segmented audio via Qwen3-ASR 0.6B INT8
        asr_1 = self.asr.transcribe_array(end_segs[0], 16000, model_id="qwen3-asr-0.6b-int8")
        low = asr_1.text.lower()
        self.assertIn("unit", low)
        self.assertIn("test", low)

        # 4. Repeat via artifact file to verify cache hit
        art_uri = self.tts.synthesize_to_artifact(spoken_text, model_id="kokoro-int8-en", voice_id="af_heart").artifact_uri
        wav_path = self.storage.resolve_uri_to_path(art_uri)
        qwen_file_1 = self.asr.transcribe_file(wav_path, model_id="qwen3-asr-0.6b-int8")
        qwen_file_2 = self.asr.transcribe_file(wav_path, model_id="qwen3-asr-0.6b-int8")
        self.assertTrue(qwen_file_2.cache_hit)
        self.assertEqual(qwen_file_1.text, qwen_file_2.text)

        # 5. Also verify Faster-Whisper small fallback works
        fw_res = self.asr.transcribe_array(pcm_16k, 16000, model_id="faster-whisper-small")
        self.assertIn("test", fw_res.text.lower())


if __name__ == "__main__":
    unittest.main()
