"""Exhaustive Phase 7 tests: NLMS AEC, Silero VAD streaming, semantic turn detection, <200ms barge-in, P0 Core lock, WS duplex."""

from __future__ import annotations

import base64
import socket
import subprocess
import sys
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

AUDIO_ENGINE_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = AUDIO_ENGINE_ROOT / "backend"
JARVIS_ROOT = AUDIO_ENGINE_ROOT.parents[1]
CORE_EXE = JARVIS_ROOT / "core" / "bin" / "jarvis-core.exe"
STAGED_DIR = JARVIS_ROOT / "_staged_audio_models"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from main import app  # noqa: E402
from studio.api_v1 import get_studio_runtime, reset_studio_runtime  # noqa: E402
from studio.errors import StudioError  # noqa: E402
from studio.realtime_voice import estimate_heard_text, is_semantic_turn_complete  # noqa: E402
from studio.resource_adapter import LeaseRequest  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def isolated_rt_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[Path, str], None, None]:
    test_core_root = tmp_path / "core_p7"
    (test_core_root / "bin").mkdir(parents=True)
    (test_core_root / "state").mkdir(parents=True)
    (test_core_root / "logs").mkdir(parents=True)

    port = _free_port()
    proc = subprocess.Popen(
        [
            str(CORE_EXE),
            "serve",
            "--port",
            str(port),
            "--core-root",
            str(test_core_root),
            "--jarvis-root",
            str(JARVIS_ROOT),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    core_url = f"http://127.0.0.1:{port}"
    with httpx.Client(base_url=core_url, trust_env=False, timeout=2.0) as c:
        for _ in range(100):
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2)
                pytest.fail(f"Core exited prematurely: {out}\n{err}")
            try:
                if c.get("/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.15)

    data_dir = tmp_path / "studio_p7"
    monkeypatch.setenv("JARVIS_CORE_URL", core_url)
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("OMNIVOICE_EAGER_STARTUP", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    reset_studio_runtime()
    try:
        yield data_dir, core_url
    finally:
        reset_studio_runtime()
        try:
            with httpx.Client(base_url=core_url, trust_env=False, timeout=2.0) as c:
                c.post("/v1/runtime/stop-all", json={})
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_semantic_turn_and_heard_text_unit() -> None:
    done_punct, reason = is_semantic_turn_complete("Are we running locally?", 350.0)
    assert done_punct is True and reason == "terminal_punctuation"

    wait_punct, _ = is_semantic_turn_complete("Are we running locally?", 150.0)
    assert wait_punct is False

    hold_conj, reason_c = is_semantic_turn_complete("Wait let me check and", 700.0)
    assert hold_conj is False and "continuation_hold" in reason_c

    done_conj, _ = is_semantic_turn_complete("Wait let me check and", 1200.0)
    assert done_conj is True

    heard, disc = estimate_heard_text("one two three four five six", elapsed_ms=500.0, total_duration_ms=1000.0)
    assert heard == "one two three" and disc == "four five six"


def test_aec_echo_suppression_and_double_talk_barge_in(isolated_rt_env: tuple[Path, str]) -> None:
    rt = get_studio_runtime()
    sess = rt.conversations.start_session(voice_id="jarvis_indian_en", asr_model_id="studio/qwen3-asr-0.6b-int8")
    try:
        sr = 16000
        # 1. Converge NLMS AEC on synthetic loudspeaker far-end signal leaking into mic
        t = np.linspace(0, 0.032, 512, endpoint=False, dtype=np.float32)
        far_frame = 0.25 * (np.sin(2 * np.pi * 300 * t) + 0.6 * np.sin(2 * np.pi * 700 * t)).astype(np.float32)
        for _ in range(30):
            sess.push_far_end_playback(far_frame, sample_rate=sr)
            echo_mic = far_frame * 0.55
            res = sess.ingest_mic_frame(echo_mic, sample_rate=sr)
        # After ~1s adaptation, echo energy after AEC is noticeably attenuated
        assert res["rms"] < float(np.sqrt(np.mean((far_frame * 0.55) ** 2)))

        # 2. Simulate active TTS playback + real speech WAV arrival triggering <200ms barge-in
        sample_wav = STAGED_DIR / "tts" / "indic-tiny-tts-english" / "samples" / "female_1.wav"
        speech_pcm, speech_sr = sf.read(str(sample_wav), dtype="float32")
        sess.state = "SPEAKING"
        sess._active_reply_text = "Clause one is playing now. Clause two waits behind."
        sess._active_reply_duration_ms = 3000.0
        sess._playback_started_monotonic = time.perf_counter() - 0.6
        sess._outbound_queue.append({"type": "tts_audio_chunk", "turn_id": 1, "seq_id": 99, "epoch": 1})

        barge_seen = None
        step = int(0.032 * speech_sr)
        for idx in range(0, min(len(speech_pcm), speech_sr * 2), step):
            out = sess.ingest_mic_frame(speech_pcm[idx : idx + step], sample_rate=speech_sr)
            if "barge_in" in out:
                barge_seen = out["barge_in"]
                break

        assert barge_seen is not None, "Expected real speech over SPEAKING state to trigger Silero VAD barge-in"
        assert barge_seen["latency_ms"] < 200.0
        assert barge_seen["dropped_stale_frames"] >= 1
        assert sess.state == "SPEECH_DETECTED"
        assert sess.generation_epoch >= 1
    finally:
        sess.stop()


def test_realtime_p0_turn_websocket_and_latency_benchmark(isolated_rt_env: tuple[Path, str]) -> None:
    client = TestClient(app)
    rt = get_studio_runtime()

    # 1. Start live session -> acquires Core P0 lease (`protected_p0=True`, `priority=95`)
    r_start = client.post(
        "/api/v1/conversation/start",
        json={"voice_id": "jarvis_indian_en", "asr_model_id": "studio/qwen3-asr-0.6b-int8"},
    )
    assert r_start.status_code == 200
    sd = r_start.json()
    sid = sd["session_id"]
    assert sd["state"] == "LISTENING"
    assert sd["lease_id"].startswith("lease-")

    # 2. Exclusive background music job MUST be rejected with 409 busy_with_p0 while live conversation active
    with pytest.raises(StudioError) as p0_block:
        rt.resources.acquire_lease(
            LeaseRequest(task_type="music_generation", exclusive=True, priority=85, vram_est_mb=200)
        )
    assert p0_block.value.error_code == "resource_denied"
    assert p0_block.value.details["core_code"] == "busy_with_p0"

    # 3. Full duplex WebSocket turn with REAL speech audio -> Qwen3-ASR -> Indic Tiny TTS -> barge-in
    sample_wav = STAGED_DIR / "tts" / "indic-tiny-tts-english" / "samples" / "female_1.wav"
    pcm, sr = sf.read(str(sample_wav), dtype="float32")
    pcm16_b64 = base64.b64encode(np.clip(pcm[: sr * 4] * 32767.0, -32768, 32767).astype(np.int16).tobytes()).decode("ascii")

    with client.websocket_connect(f"/api/v1/ws/conversation/{sid}") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "ready"

        ws.send_json(
            {
                "type": "turn",
                "pcm16_b64": pcm16_b64,
                "sample_rate": sr,
                "assistant_reply": "Hello Anurag! Real-time clause streaming is active.",
            }
        )
        received_types: list[str] = []
        tts_chunks: list[dict[str, Any]] = []
        while True:
            pkt = ws.receive_json()
            received_types.append(pkt["type"])
            if pkt["type"] == "tts_audio_chunk":
                tts_chunks.append(pkt)
            if pkt["type"] == "turn_done":
                assert "maharashtra" in pkt["user_text"].lower() or len(pkt["user_text"]) > 5
                assert pkt["chunks_emitted"] >= 1
                break
        assert "user_transcript" in received_types and len(tts_chunks) >= 1
        assert [c["seq_id"] for c in tts_chunks] == sorted(c["seq_id"] for c in tts_chunks)

        # 4. Run 10 rapid barge-in latency probes & verify p99 < 200ms
        latencies: list[float] = []
        sess = rt.conversations.get_session(sid)
        for i in range(10):
            sess.state = "SPEAKING"
            sess._active_reply_text = f"Turn {i} streaming words should truncate accurately."
            sess._active_reply_duration_ms = 2000.0
            sess._playback_started_monotonic = time.perf_counter() - 0.5
            ws.send_json({"type": "barge_in"})
            ev = ws.receive_json()
            assert ev["type"] == "barge_in"
            latencies.append(float(ev["latency_ms"]))

        lat_sorted = sorted(latencies)
        p95 = lat_sorted[int(0.95 * len(lat_sorted))]
        p99 = lat_sorted[-1]
        assert p95 < 200.0 and p99 < 200.0

        ws.send_json({"type": "stop"})
        stopped = ws.receive_json()
        assert stopped["type"] == "stopped" and stopped["state"] == "ENDED"

    # P0 Core conversation lease is released cleanly on stop while warm workers stay resident until shutdown
    remaining_leases = rt.resources.list_leases()
    assert all(lease["lease_id"] != sd["lease_id"] for lease in remaining_leases)

    # Exclusive non-P0 lease can now be acquired once P0 conversation ended
    excl_lease = rt.resources.acquire_lease(
        LeaseRequest(task_type="music_generation", exclusive=True, priority=85, vram_est_mb=200)
    )
    assert excl_lease.lease_id.startswith("lease-")
    rt.resources.release_lease(excl_lease.lease_id)

    rt.workers.shutdown_all()
    assert rt.resources.list_leases() == []


def test_realtime_full_utterance_streaming_lifecycle_and_stage_latencies(
    isolated_rt_env: tuple[Path, str],
) -> None:
    """Verify incremental partial/segment_final/final_transcript events, stage latencies, and tail flush."""
    nptel_000 = JARVIS_ROOT / "workspaces" / "audio-engine" / "test_corpus" / "indian_english" / "nptel_000.wav"
    nptel_001 = JARVIS_ROOT / "workspaces" / "audio-engine" / "test_corpus" / "indian_english" / "nptel_001.wav"
    assert nptel_000.is_file() and nptel_001.is_file()

    p0, sr0 = sf.read(str(nptel_000), dtype="float32")
    p1, sr1 = sf.read(str(nptel_001), dtype="float32")
    if p0.ndim > 1:
        p0 = p0[:, 0]
    if p1.ndim > 1:
        p1 = p1[:, 0]
    # Combine two distinct utterances separated by 0.9s silence to exercise multi-segment streaming ASR
    silence = np.zeros(int(0.9 * sr0), dtype=np.float32)
    combined = np.concatenate([p0, silence, p1[: min(len(p1), sr1 * 4)]])
    pcm16_b64 = base64.b64encode(np.clip(combined * 32767.0, -32768, 32767).astype(np.int16).tobytes()).decode("ascii")

    client = TestClient(app)
    rt = get_studio_runtime()
    r_start = client.post(
        "/api/v1/conversation/start",
        json={"voice_id": "jarvis_indian_en", "asr_model_id": "studio/qwen3-asr-0.6b-int8"},
    )
    assert r_start.status_code == 200
    sid = r_start.json()["session_id"]

    with client.websocket_connect(f"/api/v1/ws/conversation/{sid}") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_json(
            {
                "type": "turn",
                "pcm16_b64": pcm16_b64,
                "sample_rate": sr0,
                "assistant_reply": "Understood.",
            }
        )
        events: list[dict[str, Any]] = []
        done_pkt: dict[str, Any] = {}
        while True:
            pkt = ws.receive_json()
            events.append(pkt)
            if pkt["type"] == "turn_done":
                done_pkt = pkt
                break

        ev_types = [e["type"] for e in events]
        assert "partial_transcript" in ev_types
        assert "segment_final" in ev_types
        assert "final_transcript" in ev_types
        assert "turn_complete" in ev_types

        final_ev = next(e for e in events if e["type"] == "final_transcript")
        full_txt = final_ev["text"].lower()
        assert "simultaneously" in full_txt and ("r3" in full_txt or "r three" in full_txt or "three" in full_txt)
        assert "acetic" in full_txt or "protein" in full_txt
        assert len(final_ev["segments"]) >= 2

        lat = done_pkt["stage_latencies_ms"]
        for k in ("vad_ms", "asr_ms", "responder_ms", "tts_ttfa_ms", "tts_total_ms", "total_turn_ms"):
            assert k in lat and float(lat[k]) >= 0.0

        ws.send_json({"type": "stop"})
        assert ws.receive_json()["type"] == "stopped"

    # Also verify /devices exposes builtin_mic alias alongside builtin_microphone
    dev_resp = client.get("/api/v1/devices")
    assert dev_resp.status_code == 200
    dev_data = dev_resp.json()
    assert dev_data["builtin_microphone"] is not None
    assert dev_data["builtin_mic"] is not None

    rt.workers.shutdown_all()
    assert rt.resources.list_leases() == []
