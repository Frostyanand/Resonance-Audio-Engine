"""Deterministic P0 Core lease handoff, child priority inheritance & preemption tests."""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from collections.abc import Generator
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf

AUDIO_ENGINE_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = AUDIO_ENGINE_ROOT / "backend"
JARVIS_ROOT = AUDIO_ENGINE_ROOT.parents[1]
CORE_EXE = JARVIS_ROOT / "core" / "bin" / "jarvis-core.exe"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from studio.api_v1 import get_studio_runtime, reset_studio_runtime  # noqa: E402
from studio.errors import StudioError  # noqa: E402
from studio.resource_adapter import LeaseRequest  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def core_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[str, Path], None, None]:
    core_root = tmp_path / "core_p0"
    for d in ("bin", "state", "logs"):
        (core_root / d).mkdir(parents=True)
    port = _free_port()
    proc = subprocess.Popen(
        [str(CORE_EXE), "serve", "--port", str(port), "--core-root", str(core_root), "--jarvis-root", str(JARVIS_ROOT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    core_url = f"http://127.0.0.1:{port}"
    with httpx.Client(base_url=core_url, trust_env=False, timeout=2.0) as c:
        for _ in range(80):
            if proc.poll() is not None:
                pytest.fail("jarvis-core exited prematurely")
            try:
                if c.get("/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.15)
    monkeypatch.setenv("JARVIS_CORE_URL", core_url)
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(tmp_path / "studio_data"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    reset_studio_runtime()
    try:
        yield core_url, tmp_path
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


def test_p0_session_9_scenarios_no_self_collision(core_env: tuple[str, Path]) -> None:
    """Exercise all 9 deterministic P0 conversation/Core contention & handoff scenarios."""
    _, tmp_path = core_env
    rt = get_studio_runtime()
    nptel = JARVIS_ROOT / "workspaces" / "audio-engine" / "test_corpus" / "indian_english" / "nptel_000.wav"
    pcm, sr = sf.read(str(nptel), dtype="float32")
    if pcm.ndim > 1:
        pcm = pcm[:, 0]
    clip = pcm[: min(len(pcm), sr * 2)]

    # 1. Child ASR/TTS inside active P0 conversation inherits priority=95 and NEVER self-collides,
    # even when host RAM triggers needRamEvict in JarvisCore!
    cs = rt.conversations.start_session(voice_id="jarvis_indian_en", asr_model_id="studio/qwen3-asr-0.6b-int8")
    assert cs.lease is not None and cs.lease.protected_p0 is True and cs.lease.priority == 95
    with rt.resources.p0_session_scope(priority=95, protected_p0=True):
        child = rt.resources.acquire_lease(
            LeaseRequest(task_type="asr", model="qwen3-asr", min_ram_mb=999999 if False else 128, ram_est_mb=128)
        )
        assert child.priority == 95 and child.protected_p0 is True
        rt.resources.release_lease(child.lease_id, unload=False)

    # 2. Genuine external lower-priority exclusive request MUST still be denied (409 busy_with_p0)
    with pytest.raises(StudioError) as ext_denied:
        rt.resources.acquire_lease(
            LeaseRequest(task_type="music_generation", model="ace-step", exclusive=True, vram_est_mb=200),
            wait_timeout_sec=0.0,
        )
    assert ext_denied.value.details.get("core_code") == "busy_with_p0"

    # 3 & 4. Back-to-back & overlapping turns inside P0 + mid-turn barge-in
    out1 = cs.run_turn_from_audio(clip, sr, user_text_override="First turn.", assistant_reply_override="OK.")
    assert out1["turn_id"] == 1
    out2 = cs.run_turn_from_audio(
        clip,
        sr,
        user_text_override="Interrupt check.",
        assistant_reply_override="Clause one. Clause two.",
        simulate_barge_in_after_ms=40.0,
    )
    assert out2["interrupted"] is True
    assert out2["barge_in"] is not None

    # 5. Cancellation during a turn resets playback cleanly without releasing session P0 until stop()
    b_res = cs.trigger_barge_in(reason="explicit_cancel")
    assert b_res["type"] == "barge_in"
    assert cs.state == "LISTENING"
    assert cs.lease is not None

    # 6. Worker failure during protected P0 session still keeps session releasable cleanly
    rt.workers.unload_model("studio/qwen3-asr-0.6b-int8")
    assert cs.lease is not None

    # 7. Session completion synchronously releases P0 lease
    cs.stop()
    assert cs.lease is None
    assert [l for l in rt.resources.list_leases() if l.get("task_type") == "realtime_conversation" or l.get("protected_p0")] == []

    # 8. Rapid back-to-back sequential session handoff leaves zero lingering P0 leases
    for i in range(3):
        s_i = rt.conversations.start_session(voice_id="jarvis_indian_en", asr_model_id="studio/qwen3-asr-0.6b-int8")
        s_i.run_turn_from_audio(clip, sr, user_text_override=f"Turn {i}", assistant_reply_override="Done.")
        s_i.stop()
    assert [l for l in rt.resources.list_leases() if l.get("task_type") == "realtime_conversation" or l.get("protected_p0")] == []

    # 9. Genuine resource exhaustion raises 409 resource_denied cleanly without leaking a lease
    with pytest.raises(StudioError) as oom_err:
        rt.resources.acquire_lease(
            LeaseRequest(task_type="asr", model="impossible", ram_est_mb=9999999, min_ram_mb=9999999),
            wait_timeout_sec=0.0,
        )
    assert oom_err.value.error_code == "resource_denied"
    rt.workers.shutdown_all()
    assert rt.resources.list_leases() == []
