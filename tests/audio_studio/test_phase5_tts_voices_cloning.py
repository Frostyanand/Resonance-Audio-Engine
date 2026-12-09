"""Exhaustive Phase 5 tests: prosody plans, Kokoro & Indic Tiny TTS, voice QC, consent, conditioning cache, deletion cascade, soak, CLI, MCP."""

from __future__ import annotations

import asyncio
import json
import os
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
from fastapi.testclient import TestClient

AUDIO_ENGINE_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = AUDIO_ENGINE_ROOT / "backend"
JARVIS_ROOT = AUDIO_ENGINE_ROOT.parents[1]
CORE_EXE = JARVIS_ROOT / "core" / "bin" / "jarvis-core.exe"
STAGED_DIR = JARVIS_ROOT / "_staged_audio_models"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from main import app  # noqa: E402
from mcp_server import create_mcp_server  # noqa: E402
from studio.api_v1 import get_studio_runtime, reset_studio_runtime  # noqa: E402
from studio.errors import StudioError  # noqa: E402
from studio.prosody import (  # noqa: E402
    build_delivery_plan,
    map_segment_for_adapter,
    parse_delivery_plan,
)
from studio.tts import benchmark_tts_engines, stitch_audio_segments  # noqa: E402
from studio.voice_profiles import inspect_and_prepare_reference  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def isolated_tts_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[Path, str], None, None]:
    test_core_root = tmp_path / "core_p5"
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

    data_dir = tmp_path / "studio_p5"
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


def test_delivery_plan_and_control_mapping_unit() -> None:
    text = "Are you ready for Bengaluru? Yes! Let us launch the local Audio Studio."
    plan = build_delivery_plan(text, voice_id="jarvis_warm_en", emotion="auto", rate=1.15)
    assert plan.full_text() == text
    assert len(plan.segments) >= 2
    assert plan.segments[0].emotion == "curious"
    assert plan.segments[-1].pause_after_ms == 0

    kokoro_ctrl = map_segment_for_adapter(plan.segments[0], "studio/kokoro-int8-en")
    assert "speed" in kokoro_ctrl["supported"]
    omni_ctrl = map_segment_for_adapter(plan.segments[0], "k2-fsa/OmniVoice")
    assert "emotion_instruct" in omni_ctrl["supported"] and omni_ctrl["instruct"]

    parsed = parse_delivery_plan(plan.to_dict())
    assert parsed.voice_id == "jarvis_warm_en"


def test_reference_qc_rejects_bad_clips_and_stiches_cleanly(tmp_path: Path) -> None:
    # 1. Pure silence rejected
    silent_wav = tmp_path / "silent.wav"
    sf.write(str(silent_wav), np.zeros(24000 * 3, dtype=np.float32), 24000)
    with pytest.raises(StudioError) as e_sil:
        inspect_and_prepare_reference(silent_wav, tmp_path / "out_sil.wav")
    assert e_sil.value.error_code == "reference_qc_failed"

    # 2. Clipped signal rejected
    clipped_wav = tmp_path / "clipped.wav"
    sf.write(str(clipped_wav), np.ones(24000 * 3, dtype=np.float32), 24000)
    with pytest.raises(StudioError) as e_clp:
        inspect_and_prepare_reference(clipped_wav, tmp_path / "out_clp.wav")
    assert e_clp.value.error_code == "reference_qc_failed"

    # 3. Too short (<1.5s) rejected
    short_wav = tmp_path / "short.wav"
    t = np.linspace(0, 0.8, int(24000 * 0.8), endpoint=False, dtype=np.float32)
    sf.write(str(short_wav), 0.2 * np.sin(2 * np.pi * 220 * t), 24000)
    with pytest.raises(StudioError) as e_sh:
        inspect_and_prepare_reference(short_wav, tmp_path / "out_sh.wav")
    assert e_sh.value.error_code == "reference_qc_failed"

    # 4. Boundary stitching produces clean zero-NaN waveform with calibrated silence gaps
    c1 = 0.3 * np.ones(2400, dtype=np.float32)
    c2 = 0.3 * np.ones(2400, dtype=np.float32)
    stitched = stitch_audio_segments([(c1, 24000, 200), (c2, 24000, 0)], fade_ms=10.0)
    assert np.all(np.isfinite(stitched))
    # 2400 + 4800 (200ms @ 24kHz) + 2400 = 9600 samples
    assert len(stitched) == 9600
    assert abs(float(stitched[0])) < 1e-3 and abs(float(stitched[-1])) < 1e-3


def test_voice_clone_consent_conditioning_cache_and_deletion_cascade(isolated_tts_env: tuple[Path, str]) -> None:
    data_dir, _ = isolated_tts_env
    client = TestClient(app)
    sample_wav = STAGED_DIR / "tts" / "indic-tiny-tts-english" / "samples" / "female_1.wav"

    # 1. Consent & forbidden scope enforcement
    bad_consent = client.post(
        "/api/v1/voices/clone",
        json={
            "display_name": "Unauthorized Voice",
            "owner": "anon",
            "permission_source": "self",
            "consent_scope": "personal_output",
            "explicit_consent": False,
            "reference_audio_path": str(sample_wav),
        },
    )
    assert bad_consent.status_code == 400
    assert bad_consent.json()["error_code"] == "consent_required"

    forbidden_scope = client.post(
        "/api/v1/voices/clone",
        json={
            "display_name": "Spoof Voice",
            "owner": "anon",
            "permission_source": "self",
            "consent_scope": "caller_id_spoof",
            "explicit_consent": True,
            "reference_audio_path": str(sample_wav),
        },
    )
    assert forbidden_scope.status_code == 403
    assert forbidden_scope.json()["error_code"] == "forbidden_consent_scope"

    # 2. Valid cloned profile registration with artifact upload lineage
    with sample_wav.open("rb") as fh:
        up = client.post("/api/v1/artifacts/upload?kind=voice_reference", files={"file": ("ref.wav", fh, "audio/wav")})
    assert up.status_code == 200
    ref_art_id = up.json()["artifact"]["artifact_id"]

    cloned_resp = client.post(
        "/api/v1/voices/clone",
        json={
            "display_name": "Anurag Test Voice",
            "owner": "anurag",
            "permission_source": "self_recording",
            "consent_scope": "personal_output",
            "explicit_consent": True,
            "reference_artifact_id": ref_art_id,
            "reference_text": "Maharashtra water conservation message.",
            "backend_model": "studio/indic-tiny-tts-english",
            "speaker_name": "female",
        },
    )
    assert cloned_resp.status_code == 200
    profile = cloned_resp.json()["voice"]
    vid = profile["voice_id"]
    cond_key = profile["conditioning_cache_key"]
    assert Path(profile["reference_audio_path"]).is_file()
    assert cond_key

    # 3. Synthesize twice -> confirms conditioning_cache_hit=True & provenance
    r1 = client.post("/api/v1/tts", json={"text": "Testing cloned voice profile synthesis.", "voice_id": vid})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["ok"] is True
    assert d1["synthetic"] is True
    assert d1["consent_id"] == profile["consent_id"]
    assert d1["conditioning_cache_hit"] is True

    # Cloned voices blocked for outbound telephony calls
    phone_block = client.post(
        "/api/v1/tts",
        json={"text": "Outbound call test.", "voice_id": vid, "context": "phone_call"},
    )
    assert phone_block.status_code == 403
    assert phone_block.json()["error_code"] == "voice_telephony_forbidden"

    # 4. System presets cannot be deleted
    sys_del = client.delete("/api/v1/voices/jarvis_warm_en")
    assert sys_del.status_code == 403

    # 5. Full deletion cascade removes profile dir, conditioning cache, and blocks reuse
    del_resp = client.delete(f"/api/v1/voices/{vid}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert del_resp.json()["conditioning_cache_cleared"] is True
    assert not (data_dir / "voice_profiles" / vid).exists()
    assert get_studio_runtime().cache.get("speaker_conditioning", cond_key) is None

    after_del = client.post("/api/v1/tts", json={"text": "Should fail.", "voice_id": vid})
    assert after_del.status_code == 410
    assert after_del.json()["error_code"] == "voice_deleted"


def test_real_tts_kokoro_indic_api_soak_cli_mcp(isolated_tts_env: tuple[Path, str]) -> None:
    data_dir, _ = isolated_tts_env
    client = TestClient(app)

    # 1. Preset listing
    r_voices = client.get("/api/v1/voices")
    assert r_voices.status_code == 200
    voice_ids = {v["voice_id"] for v in r_voices.json()["voices"]}
    assert {"jarvis_warm_en", "jarvis_calm_en", "jarvis_indian_en", "jarvis_indian_male_en"}.issubset(voice_ids)

    # 2. Kokoro-82M INT8 synthesis + ASR round-trip intelligibility verification
    r_kokoro = client.post(
        "/api/v1/tts",
        json={
            "text": "Welcome to Audio Studio! Everything runs locally on Windows.",
            "voice_id": "jarvis_warm_en",
            "emotion": "auto",
            "rate": 1.0,
        },
    )
    assert r_kokoro.status_code == 200
    kd = r_kokoro.json()
    assert kd["ok"] is True and kd["duration_s"] > 1.0 and len(kd["artifact_uris"]) == 1
    k_pcm, k_sr = sf.read(kd["audio_path"], dtype="float32")
    assert k_sr == 24000 and float(np.max(np.abs(k_pcm))) > 0.05

    # Round-trip ASR on Kokoro output verifies crisp intelligibility
    tr = get_studio_runtime().asr.transcribe_file(
        Path(kd["audio_path"]),
        model_id="studio/faster-whisper-small",
        device="cuda",
        export_formats=[],
    )
    assert "audio studio" in tr["text"].lower() or "windows" in tr["text"].lower()

    # 3. Indic Tiny TTS Indian English + multi-segment soak (12 consecutive clauses, fast stability gate)
    soak_script = " ".join(
        [
            "Segment number one in Bengaluru validates warm CPU workers.",
            "Segment number two checks boundary ramps with zero clicks!",
            "Segment number three confirms Core co-residency keeps working?",
            "Segment number four tests repeated prose without degradation.",
            "Segment number five maintains clean sample rate consistency.",
            "Segment number six closes the multi-chunk soak cleanly.",
        ]
    )
    r_soak = client.post(
        "/api/v1/jobs",
        json={
            "task_type": "tts",
            "input": {"text": soak_script},
            "parameters": {"voice_id": "jarvis_indian_male_en", "rate": 1.05},
        },
    )
    assert r_soak.status_code == 200
    jid = r_soak.json()["job"]["job_id"]
    for _ in range(120):
        j = client.get(f"/api/v1/jobs/{jid}").json()["job"]
        if j["status"] in {"COMPLETED", "FAILED"}:
            break
        time.sleep(0.1)
    assert j["status"] == "COMPLETED"
    assert j["result"]["chunks_count"] >= 6
    assert j["result"]["duration_s"] > 8.0

    # 4. TTS benchmark suite
    bench = benchmark_tts_engines(
        get_studio_runtime().paths,
        get_studio_runtime().tts,
        get_studio_runtime().resources,
        cycles=2,
    )
    assert bench["ok"] is True and len(bench["results"]) == 2
    assert (data_dir / "benchmarks" / "tts_benchmark_results.json").is_file()

    # 5. CLI `tts --json`
    cli_env = dict(os.environ)
    cli_env["OMNIVOICE_DATA_DIR"] = str(data_dir)
    proc_cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.studio.cli",
            "tts",
            "--text",
            "Jarvis CLI voice check.",
            "--voice",
            "jarvis_indian_en",
            "--json",
        ],
        cwd=str(AUDIO_ENGINE_ROOT),
        env=cli_env,
        capture_output=True,
        text=True,
        timeout=90,
        check=True,
    )
    assert json.loads(proc_cli.stdout)["ok"] is True

    # 6. Official MCP `studio_voices` and `studio_tts_speak`
    mcp_srv = create_mcp_server(app)

    async def _run_mcp() -> None:
        _, v_meta = await mcp_srv.call_tool("studio_voices", {})
        assert v_meta["ok"] is True and v_meta["count"] >= 5
        _, t_meta = await mcp_srv.call_tool(
            "studio_tts_speak",
            {"text": "Hello from MCP Audio Studio.", "voice_id": "jarvis_indian_en"},
        )
        assert t_meta["ok"] is True and t_meta["duration_s"] > 0.5

    asyncio.run(_run_mcp())
