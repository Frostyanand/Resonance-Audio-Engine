"""Exhaustive Phase 8 tests: multi-speaker diarization, stereo preservation, overlap, speaker_unknown, human maps, exports, Core, CLI & MCP."""

from __future__ import annotations

import asyncio
import json
import math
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
from scipy.signal import resample_poly

AUDIO_ENGINE_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = AUDIO_ENGINE_ROOT / "backend"
JARVIS_ROOT = AUDIO_ENGINE_ROOT.parents[1]
CORE_EXE = JARVIS_ROOT / "core" / "bin" / "jarvis-core.exe"
STAGED_DIR = JARVIS_ROOT / "_staged_audio_models"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from main import app  # noqa: E402
from studio.api_v1 import get_studio_runtime, reset_studio_runtime  # noqa: E402
from studio.diarization import (  # noqa: E402
    DiarizationTurn,
    _extract_speaker_embedding,
    compute_turn_overlap,
    extract_meeting_summary,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _resample_16k(pcm: np.ndarray, sr: int) -> np.ndarray:
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32)
    if sr == 16000 or len(arr) == 0:
        return arr
    g = math.gcd(int(sr), 16000)
    return resample_poly(arr, 16000 // g, int(sr) // g).astype(np.float32)


@pytest.fixture()
def isolated_rt_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[Path, str], None, None]:
    test_core_root = tmp_path / "core_p8"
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

    data_dir = tmp_path / "studio_p8"
    monkeypatch.setenv("JARVIS_CORE_URL", core_url)
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("OMNIVOICE_EAGER_STARTUP", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    reset_studio_runtime()
    try:
        yield data_dir, core_url
    finally:
        rt = get_studio_runtime()
        rt.workers.shutdown_all()
        rt.resources.release_all_local(unload=False)
        reset_studio_runtime()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_diarization_overlap_summary_and_unknown_unit() -> None:
    """Verify turn overlap annotation, embedding separation, uncertainty labeling, and meeting intelligence."""
    turns = [
        DiarizationTurn(0.0, 2.0, "Speaker 1", "Speaker 1", 0.91, False, []),
        DiarizationTurn(1.5, 3.2, "Speaker 2", "Speaker 2", 0.89, False, []),
        DiarizationTurn(3.6, 4.1, "speaker_unknown", "speaker_unknown", 0.51, False, []),
    ]
    annotated = compute_turn_overlap(turns, min_overlap_s=0.1)
    assert annotated[0].overlap is True and annotated[0].overlapping_speakers == ["Speaker 1", "Speaker 2"]
    assert annotated[1].overlap is True and annotated[1].overlapping_speakers == ["Speaker 1", "Speaker 2"]
    assert annotated[2].raw_speaker == "speaker_unknown" and annotated[2].overlap is False

    # Acoustic embeddings discriminate distinct male vs female speech samples
    sample_f = STAGED_DIR / "tts" / "indic-tiny-tts-english" / "samples" / "female_1.wav"
    sample_m = STAGED_DIR / "tts" / "indic-tiny-tts-english" / "samples" / "male_1.wav"
    if sample_f.is_file() and sample_m.is_file():
        pf, srf = sf.read(str(sample_f), dtype="float32")
        pm, srm = sf.read(str(sample_m), dtype="float32")
        ef = _extract_speaker_embedding(_resample_16k(pf, srf)[:24000], 16000)
        em = _extract_speaker_embedding(_resample_16k(pm, srm)[:24000], 16000)
        ef2 = _extract_speaker_embedding(_resample_16k(pf, srf)[8000:32000], 16000)
        assert float(np.dot(ef, ef2)) > float(np.dot(ef, em))

    summary = extract_meeting_summary(
        [
            {"start_s": 0.0, "end_s": 2.0, "speaker": "Anurag", "text": "We agreed to freeze the schema today.", "overlap": False},
            {"start_s": 1.6, "end_s": 3.5, "speaker": "Priya", "text": "I will deliver the Phase 8 tests by Friday.", "overlap": True},
            {"start_s": 3.8, "end_s": 4.2, "speaker": "speaker_unknown", "text": "Right?", "overlap": False},
        ],
        duration_s=4.5,
    )
    assert summary["speaker_count"] == 2
    assert summary["unknown_turns"] == 1
    assert summary["overlap_turns"] == 1
    assert len(summary["action_items"]) == 1 and summary["action_items"][0]["speaker"] == "Priya"
    assert len(summary["decisions"]) == 1 and summary["decisions"][0]["speaker"] == "Anurag"
    assert len(summary["questions"]) == 1


def test_stereo_preservation_overlap_exports_and_human_rename(isolated_rt_env: tuple[Path, str], tmp_path: Path) -> None:
    """Stereo dual-channel recording must NOT collapse L+R; overlap, Core lease, exports & rename work end-to-end."""
    data_dir, _ = isolated_rt_env
    client = TestClient(app)
    rt = get_studio_runtime()

    # Ensure faster-whisper small and silero-vad + kokoro installed for offline synthesis + ASR
    rt.registry.install_model("studio/silero-vad-v5")
    rt.registry.install_model("studio/kokoro-int8-en")
    rt.registry.install_model("studio/qwen3-asr-0.6b-int8")

    # Synthesize Speaker Left & Speaker Right real speech clips
    s1 = rt.tts.synthesize(
        "We agreed to ship the release today.",
        voice_id="jarvis_warm_en",
        model_id="studio/kokoro-int8-en",
    )
    s2 = rt.tts.synthesize(
        "I will deliver the final report tomorrow.",
        voice_id="jarvis_calm_en",
        model_id="studio/kokoro-int8-en",
    )
    l_audio, l_sr = sf.read(s1["audio_path"], dtype="float32")
    r_audio, r_sr = sf.read(s2["audio_path"], dtype="float32")
    l16 = _resample_16k(l_audio, l_sr)
    r16 = _resample_16k(r_audio, r_sr)

    # Place L at [0.2s ..], R starting 1.2s earlier than end of L to create REAL stereo overlap!
    overlap_start = max(16000, len(l16) - int(1.0 * 16000))
    total_len = overlap_start + len(r16) + 8000
    stereo = np.zeros((total_len, 2), dtype=np.float32)
    stereo[3200 : 3200 + len(l16), 0] = l16
    stereo[overlap_start : overlap_start + len(r16), 1] = r16

    stereo_wav = tmp_path / "meeting_stereo.wav"
    sf.write(str(stereo_wav), stereo, 16000, subtype="PCM_16")

    r_diar = client.post(
        "/api/v1/diarize",
        json={
            "audio_path": str(stereo_wav),
            "asr_model_id": "studio/qwen3-asr-0.6b-int8",
            "channel_mode": "auto",
        },
    )
    assert r_diar.status_code == 200, r_diar.text
    res = r_diar.json()
    assert res["ok"] is True
    assert res["stereo_preserved"] is True
    assert res["diarization_backend"] == "stereo_channels"
    assert res["summary"]["speaker_count"] == 2
    assert res["summary"]["overlap_turns"] >= 1
    assert set(res["exports"].keys()) == {"json", "srt", "vtt", "md", "summary_md"}

    # Verify Core diarization lease was released cleanly (only warm ASR/TTS workers remain, unload clears all)
    assert all("diarization" not in str(l.get("model", "")) for l in rt.resources.list_leases())

    # Rename speakers to human names via PATCH endpoint and re-verify persisted exports
    did = res["diarization_id"]
    r_ren = client.patch(
        f"/api/v1/diarize/{did}/speakers",
        json={"speaker_map": {"Speaker 1": "Anurag", "Speaker 2": "Priya"}},
    )
    assert r_ren.status_code == 200, r_ren.text
    renamed = r_ren.json()
    spks = {seg["speaker"] for seg in renamed["segments"]}
    assert "Anurag" in spks and "Priya" in spks

    # Inspect exported SRT / VTT / Markdown / Summary Markdown content via GET /api/v1/diarize/{id}
    r_get = client.get(f"/api/v1/diarize/{did}")
    assert r_get.status_code == 200
    assert r_get.json()["speaker_map"] == {"Speaker 1": "Anurag", "Speaker 2": "Priya"}

    for fmt_key in ("srt", "vtt", "md", "summary_md"):
        uri = renamed["exports"][fmt_key]
        art_id = uri.split("/")[-1]
        dl = client.get(f"/api/v1/artifacts/{art_id}/download")
        assert dl.status_code == 200
        body = dl.text
        assert "Anurag" in body and "Priya" in body


def test_acoustic_multispeaker_job_cli_and_mcp(isolated_rt_env: tuple[Path, str], tmp_path: Path) -> None:
    """Exercise acoustic multi-speaker diarization on concatenated male/female clips + job + CLI + MCP."""
    data_dir, core_url = isolated_rt_env
    client = TestClient(app)
    rt = get_studio_runtime()
    rt.registry.install_model("studio/silero-vad-v5")
    rt.registry.install_model("studio/qwen3-asr-0.6b-int8")

    # Concatenate real Indic male & female clips on MONO channel: F -> pause -> M -> pause -> F
    pf, srf = sf.read(str(STAGED_DIR / "tts" / "indic-tiny-tts-english" / "samples" / "female_1.wav"), dtype="float32")
    pm, srm = sf.read(str(STAGED_DIR / "tts" / "indic-tiny-tts-english" / "samples" / "male_1.wav"), dtype="float32")
    f16 = _resample_16k(pf, srf)
    m16 = _resample_16k(pm, srm)
    gap = np.zeros(int(0.6 * 16000), dtype=np.float32)
    mono_meeting = np.concatenate([f16, gap, m16, gap, f16])
    mono_wav = tmp_path / "meeting_mono_multi.wav"
    sf.write(str(mono_wav), mono_meeting, 16000, subtype="PCM_16")

    # 1. Async diarize job submission & completion
    r_job = client.post(
        "/api/v1/jobs",
        json={
            "task_type": "diarize",
            "input": {"audio_path": str(mono_wav)},
            "parameters": {
                "asr_model_id": "studio/qwen3-asr-0.6b-int8",
                "diarization_backend": "acoustic_cluster",
                "num_speakers": 2,
                "channel_mode": "mono",
            },
        },
    )
    assert r_job.status_code == 200, r_job.text
    job_id = r_job.json()["job"]["job_id"]
    deadline = time.monotonic() + 90.0
    job_data: dict[str, Any] = {}
    while time.monotonic() < deadline:
        rj = client.get(f"/api/v1/jobs/{job_id}")
        job_data = rj.json()["job"]
        if job_data["status"] in {"COMPLETED", "FAILED", "CANCELLED"}:
            break
        time.sleep(0.25)
    assert job_data["status"] == "COMPLETED", job_data
    result = job_data["result"]
    assert result["diarization_backend"] == "acoustic_cluster"
    assert result["summary"]["speaker_count"] >= 2
    assert len(result["segments"]) >= 2

    # Release workers before CLI subprocess test
    rt.workers.shutdown_all()

    # 2. CLI `audio-studio diarize --audio ... --json`
    cli_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "studio.cli",
            "diarize",
            "--audio",
            str(mono_wav),
            "--model",
            "studio/qwen3-asr-0.6b-int8",
            "--num-speakers",
            "2",
            "--channel-mode",
            "mono",
            "--map",
            "Speaker 1=Host",
            "--json",
        ],
        cwd=str(AUDIO_ENGINE_ROOT / "backend"),
        env={
            **dict(sys.modules["os"].environ),
            "JARVIS_CORE_URL": core_url,
            "OMNIVOICE_DATA_DIR": str(data_dir),
            "HF_HUB_OFFLINE": "1",
        },
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert cli_res.returncode == 0, f"stdout={cli_res.stdout}\nstderr={cli_res.stderr}"
    cli_json = json.loads(cli_res.stdout)
    assert cli_json["ok"] is True
    assert cli_json["speaker_map"] == {"Speaker 1": "Host"}

    # 3. Official FastMCP `studio_diarize` & `studio_diarize_rename` bound to FastAPI ASGI app
    from mcp_server import create_mcp_server

    mcp_srv = create_mcp_server(app)

    async def _run_mcp() -> tuple[dict[str, Any], dict[str, Any]]:
        _, d_out = await mcp_srv.call_tool(
            "studio_diarize",
            {"audio_path": str(mono_wav), "num_speakers": 2, "channel_mode": "mono"},
        )
        _, r_out = await mcp_srv.call_tool(
            "studio_diarize_rename",
            {
                "diarization_id": d_out["diarization_id"],
                "speaker_map": {"Speaker 1": "Moderator", "Speaker 2": "Guest"},
            },
        )
        return d_out, r_out

    d_out, r_out = asyncio.run(_run_mcp())
    assert d_out["ok"] is True
    assert r_out["speaker_map"] == {"Speaker 1": "Moderator", "Speaker 2": "Guest"}
    rt.workers.shutdown_all()
    assert rt.resources.list_leases() == []


def test_neural_wespeaker_diarization_multispeaker_der_jer_and_overlap(
    isolated_rt_env: tuple[Path, str], tmp_path: Path
) -> None:
    """Validate Silero VAD + WeSpeaker ResNet34 LM neural diarizer on 2, 3, 4 real speakers + overlap."""
    from studio.diarization import evaluate_diarization

    corpus_dir = JARVIS_ROOT / "workspaces" / "audio-engine" / "test_corpus" / "indian_english"
    clips = [corpus_dir / f"nptel_{idx:03d}.wav" for idx in (0, 1, 2, 4)]
    assert all(p.is_file() for p in clips)

    rt = get_studio_runtime()
    gap = np.zeros(int(0.45 * 16000), dtype=np.float32)

    waves: list[np.ndarray] = []
    for p in clips:
        raw, sr = sf.read(str(p), dtype="float32")
        w = _resample_16k(raw, sr)
        waves.append(w[: min(len(w), 16000 * 5)])

    # 1. 3-speaker annotated Indian English meeting (A -> B -> C -> A)
    ref_turns: list[tuple[float, float, str]] = []
    chunks: list[np.ndarray] = []
    cur = 0.0
    for idx, label in ((0, "Ref_A"), (1, "Ref_B"), (2, "Ref_C"), (0, "Ref_A")):
        w = waves[idx]
        dur = len(w) / 16000.0
        ref_turns.append((cur, cur + dur, label))
        chunks.append(w)
        chunks.append(gap)
        cur += dur + 0.45

    mix_3spk = tmp_path / "real_3spk_nptel.wav"
    sf.write(str(mix_3spk), np.concatenate(chunks), 16000, subtype="PCM_16")

    res3 = rt.diarization.diarize(
        audio_path=str(mix_3spk),
        asr_model_id="studio/qwen3-asr-0.6b-int8",
        diarization_backend="neural_wespeaker",
        cluster_threshold=0.45,
        export_formats=["json"],
    )
    assert res3["ok"] is True
    assert res3["diarization_backend"] == "neural_wespeaker"
    metrics3 = evaluate_diarization(ref_turns, res3["turns"])
    assert metrics3["ref_speaker_count"] == 3
    assert metrics3["hyp_speaker_count"] == 3, f"Expected 3 speakers, got {metrics3}"
    assert metrics3["der"] < 0.25, f"DER too high: {metrics3}"
    assert metrics3["jer"] < 0.30, f"JER too high: {metrics3}"

    # 2. 4-speaker test with explicit upper bound
    chunks4: list[np.ndarray] = []
    ref4: list[tuple[float, float, str]] = []
    cur = 0.0
    for idx in range(4):
        w = waves[idx]
        dur = len(w) / 16000.0
        ref4.append((cur, cur + dur, f"Ref_{idx}"))
        chunks4.append(w)
        chunks4.append(gap)
        cur += dur + 0.45
    mix_4spk = tmp_path / "real_4spk_nptel.wav"
    sf.write(str(mix_4spk), np.concatenate(chunks4), 16000, subtype="PCM_16")
    res4 = rt.diarization.diarize(
        audio_path=str(mix_4spk),
        asr_model_id="studio/qwen3-asr-0.6b-int8",
        diarization_backend="neural_wespeaker",
        cluster_threshold=0.45,
        export_formats=["json"],
    )
    metrics4 = evaluate_diarization(ref4, res4["turns"])
    assert metrics4["hyp_speaker_count"] == 4, f"Expected 4 speakers, got {metrics4}"
    assert metrics4["der"] < 0.30, f"4-spk DER too high: {metrics4}"

    # 3. Overlapping 2-speaker speech test (Spk0 leads -> simultaneous barge-in overlap -> Spk1 finishes)
    sp0 = waves[0][: 16000 * 4]
    sp1 = waves[1][: 16000 * 4]
    ov_audio = np.zeros(int(16000 * 6.5), dtype=np.float32)
    ov_audio[: len(sp0)] += sp0
    ov_audio[int(2.2 * 16000) : int(2.2 * 16000) + len(sp1)] += sp1
    ov_wav = tmp_path / "real_overlap_nptel.wav"
    sf.write(str(ov_wav), np.clip(ov_audio, -1.0, 1.0), 16000, subtype="PCM_16")
    res_ov = rt.diarization.diarize(
        audio_path=str(ov_wav),
        asr_model_id="studio/qwen3-asr-0.6b-int8",
        diarization_backend="neural_wespeaker",
        num_speakers=2,
        export_formats=["json"],
    )
    turn_speakers = {t["speaker"] for t in res_ov["turns"] if t["speaker"] != "speaker_unknown"}
    assert len(turn_speakers) == 2
    assert any(t.get("confidence", 0.0) > 0.35 for t in res_ov["turns"])
    rt.workers.shutdown_all()
    assert rt.resources.list_leases() == []
