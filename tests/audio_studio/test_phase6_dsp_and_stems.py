"""Exhaustive Phase 6 tests: float32 DSP profiles, LUFS/true-peak QC, spectral denoise, time stretch, A/B bypass, stems, CLI, MCP."""

from __future__ import annotations

import asyncio
import hashlib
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
from studio.dsp import DSP_PROFILES, measure_audio_qc  # noqa: E402
from studio.errors import StudioError  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def isolated_dsp_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[Path, str], None, None]:
    test_core_root = tmp_path / "core_p6"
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

    data_dir = tmp_path / "studio_p6"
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


def test_dsp_qc_loudness_true_peak_and_no_reverb_unit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(tmp_path / "dsp_unit"))
    reset_studio_runtime()
    rt = get_studio_runtime()

    # Speech-like signal with DC offset, low rumble (35 Hz), noise floor, and a sharp hot peak
    sr = 24000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    sig = 0.04 * np.sin(2 * np.pi * 240 * t) + 0.03 * np.sin(2 * np.pi * 480 * t)
    sig += 0.02 * np.sin(2 * np.pi * 35 * t) + 0.08  # rumble + DC offset
    sig[sr] = 1.4  # hot transient spike above 0 dBFS
    src_wav = tmp_path / "hot_dc.wav"
    sf.write(str(src_wav), sig, sr, subtype="FLOAT")

    raw_qc = measure_audio_qc(sig, sr)
    assert raw_qc["dc_offset"] > 0.05
    assert raw_qc["true_peak_dbtp"] > 0.0

    # Zero-reverb check on all speech profiles
    for prof_name in ("conversation", "narration", "dubbing", "meeting"):
        assert DSP_PROFILES[prof_name]["reverb"] is None

    res = rt.dsp.process_audio(audio_path=str(src_wav), profile="conversation")
    assert res["ok"] is True
    out_qc = res["output_qc"]
    assert out_qc["nan_count"] == 0 and out_qc["inf_count"] == 0
    assert out_qc["dc_offset"] < 1e-3
    assert out_qc["true_peak_dbtp"] <= -1.49
    assert -20.0 <= out_qc["lufs_integrated"] <= -13.0

    with pytest.raises(StudioError) as bad_prof:
        rt.dsp.process_audio(audio_path=str(src_wav), profile="nonexistent_prof")
    assert bad_prof.value.error_code == "invalid_dsp_profile"
    reset_studio_runtime()


def test_nondestructive_ab_bypass_cache_stereo_and_tempo(isolated_dsp_env: tuple[Path, str], tmp_path: Path) -> None:
    client = TestClient(app)
    sample_wav = STAGED_DIR / "tts" / "indic-tiny-tts-english" / "samples" / "female_1.wav"
    orig_pcm, orig_sr = sf.read(str(sample_wav), dtype="float32")
    stereo_path = tmp_path / "stereo_src.wav"
    sf.write(str(stereo_path), np.stack([orig_pcm, orig_pcm * 0.9], axis=1), orig_sr, subtype="FLOAT")

    with stereo_path.open("rb") as fh:
        up = client.post("/api/v1/artifacts/upload?kind=source_audio", files={"file": ("stereo.wav", fh, "audio/wav")})
    assert up.status_code == 200
    src_id = up.json()["artifact"]["artifact_id"]
    src_file = get_studio_runtime().artifacts.resolve_artifact_path(src_id)
    src_sha_before = hashlib.sha256(src_file.read_bytes()).hexdigest()

    # 1. Enhance with narration -> mono downmix, mastered LUFS/TP, provenance parent_ids intact
    r1 = client.post("/api/v1/enhance", json={"artifact_id": src_id, "profile": "narration"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["ok"] is True
    assert d1["output_qc"]["channels"] == 1
    assert d1["output_qc"]["true_peak_dbtp"] <= -0.99
    assert src_sha_before == hashlib.sha256(src_file.read_bytes()).hexdigest()

    # Check derived artifact lineage
    der_id = d1["artifact_uris"][0].split("/")[-1]
    der_art = client.get(f"/api/v1/artifacts/{der_id}").json()["artifact"]
    assert src_id in der_art["parent_ids"]
    assert len(der_art["processing_graph"]) >= 2

    # 2. Repeat exact call -> hits dsp_renders cache (`cache_hit=True`)
    r2 = client.post("/api/v1/enhance", json={"artifact_id": src_id, "profile": "narration"})
    assert r2.status_code == 200
    assert r2.json()["cache_hit"] is True

    # 3. A/B Bypass mode preserves stereo channels and bypasses coloring from original source
    r_byp = client.post("/api/v1/enhance", json={"artifact_id": src_id, "profile": "music", "bypass": True})
    assert r_byp.status_code == 200
    assert r_byp.json()["bypass"] is True
    assert r_byp.json()["output_qc"]["channels"] == 2
    assert "bypass_passthrough" in r_byp.json()["stages_applied"]

    # 4. Stereo music mastering preserves stereo channels
    r_mus = client.post("/api/v1/enhance", json={"artifact_id": src_id, "profile": "music"})
    assert r_mus.status_code == 200
    assert r_mus.json()["output_qc"]["channels"] == 2

    # 5. Time-stretch via ffmpeg atempo (1.25x faster) scales duration ~0.8x accurately
    r_fast = client.post(
        "/api/v1/enhance",
        json={"artifact_id": src_id, "profile": "dubbing", "params": {"tempo_ratio": 1.25}},
    )
    assert r_fast.status_code == 200
    expected_dur = len(orig_pcm) / float(orig_sr) / 1.25
    actual_dur = r_fast.json()["output_qc"]["duration_s"]
    assert abs(actual_dur - expected_dur) < 0.3


def test_dsp_api_job_cli_mcp_and_stems_contract(
    isolated_dsp_env: tuple[Path, str], tmp_path: Path
) -> None:
    data_dir, _ = isolated_dsp_env
    client = TestClient(app)
    sample_wav = STAGED_DIR / "tts" / "indic-tiny-tts-english" / "samples" / "male_1.wav"

    # 1. QC endpoint
    r_qc = client.post("/api/v1/dsp/qc", json={"audio_path": str(sample_wav)})
    assert r_qc.status_code == 200 and r_qc.json()["qc"]["ok"] is True

    # 2. Async enhance job
    r_job = client.post(
        "/api/v1/jobs",
        json={
            "task_type": "enhance",
            "input": {"audio_path": str(sample_wav)},
            "parameters": {"profile": "conversation"},
        },
    )
    assert r_job.status_code == 200
    jid = r_job.json()["job"]["job_id"]
    for _ in range(80):
        j = client.get(f"/api/v1/jobs/{jid}").json()["job"]
        if j["status"] in {"COMPLETED", "FAILED"}:
            break
        time.sleep(0.05)
    assert j["status"] == "COMPLETED"
    assert len(j["artifact_uris"]) == 1

    # 3. CLI `enhance --json`
    cli_env = dict(os.environ)
    cli_env["OMNIVOICE_DATA_DIR"] = str(data_dir)
    proc_cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.studio.cli",
            "enhance",
            "--audio",
            str(sample_wav),
            "--profile",
            "narration",
            "--json",
        ],
        cwd=str(AUDIO_ENGINE_ROOT),
        env=cli_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert json.loads(proc_cli.stdout)["ok"] is True

    # 4. Official MCP `studio_audio_enhance`
    mcp_srv = create_mcp_server(app)

    async def _run_mcp() -> None:
        _, meta = await mcp_srv.call_tool(
            "studio_audio_enhance",
            {"audio_path": str(sample_wav), "profile": "meeting"},
        )
        assert meta["ok"] is True and meta["profile"] == "meeting"

    asyncio.run(_run_mcp())

    # 5. Real Demucs htdemucs stem separation pipeline + Core lease verification (zero mock models)
    short_clip = tmp_path / "stem_in.wav"
    pcm, sr = sf.read(str(sample_wav), dtype="float32")
    sf.write(str(short_clip), pcm[:sr], sr, subtype="FLOAT")

    stems_resp = client.post(
        "/api/v1/stems/separate",
        json={"audio_path": str(short_clip), "model_name": "htdemucs", "device": "cpu"},
    )
    assert stems_resp.status_code == 200, stems_resp.text
    sd = stems_resp.json()
    assert sd["ok"] is True
    assert sd["lease_id"].startswith("lease-")
    assert {"drums", "bass", "other", "vocals", "instrumental"}.issubset(sd["stems"].keys())
    assert len(sd["artifact_uris"]) == 5
    for stem_info in sd["stems"].values():
        sp = Path(stem_info["path"])
        assert sp.is_file() and sp.stat().st_size > 1000
    # Verify Core lease released cleanly afterwards
    assert get_studio_runtime().resources.list_leases() == []


def test_gtcrn_raw_vs_mastered_and_multi_noise_enhancement(
    isolated_dsp_env: tuple[Path, str], tmp_path: Path
) -> None:
    """Verify raw GTCRN separation from mastering and positive SI-SNR/SNR gains on stationary/pink noise."""
    from studio.dsp import classify_dsp_stages, compute_enhancement_metrics

    rt = get_studio_runtime()
    clean_wav = STAGED_DIR / "tts" / "indic-tiny-tts-english" / "samples" / "male_1.wav"
    clean, sr = sf.read(str(clean_wav), dtype="float32")
    if clean.ndim > 1:
        clean = clean[:, 0]
    clean = clean[: min(len(clean), sr * 3)]

    rng = np.random.default_rng(42)
    rms_c = float(np.sqrt(np.mean(clean.astype(np.float64) ** 2))) + 1e-12

    for noise_kind, snr_db in (("white", 5.0), ("white", 10.0), ("pink", 5.0)):
        raw_noise = rng.standard_normal(len(clean)).astype(np.float64)
        if noise_kind == "pink":
            # 1/f spectral shaping via cumulative damped filter
            raw_noise = np.cumsum(raw_noise)
            raw_noise = raw_noise - np.linspace(raw_noise[0], raw_noise[-1], len(raw_noise))
        raw_noise /= float(np.sqrt(np.mean(raw_noise**2))) + 1e-12
        noise_scale = rms_c / (10.0 ** (snr_db / 20.0))
        noisy = (clean + noise_scale * raw_noise).astype(np.float32)

        noisy_wav = tmp_path / f"noisy_{noise_kind}_{int(snr_db)}.wav"
        sf.write(str(noisy_wav), noisy, sr, subtype="FLOAT")

        raw_res = rt.dsp.process_audio(audio_path=str(noisy_wav), profile="denoise_raw")
        assert raw_res["ok"] is True
        assert any("gtcrn_neural_denoise" in s for s in raw_res["stages_applied"])
        assert set(raw_res["stage_categories"].keys()) == {"denoising"}
        raw_out, _ = sf.read(str(raw_res["output_path"]), dtype="float32")
        m_raw = compute_enhancement_metrics(clean, noisy, raw_out, sr)
        assert m_raw["sisnr_gain_db"] > 2.5, f"{noise_kind}@{snr_db}dB raw metrics={m_raw}"
        assert m_raw["snr_gain_db"] > 2.5

    # Full narration profile preserves independent raw_denoised artifact + categorized graph
    noisy_10 = tmp_path / "noisy_white_10.wav"
    mast_res = rt.dsp.process_audio(audio_path=str(noisy_10), profile="narration")
    assert mast_res["ok"] is True
    assert mast_res["raw_denoised_path"] and Path(mast_res["raw_denoised_path"]).is_file()
    assert mast_res["raw_denoised_artifact_uri"]
    cats = classify_dsp_stages(mast_res["stages_applied"])
    assert "denoising" in cats
    assert "loudness_normalization" in cats
    assert "mastering" in cats
