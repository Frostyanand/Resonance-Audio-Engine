"""Non-destructive float32 audio DSP, task profiles, loudness/true-peak QC, and stem separation."""

from __future__ import annotations

import io
import math
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt, stft, istft

from .artifacts import ArtifactStore
from .cache import StudioCacheManager, build_cache_key
from .errors import StudioError
from .paths import StudioPaths
from .resource_adapter import LeaseRequest, ResourceManager
from .vad import _find_ffmpeg_exe

DSP_PROFILES: dict[str, dict[str, Any]] = {
    "conversation": {
        "description": "Zero-reverb real-time speech clarity",
        "highpass_hz": 85.0,
        "denoise_strength": 0.85,
        "target_lufs": -16.0,
        "true_peak_db": -1.5,
        "compressor": {"threshold_db": -18.0, "ratio": 2.2, "attack_ms": 8.0, "release_ms": 110.0},
        "reverb": None,
        "preserve_stereo": False,
    },
    "narration": {
        "description": "Broadcast/ACX clean voice mastering without artificial reverb",
        "highpass_hz": 75.0,
        "denoise_strength": 0.85,
        "target_lufs": -16.0,
        "true_peak_db": -1.0,
        "compressor": {"threshold_db": -19.0, "ratio": 2.6, "attack_ms": 10.0, "release_ms": 130.0},
        "reverb": None,
        "preserve_stereo": False,
    },
    "dubbing": {
        "description": "Dialogue presence + strict true-peak cap for picture mix",
        "highpass_hz": 90.0,
        "denoise_strength": 0.8,
        "target_lufs": -16.0,
        "true_peak_db": -1.0,
        "compressor": {"threshold_db": -17.0, "ratio": 2.8, "attack_ms": 6.0, "release_ms": 95.0},
        "reverb": None,
        "preserve_stereo": False,
    },
    "meeting": {
        "description": "Room noise & low-end rumble suppression for multi-talker capture",
        "highpass_hz": 95.0,
        "denoise_strength": 0.9,
        "target_lufs": -16.0,
        "true_peak_db": -1.5,
        "compressor": {"threshold_db": -20.0, "ratio": 2.5, "attack_ms": 5.0, "release_ms": 100.0},
        "reverb": None,
        "preserve_stereo": True,
    },
    "denoise_raw": {
        "description": "Pure neural GTCRN denoising without filtering, compression, or loudness mastering",
        "highpass_hz": 0.0,
        "denoise_strength": 1.0,
        "target_lufs": None,
        "true_peak_db": None,
        "compressor": None,
        "reverb": None,
        "preserve_stereo": False,
    },
    "music": {
        "description": "Stereo-preserving transparent dynamic mastering",
        "highpass_hz": 30.0,
        "denoise_strength": 0.0,
        "target_lufs": -14.0,
        "true_peak_db": -1.0,
        "compressor": {"threshold_db": -12.0, "ratio": 1.6, "attack_ms": 20.0, "release_ms": 180.0},
        "reverb": None,
        "preserve_stereo": True,
    },
    "raw": {
        "description": "Bit-clean float32 passthrough (bypass)",
        "highpass_hz": 0.0,
        "denoise_strength": 0.0,
        "target_lufs": None,
        "true_peak_db": None,
        "compressor": None,
        "reverb": None,
        "preserve_stereo": True,
    },
}


def _ensure_2d(samples: np.ndarray) -> np.ndarray:
    """Return `(channels, frames)` float32 array."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        return arr[np.newaxis, :]
    if arr.shape[0] < arr.shape[1] and arr.shape[0] <= 8:
        return arr
    return arr.T.copy()


def _to_soundfile_shape(ch_frames: np.ndarray) -> np.ndarray:
    """Return `(frames,)` for mono or `(frames, channels)` for multi-channel soundfile write."""
    if ch_frames.shape[0] == 1:
        return ch_frames[0]
    return ch_frames.T.copy()


def measure_audio_qc(samples: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Compute NaN/Inf check, DC offset, RMS dBFS, 4x oversampled True Peak dBTP, K-weighted LUFS, and clipping."""
    arr2d = _ensure_2d(samples)
    if arr2d.shape[1] == 0:
        return {
            "ok": False,
            "error": "empty_audio",
            "duration_s": 0.0,
            "sample_rate": int(sample_rate),
            "channels": int(arr2d.shape[0]),
            "nan_count": 0,
            "inf_count": 0,
        }

    nan_count = int(np.count_nonzero(np.isnan(arr2d)))
    inf_count = int(np.count_nonzero(np.isinf(arr2d)))
    clean = np.nan_to_num(arr2d, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)

    dc_offset = float(np.max(np.abs(np.mean(clean, axis=1))))
    sample_peak = float(np.max(np.abs(clean)))
    clipped_samples = int(np.count_nonzero(np.abs(clean) >= 0.999))
    clipped_ratio = float(clipped_samples / clean.size)

    # 4x oversampled True Peak measurement
    tp_peaks = [sample_peak]
    for ch in clean:
        up = resample_poly(ch, 4, 1)
        tp_peaks.append(float(np.max(np.abs(up))))
    true_peak = max(tp_peaks)
    true_peak_dbtp = round(20.0 * math.log10(max(1e-9, true_peak)), 2)

    rms = float(np.sqrt(np.mean(clean**2)))
    rms_dbfs = round(20.0 * math.log10(max(1e-9, rms)), 2)
    crest_db = round(20.0 * math.log10(max(1e-9, true_peak) / max(1e-9, rms)), 2)

    # BS.1770 approximate K-weighting high-shelf filter for integrated LUFS
    try:
        sos = butter(2, 120.0 / max(400.0, sample_rate / 2.0), btype="highpass", output="sos")
        k_sig = sosfilt(sos, clean, axis=1)
        mean_pow = float(np.mean(np.sum(k_sig**2, axis=0) / max(1, clean.shape[0])))
        lufs_est = round(-0.691 + 10.0 * math.log10(max(1e-10, mean_pow)), 2)
    except Exception:
        lufs_est = round(rms_dbfs - 0.7, 2)

    return {
        "ok": (nan_count == 0 and inf_count == 0),
        "sample_rate": int(sample_rate),
        "channels": int(arr2d.shape[0]),
        "duration_s": round(arr2d.shape[1] / float(sample_rate), 3),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "dc_offset": round(dc_offset, 6),
        "sample_peak": round(sample_peak, 5),
        "true_peak_dbtp": true_peak_dbtp,
        "rms_dbfs": rms_dbfs,
        "lufs_integrated": lufs_est,
        "crest_factor_db": crest_db,
        "clipped_samples": clipped_samples,
        "clipped_ratio": round(clipped_ratio, 6),
    }


_GTCRN_DENOISER_LOCK = threading.Lock()
_GTCRN_DENOISER_CACHE: dict[str, Any] = {}


def clear_gtcrn_cache() -> int:
    """Release cached GTCRN denoiser instances (e.g. during runtime reset)."""
    with _GTCRN_DENOISER_LOCK:
        count = len(_GTCRN_DENOISER_CACHE)
        _GTCRN_DENOISER_CACHE.clear()
        return count


def _get_gtcrn_denoiser(onnx_path: Path, provider: str = "cpu") -> Any:
    """Return a cached sherpa_onnx GTCRN denoiser instance."""
    key = f"{onnx_path.resolve()}::{provider}"
    with _GTCRN_DENOISER_LOCK:
        cached = _GTCRN_DENOISER_CACHE.get(key)
        if cached is not None:
            return cached
        import sherpa_onnx

        cfg = sherpa_onnx.OfflineSpeechDenoiserConfig(
            model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=str(onnx_path)),
                num_threads=2,
                provider=provider,
            )
        )
        inst = sherpa_onnx.OfflineSpeechDenoiser(cfg)
        _GTCRN_DENOISER_CACHE[key] = inst
        return inst


def _neural_gtcrn_denoise(
    ch_frames: np.ndarray,
    sample_rate: int,
    onnx_path: Path,
    strength: float,
) -> tuple[np.ndarray, bool]:
    """Run real GTCRN neural speech denoising ONNX model via sherpa_onnx (wet/dry blend by strength)."""
    s = max(0.0, min(1.0, float(strength)))
    if s <= 0.01 or not onnx_path.is_file():
        return ch_frames, False
    try:
        from scipy.signal import resample_poly

        denoiser = _get_gtcrn_denoiser(onnx_path, provider="cpu")
        target_sr = int(denoiser.sample_rate)
        out = np.empty_like(ch_frames, dtype=np.float32)
        for idx in range(ch_frames.shape[0]):
            sig = ch_frames[idx]
            if int(sample_rate) != target_sr and len(sig) > 0:
                g = math.gcd(int(sample_rate), target_sr)
                work = resample_poly(sig, target_sr // g, int(sample_rate) // g).astype(np.float32)
            else:
                work = sig.astype(np.float32)
            res = denoiser(work, target_sr)
            clean_arr = np.asarray(res.samples, dtype=np.float32)
            if int(res.sample_rate) != int(sample_rate) and len(clean_arr) > 0:
                g2 = math.gcd(int(sample_rate), int(res.sample_rate))
                clean_arr = resample_poly(clean_arr, int(sample_rate) // g2, int(res.sample_rate) // g2).astype(np.float32)
            if len(clean_arr) > len(sig):
                clean_arr = clean_arr[: len(sig)]
            elif len(clean_arr) < len(sig):
                clean_arr = np.pad(clean_arr, (0, len(sig) - len(clean_arr)))
            out[idx] = ((1.0 - s) * sig + s * clean_arr).astype(np.float32)
        return out, True
    except Exception:
        return ch_frames, False


def _stage_category(stage_name: str) -> str:
    low = str(stage_name).lower()
    if "denoise" in low:
        return "denoising"
    if "highpass" in low or "filter" in low:
        return "filtering"
    if "compressor" in low:
        return "compression"
    if "time_stretch" in low:
        return "time_stretch"
    if "lufs_normalize" in low or "loudness_gain" in low:
        return "loudness_normalization"
    if "true_peak_limit" in low or "limiter" in low:
        return "mastering"
    if "bypass" in low:
        return "passthrough"
    return "enhancement"


def classify_dsp_stages(stages_applied: list[str]) -> dict[str, list[str]]:
    """Group applied stage labels into distinct DSP operational categories."""
    grouped: dict[str, list[str]] = {}
    for stage_name in stages_applied:
        cat = _stage_category(stage_name)
        grouped.setdefault(cat, []).append(stage_name)
    return grouped


def compute_enhancement_metrics(
    clean_samples: np.ndarray,
    noisy_samples: np.ndarray,
    enhanced_samples: np.ndarray,
    sample_rate: int,
) -> dict[str, Any]:
    """Compute objective enhancement quality metrics (SNR, SI-SNR, spectral convergence, optional STOI)."""
    clean_1d = _ensure_2d(clean_samples)[0].astype(np.float64)
    noisy_1d = _ensure_2d(noisy_samples)[0].astype(np.float64)
    enh_1d = _ensure_2d(enhanced_samples)[0].astype(np.float64)
    n = min(len(clean_1d), len(noisy_1d), len(enh_1d))
    if n < 256:
        raise StudioError("Audio too short for enhancement evaluation", error_code="audio_too_short", stage="dsp", status_code=400)
    c = clean_1d[:n]
    x = noisy_1d[:n]
    y = enh_1d[:n]

    def _snr(ref: np.ndarray, est: np.ndarray) -> float:
        noise = est - ref
        p_ref = float(np.sum(ref * ref)) + 1e-12
        p_err = float(np.sum(noise * noise)) + 1e-12
        return float(10.0 * math.log10(p_ref / p_err))

    def _sisnr(ref: np.ndarray, est: np.ndarray) -> float:
        r0 = ref - np.mean(ref)
        e0 = est - np.mean(est)
        dot = float(np.dot(e0, r0))
        s_target = (dot / (float(np.dot(r0, r0)) + 1e-12)) * r0
        e_noise = e0 - s_target
        p_t = float(np.sum(s_target * s_target)) + 1e-12
        p_n = float(np.sum(e_noise * e_noise)) + 1e-12
        return float(10.0 * math.log10(p_t / p_n))

    def _spec_conv(ref: np.ndarray, est: np.ndarray) -> float:
        nperseg = min(512, len(ref))
        _, _, z_ref = stft(ref, fs=sample_rate, nperseg=nperseg, noverlap=nperseg // 2)
        _, _, z_est = stft(est, fs=sample_rate, nperseg=nperseg, noverlap=nperseg // 2)
        m_ref = np.abs(z_ref)
        m_est = np.abs(z_est)
        denom = float(np.linalg.norm(m_ref)) + 1e-12
        return float(np.linalg.norm(m_ref - m_est) / denom)

    in_snr = _snr(c, x)
    out_snr = _snr(c, y)
    in_sisnr = _sisnr(c, x)
    out_sisnr = _sisnr(c, y)
    in_sc = _spec_conv(c, x)
    out_sc = _spec_conv(c, y)

    out: dict[str, Any] = {
        "ok": True,
        "sample_rate": int(sample_rate),
        "samples_evaluated": int(n),
        "input_snr_db": round(in_snr, 3),
        "output_snr_db": round(out_snr, 3),
        "snr_gain_db": round(out_snr - in_snr, 3),
        "input_sisnr_db": round(in_sisnr, 3),
        "output_sisnr_db": round(out_sisnr, 3),
        "sisnr_gain_db": round(out_sisnr - in_sisnr, 3),
        "input_spectral_convergence": round(in_sc, 4),
        "output_spectral_convergence": round(out_sc, 4),
        "spectral_improvement": round(in_sc - out_sc, 4),
        "stoi_available": False,
    }
    try:
        from pystoi import stoi  # type: ignore

        in_stoi = float(stoi(c, x, sample_rate, extended=False))
        out_stoi = float(stoi(c, y, sample_rate, extended=False))
        out["stoi_available"] = True
        out["input_stoi"] = round(in_stoi, 4)
        out["output_stoi"] = round(out_stoi, 4)
        out["stoi_gain"] = round(out_stoi - in_stoi, 4)
    except Exception:
        pass
    return out


def _spectral_speech_denoise(ch_frames: np.ndarray, sample_rate: int, strength: float) -> np.ndarray:
    """Gentle Wiener spectral attenuation preserving speech formants cleanly in float32."""
    s = max(0.0, min(1.0, float(strength)))
    if s <= 0.01 or ch_frames.shape[1] < 512:
        return ch_frames

    nperseg = min(512, ch_frames.shape[1])
    out = np.empty_like(ch_frames, dtype=np.float32)
    for idx in range(ch_frames.shape[0]):
        sig = ch_frames[idx]
        _, _, zxx = stft(sig, fs=sample_rate, nperseg=nperseg, noverlap=nperseg // 2)
        mag = np.abs(zxx)
        phase = np.angle(zxx)
        # Stationary noise floor estimated from 15th percentile per frequency bin
        noise_mag = np.percentile(mag, 15, axis=1, keepdims=True)
        snr = np.maximum(0.0, (mag / (noise_mag + 1e-8)) - 1.0)
        gain = (snr / (snr + (1.25 * s))) ** 1.0
        gain = np.maximum(1.0 - 0.85 * s, gain)
        cleaned = mag * gain * np.exp(1j * phase)
        _, rec = istft(cleaned, fs=sample_rate, nperseg=nperseg, noverlap=nperseg // 2)
        rec32 = rec[: len(sig)].astype(np.float32)
        if len(rec32) < len(sig):
            rec32 = np.pad(rec32, (0, len(sig) - len(rec32)))
        out[idx] = rec32
    return out


def _apply_pedalboard_stage(ch_frames: np.ndarray, sample_rate: int, cfg: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    """Run Spotify Pedalboard filters + compressor + optional safe limiter."""
    from services.audio_dsp import _pedalboard_loadable

    stages: list[str] = []
    if not _pedalboard_loadable():
        return ch_frames, stages

    import pedalboard

    plugins: list[Any] = []
    hp = float(cfg.get("highpass_hz") or 0.0)
    if hp > 10.0:
        plugins.append(pedalboard.HighpassFilter(cutoff_frequency_hz=hp))
        stages.append(f"pedalboard.HighpassFilter({hp}Hz)")

    comp = cfg.get("compressor")
    if isinstance(comp, dict):
        plugins.append(
            pedalboard.Compressor(
                threshold_db=float(comp.get("threshold_db", -18.0)),
                ratio=float(comp.get("ratio", 2.2)),
                attack_ms=float(comp.get("attack_ms", 8.0)),
                release_ms=float(comp.get("release_ms", 110.0)),
            )
        )
        stages.append(f"pedalboard.Compressor(ratio={comp.get('ratio', 2.2)})")

    if not plugins:
        return ch_frames, stages

    board = pedalboard.Pedalboard(plugins)
    processed = board(ch_frames.astype(np.float32), float(sample_rate))
    return np.asarray(processed, dtype=np.float32), stages


def _normalize_lufs_and_true_peak(
    ch_frames: np.ndarray,
    sample_rate: int,
    *,
    target_lufs: float | None,
    true_peak_db: float | None,
) -> tuple[np.ndarray, list[str]]:
    """Normalize loudness towards target LUFS cleanly and enforce true-peak ceiling <= `true_peak_db`."""
    arr = ch_frames.astype(np.float32).copy()
    stages: list[str] = []

    def _soft_limit_peaks(sig: np.ndarray, ceiling: float) -> np.ndarray:
        knee = ceiling * 0.9
        abs_s = np.abs(sig)
        over = abs_s > knee
        if not np.any(over):
            return sig
        res = sig.copy()
        excess = abs_s[over] - knee
        room = max(1e-5, ceiling - knee)
        res[over] = np.sign(sig[over]) * (knee + room * np.tanh(excess / room))
        return res

    ceiling_lin = (10.0 ** (float(true_peak_db) / 20.0)) if true_peak_db is not None else None

    for pass_idx in range(2):
        qc_cur = measure_audio_qc(arr, sample_rate)
        if target_lufs is not None and qc_cur.get("rms_dbfs", -120.0) > -65.0:
            gain_db = float(target_lufs) - float(qc_cur["lufs_integrated"])
            if abs(gain_db) >= 0.25:
                gain_db = max(-24.0, min(24.0, gain_db))
                arr = (arr * (10.0 ** (gain_db / 20.0))).astype(np.float32)
                if pass_idx == 0:
                    stages.append(f"loudness_gain({gain_db:+.2f}dB->target={target_lufs}LUFS)")
        if ceiling_lin is not None and ceiling_lin > 0:
            arr = _soft_limit_peaks(arr, ceiling_lin)

    if ceiling_lin is not None and ceiling_lin > 0:
        # Final 4x oversampled inter-sample true-peak safety guard
        tp_list = [float(np.max(np.abs(arr)))]
        for ch in arr:
            tp_list.append(float(np.max(np.abs(resample_poly(ch, 4, 1)))))
        cur_tp = max(tp_list)
        if cur_tp > ceiling_lin:
            arr = (arr * (ceiling_lin / cur_tp)).astype(np.float32)
        stages.append(f"true_peak_limit(tp<={true_peak_db}dBTP)")

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return arr, stages


def _time_stretch_ffmpeg(ch_frames: np.ndarray, sample_rate: int, tempo_ratio: float) -> np.ndarray:
    """Adjust speaking rate/duration cleanly using ffmpeg `atempo` chains (0.5x - 2.0x)."""
    ratio = max(0.5, min(2.0, float(tempo_ratio)))
    if abs(ratio - 1.0) < 0.005:
        return ch_frames
    ff = _find_ffmpeg_exe()
    if not ff:
        raise StudioError("ffmpeg required for tempo time-stretching", error_code="ffmpeg_unavailable", stage="dsp", retryable=False, status_code=500)
    with tempfile.TemporaryDirectory(prefix="studio_tempo_") as tmp:
        inp = Path(tmp) / "in.wav"
        out = Path(tmp) / "out.wav"
        sf.write(str(inp), _to_soundfile_shape(ch_frames), sample_rate, subtype="FLOAT")
        proc = subprocess.run(
            [ff, "-y", "-i", str(inp), "-filter:a", f"atempo={ratio:.4f}", "-c:a", "pcm_f32le", str(out)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not out.is_file():
            raise StudioError(f"ffmpeg atempo failed: {proc.stderr[-200:]}", error_code="dsp_tempo_failed", stage="dsp", retryable=False, status_code=500)
        stretched, _ = sf.read(str(out), dtype="float32")
        return _ensure_2d(stretched)


class StudioDspService:
    """Non-destructive Audio Studio DSP processor and Demucs stem separator."""

    def __init__(
        self,
        paths: StudioPaths,
        cache: StudioCacheManager,
        artifacts: ArtifactStore,
        resources: ResourceManager,
    ) -> None:
        self.paths = paths
        self.cache = cache
        self.artifacts = artifacts
        self.resources = resources

    def _resolve_input(self, artifact_id: str, audio_path: str) -> tuple[Path, str]:
        if artifact_id:
            return self.artifacts.resolve_artifact_path(artifact_id), artifact_id
        if audio_path:
            p = Path(audio_path)
            if not p.is_file():
                raise StudioError(f"Audio file not found: {p}", error_code="audio_not_found", stage="dsp", retryable=False, status_code=404)
            return p, ""
        raise StudioError("DSP requires artifact_id or audio_path", error_code="missing_audio_input", stage="validation", retryable=False, status_code=400)

    def process_audio(
        self,
        *,
        artifact_id: str = "",
        audio_path: str = "",
        profile: str = "narration",
        bypass: bool = False,
        params: dict[str, Any] | None = None,
        job_id: str = "",
    ) -> dict[str, Any]:
        """Apply non-destructive DSP profile from original source and register lineage artifact."""
        t0 = time.perf_counter()
        prof_name = (profile or "narration").strip().lower()
        if prof_name not in DSP_PROFILES:
            raise StudioError(
                f"Unknown DSP profile '{profile}' (expected one of {sorted(DSP_PROFILES)})",
                error_code="invalid_dsp_profile",
                stage="dsp",
                retryable=False,
                status_code=400,
            )

        src_path, parent_id = self._resolve_input(artifact_id, audio_path)
        src_stat = src_path.stat()
        cfg = dict(DSP_PROFILES[prof_name])
        overrides = dict(params or {})
        if bypass or prof_name == "raw":
            bypass = True
        else:
            for k in ("highpass_hz", "denoise_strength", "target_lufs", "true_peak_db"):
                if k in overrides and overrides[k] is not None:
                    cfg[k] = overrides[k]

        tempo_ratio = float(overrides.get("tempo_ratio", 1.0))
        cache_key = build_cache_key(
            "dsp_v2",
            str(src_path),
            src_stat.st_size,
            src_stat.st_mtime_ns,
            prof_name,
            bypass,
            params=overrides,
        )

        raw_samples, sr = sf.read(str(src_path), dtype="float32")
        ch_in = _ensure_2d(raw_samples)
        if not cfg.get("preserve_stereo", True) and ch_in.shape[0] > 1:
            ch_in = np.mean(ch_in, axis=0, keepdims=True).astype(np.float32)

        input_qc = measure_audio_qc(ch_in, sr)
        stages_applied: list[str] = []
        cache_hit = False
        raw_denoised_pcm: np.ndarray | None = None
        raw_denoise_qc: dict[str, Any] | None = None

        cached = self.cache.get("dsp_renders", cache_key)
        if cached is not None:
            cached_pcm, _ = sf.read(str(cached.file_path), dtype="float32")
            ch_out = _ensure_2d(cached_pcm)
            cache_hit = True
            stages_applied = list(cached.metadata.get("stages") or ["cache_hit"])
            raw_denoise_qc = cached.metadata.get("raw_denoise_qc")
        else:
            # Remove any tiny DC offset strictly in float32 headroom
            ch_work = ch_in - np.mean(ch_in, axis=1, keepdims=True)
            if bypass:
                ch_out = ch_in.copy()
                stages_applied = ["bypass_passthrough"]
            else:
                denoise_s = float(cfg.get("denoise_strength") or 0.0)
                if denoise_s > 0.0:
                    gtcrn_onnx = self.paths.models_dir / "studio_gtcrn-denoise" / "gtcrn_simple.onnx"
                    neural_out, used_neural = _neural_gtcrn_denoise(ch_work, sr, gtcrn_onnx, denoise_s)
                    if used_neural:
                        ch_work = neural_out
                        stages_applied.append(f"gtcrn_neural_denoise({denoise_s:.2f})")
                    else:
                        ch_work = _spectral_speech_denoise(ch_work, sr, denoise_s)
                        stages_applied.append(f"spectral_denoise({denoise_s:.2f})")
                    raw_denoised_pcm = ch_work.copy()
                    raw_denoise_qc = measure_audio_qc(raw_denoised_pcm, sr)

                ch_work, pb_stages = _apply_pedalboard_stage(ch_work, sr, cfg)
                stages_applied.extend(pb_stages)

                if abs(tempo_ratio - 1.0) >= 0.005:
                    ch_work = _time_stretch_ffmpeg(ch_work, sr, tempo_ratio)
                    stages_applied.append(f"time_stretch({tempo_ratio:.3f}x)")

                ch_out, norm_stages = _normalize_lufs_and_true_peak(
                    ch_work,
                    sr,
                    target_lufs=cfg.get("target_lufs"),
                    true_peak_db=cfg.get("true_peak_db"),
                )
                stages_applied.extend(norm_stages)

            mem_buf = io.BytesIO()
            sf.write(mem_buf, _to_soundfile_shape(ch_out), sr, format="WAV", subtype="FLOAT")
            self.cache.put_bytes(
                "dsp_renders",
                cache_key,
                mem_buf.getvalue(),
                ext=".wav",
                metadata={"profile": prof_name, "stages": stages_applied, "raw_denoise_qc": raw_denoise_qc},
            )

        output_qc = measure_audio_qc(ch_out, sr)
        out_dir = self.paths.artifacts_dir / "dsp"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts_ms = int(time.time() * 1000)

        raw_denoised_path: str | None = None
        raw_denoised_artifact_uri: str | None = None
        raw_parent_ids = [parent_id] if parent_id else []
        if raw_denoised_pcm is not None and prof_name != "denoise_raw":
            raw_path = out_dir / f"{src_path.stem}_{prof_name}_denoised_raw_{ts_ms}.wav"
            sf.write(str(raw_path), _to_soundfile_shape(raw_denoised_pcm), sr, subtype="FLOAT")
            raw_art = self.artifacts.register_file(
                raw_path,
                kind="denoised_raw_audio",
                media_type="audio/wav",
                sample_rate=sr,
                channels=int(raw_denoised_pcm.shape[0]),
                duration_s=float((raw_denoise_qc or output_qc)["duration_s"]),
                parent_ids=raw_parent_ids,
                job_id=job_id,
                task="denoise_raw",
                parameters={"profile": prof_name, "denoise_strength": cfg.get("denoise_strength")},
                processing_graph=[{"stage": s, "category": "denoising"} for s in stages_applied if "denoise" in s.lower()],
            )
            raw_denoised_path = str(raw_path)
            raw_denoised_artifact_uri = str(raw_art["uri"])

        out_path = out_dir / f"{src_path.stem}_{prof_name}_{'bypass' if bypass else ('denoised_raw' if prof_name == 'denoise_raw' else 'mastered')}_{ts_ms}.wav"
        sf.write(str(out_path), _to_soundfile_shape(ch_out), sr, subtype="FLOAT")
        if prof_name == "denoise_raw" and not bypass:
            raw_denoised_path = str(out_path)
            if raw_denoise_qc is None:
                raw_denoise_qc = output_qc

        processing_graph = [{"stage": s, "category": _stage_category(s)} for s in stages_applied]
        stage_categories = classify_dsp_stages(stages_applied)
        art = self.artifacts.register_file(
            out_path,
            kind="denoised_raw_audio" if (prof_name == "denoise_raw" and not bypass) else "enhanced_audio",
            media_type="audio/wav",
            sample_rate=sr,
            channels=int(ch_out.shape[0]),
            duration_s=float(output_qc["duration_s"]),
            parent_ids=raw_parent_ids,
            job_id=job_id,
            task="enhance",
            parameters={"profile": prof_name, "bypass": bypass, **overrides},
            processing_graph=processing_graph,
        )
        if prof_name == "denoise_raw" and not bypass:
            raw_denoised_artifact_uri = str(art["uri"])
        return {
            "ok": True,
            "profile": prof_name,
            "bypass": bypass,
            "cache_hit": cache_hit,
            "stages_applied": stages_applied,
            "stage_categories": stage_categories,
            "processing_graph": processing_graph,
            "input_qc": input_qc,
            "raw_denoise_qc": raw_denoise_qc,
            "output_qc": output_qc,
            "raw_denoised_path": raw_denoised_path,
            "raw_denoised_artifact_uri": raw_denoised_artifact_uri,
            "output_path": str(out_path),
            "artifact_uris": [art["uri"]],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def separate_stems(
        self,
        *,
        artifact_id: str = "",
        audio_path: str = "",
        model_name: str = "htdemucs",
        device: str = "auto",
        job_id: str = "",
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Separate audio into vocals + accompaniment/stems under Jarvis Core `enhancement` lease."""
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        t0 = time.perf_counter()
        src_path, parent_id = self._resolve_input(artifact_id, audio_path)
        samples, sr = sf.read(str(src_path), dtype="float32")
        ch_in = _ensure_2d(samples)
        if ch_in.shape[0] == 1:
            ch_stereo = np.repeat(ch_in, 2, axis=0)
        else:
            ch_stereo = ch_in[:2]

        use_cuda = (device == "cuda") or (device == "auto" and torch.cuda.is_available())
        vram_req = 1500 if use_cuda else 0

        with self.resources.acquire_context(
            LeaseRequest(
                task_type="stem_separation",
                engine="gpu-slot",
                model=f"demucs/{model_name}",
                vram_est_mb=vram_req,
                ram_est_mb=1500,
                restorable=False,
            ),
            cancel_event=cancel_event,
        ) as lease:
            model = get_model(model_name)
            model_sr = int(getattr(model, "samplerate", 44100))
            if sr != model_sr:
                g = math.gcd(sr, model_sr)
                ch_model = resample_poly(ch_stereo, model_sr // g, sr // g, axis=1).astype(np.float32)
            else:
                ch_model = ch_stereo

            dev_str = "cuda" if (use_cuda and torch.cuda.is_available()) else "cpu"
            model.to(dev_str)
            model.eval()
            tensor = torch.from_numpy(ch_model).unsqueeze(0).to(dev_str)
            with torch.inference_mode():
                estimates = apply_model(model, tensor, shifts=0, split=True, overlap=0.25, progress=False)
            sources_np = estimates[0].detach().cpu().numpy().astype(np.float32)
            source_names = list(getattr(model, "sources", ["drums", "bass", "other", "vocals"]))

            # Release model & CUDA memory immediately before exporting WAV stems
            del estimates, tensor, model
            if dev_str == "cuda":
                torch.cuda.empty_cache()

            out_dir = self.paths.artifacts_dir / "stems" / f"{src_path.stem}_{int(time.time() * 1000)}"
            out_dir.mkdir(parents=True, exist_ok=True)
            stems_out: dict[str, dict[str, Any]] = {}
            uris: list[str] = []

            inst_acc: np.ndarray | None = None
            for idx, name in enumerate(source_names):
                stem_arr = sources_np[idx]
                if name != "vocals":
                    inst_acc = stem_arr.copy() if inst_acc is None else (inst_acc + stem_arr)
                stem_path = out_dir / f"{name}.wav"
                sf.write(str(stem_path), stem_arr.T, model_sr, subtype="FLOAT")
                art = self.artifacts.register_file(
                    stem_path,
                    kind=f"stem_{name}",
                    media_type="audio/wav",
                    sample_rate=model_sr,
                    channels=2,
                    duration_s=round(stem_arr.shape[1] / float(model_sr), 3),
                    parent_ids=[parent_id] if parent_id else [],
                    job_id=job_id,
                    task="stem_separate",
                    model_id=f"demucs/{model_name}",
                    processing_graph=[{"stage": f"demucs:{model_name}:{name}"}],
                )
                stems_out[name] = {"path": str(stem_path), "artifact_id": art["artifact_id"], "uri": art["uri"]}
                uris.append(art["uri"])

            if inst_acc is not None:
                inst_path = out_dir / "instrumental.wav"
                sf.write(str(inst_path), inst_acc.T, model_sr, subtype="FLOAT")
                art_inst = self.artifacts.register_file(
                    inst_path,
                    kind="stem_instrumental",
                    media_type="audio/wav",
                    sample_rate=model_sr,
                    channels=2,
                    duration_s=round(inst_acc.shape[1] / float(model_sr), 3),
                    parent_ids=[parent_id] if parent_id else [],
                    job_id=job_id,
                    task="stem_separate",
                    model_id=f"demucs/{model_name}",
                )
                stems_out["instrumental"] = {"path": str(inst_path), "artifact_id": art_inst["artifact_id"], "uri": art_inst["uri"]}
                uris.append(art_inst["uri"])

        return {
            "ok": True,
            "model": model_name,
            "device": dev_str,
            "lease_id": lease.lease_id,
            "sample_rate": model_sr,
            "stems": stems_out,
            "artifact_uris": uris,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
