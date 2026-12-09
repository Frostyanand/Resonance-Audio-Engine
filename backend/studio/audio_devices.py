"""Physical Windows microphone, playback speaker, and WASAPI loopback device validation."""

from __future__ import annotations

import contextlib
import math
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .errors import StudioError
from .vad import TARGET_SAMPLE_RATE, load_normalized_audio_16k


def _signal_metrics(samples: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Compute RMS dBFS, peak amplitude, noise floor, clipping count, and DC offset."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        mono = arr.mean(axis=1).astype(np.float32)
    else:
        mono = arr
    if len(mono) == 0:
        return {
            "sample_rate": int(sample_rate),
            "duration_s": 0.0,
            "samples": 0,
            "rms_dbfs": -120.0,
            "peak_amplitude": 0.0,
            "peak_dbfs": -120.0,
            "noise_floor_dbfs": -120.0,
            "clipping_samples": 0,
            "dc_offset": 0.0,
            "is_digital_silence": True,
        }

    rms = float(np.sqrt(np.mean(mono**2)))
    peak = float(np.max(np.abs(mono)))
    dc = float(np.mean(mono))
    clipped = int(np.sum(np.abs(mono) >= 0.999))

    win = max(1, int(0.02 * sample_rate))
    n_frames = max(1, len(mono) // win)
    frames = mono[: n_frames * win].reshape(n_frames, win)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    noise_floor = float(np.percentile(frame_rms, 10))

    return {
        "sample_rate": int(sample_rate),
        "duration_s": round(len(mono) / float(max(1, sample_rate)), 4),
        "samples": int(len(mono)),
        "rms_dbfs": round(20.0 * math.log10(max(1e-7, rms)), 2),
        "peak_amplitude": round(peak, 6),
        "peak_dbfs": round(20.0 * math.log10(max(1e-7, peak)), 2),
        "noise_floor_dbfs": round(20.0 * math.log10(max(1e-7, noise_floor)), 2),
        "clipping_samples": clipped,
        "dc_offset": round(abs(dc), 6),
        "is_digital_silence": bool(peak < 1e-6),
    }


def enumerate_audio_devices() -> dict[str, Any]:
    """Enumerate Windows MME, DirectSound, WASAPI, WDM-KS input, output, and loopback devices."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise StudioError(
            f"sounddevice is unavailable: {exc}",
            error_code="missing_dependency",
            stage="audio_devices",
            status_code=500,
        ) from exc

    apis = sd.query_hostapis()
    devs = sd.query_devices()
    default_in, default_out = sd.default.device

    inputs: list[dict[str, Any]] = []
    outputs: list[dict[str, Any]] = []
    loopbacks: list[dict[str, Any]] = []

    for idx, d in enumerate(devs):
        api_name = str(apis[d["hostapi"]]["name"])
        rec = {
            "index": idx,
            "name": str(d["name"]).strip(),
            "hostapi": api_name,
            "max_input_channels": int(d["max_input_channels"]),
            "max_output_channels": int(d["max_output_channels"]),
            "default_samplerate": float(d["default_samplerate"]),
            "is_default_input": idx == default_in,
            "is_default_output": idx == default_out,
        }
        if rec["max_input_channels"] > 0:
            inputs.append(rec)
        if rec["max_output_channels"] > 0:
            outputs.append(rec)

    try:
        import pyaudiowpatch as pyaudio

        with pyaudio.PyAudio() as p:
            for lb in p.get_loopback_device_info_generator():
                loopbacks.append(
                    {
                        "index": int(lb["index"]),
                        "name": str(lb["name"]).strip(),
                        "hostapi": "Windows WASAPI",
                        "max_input_channels": int(lb["maxInputChannels"]),
                        "default_samplerate": float(lb["defaultSampleRate"]),
                        "is_loopback_device": True,
                    }
                )
    except Exception:
        pass

    builtin_mic = next(
        (d for d in inputs if "microphone array" in d["name"].lower() and "wasapi" in d["hostapi"].lower()),
        next((d for d in inputs if "microphone array" in d["name"].lower()), None),
    )
    builtin_speakers = next(
        (d for d in outputs if "speakers (realtek" in d["name"].lower() and "wasapi" in d["hostapi"].lower()),
        next((d for d in outputs if "speakers" in d["name"].lower()), None),
    )

    return {
        "ok": True,
        "hostapis": [str(a["name"]) for a in apis],
        "default_input_index": default_in,
        "default_output_index": default_out,
        "builtin_microphone": builtin_mic,
        "builtin_speakers": builtin_speakers,
        "inputs": inputs,
        "outputs": outputs,
        "wasapi_loopbacks": loopbacks,
    }


def _find_builtin_mic_index() -> int | None:
    info = enumerate_audio_devices()
    bm = info.get("builtin_microphone")
    if isinstance(bm, dict):
        return int(bm["index"])
    return info["inputs"][0]["index"] if info["inputs"] else None


def record_mic_diagnostic(
    *,
    device_index: int | None = None,
    duration_s: float = 0.8,
    sample_rate: int | None = None,
    channels: int = 1,
    keep_temp_file: bool = False,
    silero_onnx_path: Path | None = None,
) -> dict[str, Any]:
    """Open physical microphone via Windows audio API, capture diagnostic frames, measure quality & clean up."""
    import sounddevice as sd

    idx = device_index if device_index is not None else _find_builtin_mic_index()
    if idx is None:
        raise StudioError(
            "No microphone input device found on this host",
            error_code="no_input_device",
            stage="microphone_capture",
            status_code=404,
        )

    try:
        dev = sd.query_devices(idx)
    except Exception as exc:
        raise StudioError(
            f"Invalid input device index {idx}: {exc}",
            error_code="invalid_audio_device",
            stage="microphone_capture",
            status_code=400,
        ) from exc

    max_in = int(dev["max_input_channels"])
    if max_in <= 0:
        raise StudioError(
            f"Device {idx} ('{dev['name']}') has no input channels",
            error_code="not_an_input_device",
            stage="microphone_capture",
            status_code=400,
        )

    sr = int(sample_rate or float(dev["default_samplerate"]) or 48000)
    ch = max(1, min(int(channels), max_in))
    dur = max(0.1, min(10.0, float(duration_s)))
    frames = int(round(dur * sr))

    t0 = time.perf_counter()
    try:
        rec = sd.rec(frames, samplerate=sr, channels=ch, dtype="float32", device=idx, blocking=True)
        sd.wait()
    except sd.PortAudioError as exc:
        msg = str(exc)
        low = msg.lower()
        code = "mic_permission_denied" if ("denied" in low or "access" in low) else "mic_device_unavailable"
        raise StudioError(
            f"Failed to record from input device {idx} ('{dev['name']}'): {msg}",
            error_code=code,
            stage="microphone_capture",
            status_code=409,
            details={"device_index": idx, "device_name": dev["name"]},
        ) from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    arr = np.asarray(rec, dtype=np.float32)

    tmp_handle = tempfile.NamedTemporaryFile(prefix="mic_diag_", suffix=".wav", delete=False)
    tmp_path = Path(tmp_handle.name)
    tmp_handle.close()

    try:
        sf.write(str(tmp_path), arr, sr, subtype="PCM_16")
        pcm_16k, _, _ = load_normalized_audio_16k(tmp_path)
        metrics = _signal_metrics(arr, sr)
        speech_segments_detected = 0
        if silero_onnx_path and silero_onnx_path.is_file():
            from .vad import SileroVadSegmenter

            vad = SileroVadSegmenter(silero_onnx_path)
            speech_segments_detected = len(vad.segment(pcm_16k))
    finally:
        if not keep_temp_file:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)

    return {
        "ok": True,
        "device_index": idx,
        "device_name": str(dev["name"]).strip(),
        "hostapi": str(sd.query_hostapis(dev["hostapi"])["name"]),
        "requested_sample_rate": sr,
        "channels": ch,
        "elapsed_ms": elapsed_ms,
        "temp_file_retained": keep_temp_file,
        "temp_path": str(tmp_path) if keep_temp_file else "",
        "metrics": metrics,
        "speech_segments_detected": speech_segments_detected,
        "decoded_16k_samples": int(len(pcm_16k)),
    }


def playback_diagnostic(
    *,
    device_index: int | None = None,
    frequency_hz: float = 440.0,
    duration_s: float = 0.25,
    amplitude: float = 0.08,
    cancel_after_s: float | None = None,
) -> dict[str, Any]:
    """Generate diagnostic sine tone, play through real Windows output device, and test cleanup/cancellation."""
    import sounddevice as sd

    info = enumerate_audio_devices()
    if device_index is None:
        bs = info.get("builtin_speakers")
        idx = int(bs["index"]) if isinstance(bs, dict) else int(info["default_output_index"])
    else:
        idx = int(device_index)

    dev = sd.query_devices(idx)
    if int(dev["max_output_channels"]) <= 0:
        raise StudioError(
            f"Device {idx} ('{dev['name']}') has no output channels",
            error_code="not_an_output_device",
            stage="playback",
            status_code=400,
        )

    sr = int(float(dev["default_samplerate"]) or 48000)
    dur = max(0.05, min(5.0, float(duration_s)))
    t = np.linspace(0.0, dur, int(round(dur * sr)), endpoint=False, dtype=np.float32)
    env = np.sin(np.pi * np.linspace(0.0, 1.0, len(t), dtype=np.float32))
    tone = (float(amplitude) * env * np.sin(2.0 * np.pi * float(frequency_hz) * t)).astype(np.float32)

    t0 = time.perf_counter()
    cancelled = False
    try:
        sd.play(tone, samplerate=sr, device=idx, blocking=False)
        if cancel_after_s is not None and cancel_after_s < dur:
            time.sleep(max(0.02, float(cancel_after_s)))
            sd.stop()
            cancelled = True
        else:
            sd.wait()
    except sd.PortAudioError as exc:
        raise StudioError(
            f"Playback failed on device {idx} ('{dev['name']}'): {exc}",
            error_code="playback_device_error",
            stage="playback",
            status_code=409,
        ) from exc
    finally:
        with contextlib.suppress(Exception):
            sd.stop()

    return {
        "ok": True,
        "device_index": idx,
        "device_name": str(dev["name"]).strip(),
        "hostapi": str(sd.query_hostapis(dev["hostapi"])["name"]),
        "sample_rate": sr,
        "duration_s": dur,
        "cancelled": cancelled,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def loopback_validation(
    test_wav_path: Path,
    *,
    output_device_index: int | None = None,
    amplitude_scale: float = 0.25,
    save_capture_path: Path | None = None,
) -> dict[str, Any]:
    """Play a known WAV through Windows WASAPI output and simultaneously capture it via WASAPI Loopback."""
    import pyaudiowpatch as pyaudio
    import sounddevice as sd

    src_pcm, src_sr = sf.read(str(test_wav_path), dtype="float32")
    mono = src_pcm.mean(axis=1).astype(np.float32) if src_pcm.ndim > 1 else np.asarray(src_pcm, dtype=np.float32)
    mono = (mono * float(amplitude_scale)).astype(np.float32)

    with pyaudio.PyAudio() as p:
        loops = list(p.get_loopback_device_info_generator())
        if not loops:
            raise StudioError(
                "No Windows WASAPI loopback device available",
                error_code="loopback_unavailable",
                stage="loopback",
                status_code=404,
            )

        info = enumerate_audio_devices()
        target_out_idx = output_device_index
        if target_out_idx is None:
            bs = info.get("builtin_speakers")
            target_out_idx = int(bs["index"]) if isinstance(bs, dict) else int(info["default_output_index"])
        out_dev = sd.query_devices(target_out_idx)
        out_name = str(out_dev["name"]).strip()
        out_sr = int(float(out_dev["default_samplerate"]) or 48000)

        # Match WASAPI loopback device sharing output device base name
        lb_dev = next((d for d in loops if out_name.split("(")[0].strip().lower() in str(d["name"]).lower()), loops[0])
        lb_sr = int(float(lb_dev["defaultSampleRate"]))
        lb_ch = max(1, min(2, int(lb_dev["maxInputChannels"])))

        if int(src_sr) != out_sr:
            g = math.gcd(int(src_sr), out_sr)
            play_pcm = resample_poly(mono, out_sr // g, int(src_sr) // g).astype(np.float32)
        else:
            play_pcm = mono

        play_dur = len(play_pcm) / float(out_sr)
        frames_collected: list[bytes] = []
        cb_lock = threading.Lock()
        stop_event = threading.Event()

        def _lb_callback(in_data: bytes | None, _frame_count: int, _time_info: Any, _status: int) -> tuple[None, int]:
            if in_data:
                with cb_lock:
                    frames_collected.append(in_data)
            return (None, pyaudio.paComplete if stop_event.is_set() else pyaudio.paContinue)

        lb_stream = p.open(
            format=pyaudio.paInt16,
            channels=lb_ch,
            rate=lb_sr,
            frames_per_buffer=1024,
            input=True,
            input_device_index=int(lb_dev["index"]),
            stream_callback=_lb_callback,
        )
        lb_stream.start_stream()
        try:
            time.sleep(0.08)
            sd.play(play_pcm, samplerate=out_sr, device=target_out_idx, blocking=True)
            sd.wait()
            time.sleep(0.15)
            stop_event.set()
            time.sleep(0.05)
        finally:
            with contextlib.suppress(Exception):
                lb_stream.stop_stream()
            with contextlib.suppress(Exception):
                lb_stream.close()

    raw_bytes = b"".join(frames_collected)
    cap_i16 = np.frombuffer(raw_bytes, dtype=np.int16)
    cap_f32 = (cap_i16.astype(np.float32) / 32768.0)
    if lb_ch > 1 and len(cap_f32) >= lb_ch:
        cap_f32 = cap_f32[: (len(cap_f32) // lb_ch) * lb_ch].reshape(-1, lb_ch).mean(axis=1).astype(np.float32)

    cap_path = save_capture_path
    if cap_path is None:
        h = tempfile.NamedTemporaryFile(prefix="loopback_cap_", suffix=".wav", delete=False)
        cap_path = Path(h.name)
        h.close()
    else:
        cap_path.parent.mkdir(parents=True, exist_ok=True)

    with wave.open(str(cap_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(lb_sr)
        wf.writeframes((np.clip(cap_f32, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())

    cap_16k, _, _ = load_normalized_audio_16k(cap_path)
    src_16k, _, _ = load_normalized_audio_16k(test_wav_path)
    metrics = _signal_metrics(cap_f32, lb_sr)
    if save_capture_path is None:
        with contextlib.suppress(OSError):
            cap_path.unlink(missing_ok=True)

    return {
        "ok": True,
        "output_device": out_name,
        "loopback_device": str(lb_dev["name"]).strip(),
        "source_duration_s": round(len(src_16k) / float(TARGET_SAMPLE_RATE), 3),
        "played_duration_s": round(play_dur, 3),
        "captured_duration_s": round(len(cap_16k) / float(TARGET_SAMPLE_RATE), 3),
        "capture_sample_rate": lb_sr,
        "metrics": metrics,
        "saved_capture_path": str(cap_path) if save_capture_path else "",
    }
