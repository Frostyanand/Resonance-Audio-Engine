from __future__ import annotations

import numpy as np


_ULAW_BIAS_14 = 33
_ULAW_CLIP_14 = 8158


def pcm16_to_ulaw(pcm16: np.ndarray) -> bytes:
    """Encode signed 16-bit linear PCM array into ITU-T G.711 mu-law bytes (exact 14-bit G.711/audioop parity)."""
    samples = np.asarray(pcm16, dtype=np.int32).reshape(-1)
    if samples.size == 0:
        return b""

    pcm14 = samples >> 2
    sign = np.where(pcm14 < 0, 0x80, 0x00)
    mag = np.where(pcm14 < 0, -pcm14, pcm14)
    mag = np.minimum(mag, _ULAW_CLIP_14) + _ULAW_BIAS_14

    exponent = np.zeros_like(mag)
    for exp_val in range(7, 0, -1):
        mask = (mag >= (1 << (exp_val + 5))) & (exponent == 0)
        exponent = np.where(mask, exp_val, exponent)

    mantissa = (mag >> (exponent + 1)) & 0x0F
    ulaw_byte = (~(sign | (exponent << 4) | mantissa)) & 0xFF
    return ulaw_byte.astype(np.uint8).tobytes()


def ulaw_to_pcm16(ulaw_bytes: bytes) -> np.ndarray:
    """Decode ITU-T G.711 mu-law bytes into signed 16-bit linear PCM array."""
    if not ulaw_bytes:
        return np.zeros(0, dtype=np.int16)
    u = ~np.frombuffer(ulaw_bytes, dtype=np.uint8).astype(np.int32) & 0xFF
    sign = u & 0x80
    exponent = (u >> 4) & 0x07
    mantissa = u & 0x0F
    mag = ((mantissa << 3) + 0x84) << exponent
    mag = mag - 0x84
    pcm = np.where(sign != 0, -mag, mag)
    return np.clip(pcm, -32768, 32767).astype(np.int16)


def resample_float32(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or src_sr == dst_sr:
        return arr
    n_out = max(1, int(round(len(arr) * (dst_sr / float(src_sr)))))
    x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, arr).astype(np.float32)


def decode_telephony_frame(payload: bytes, *, encoding: str = "mulaw", sample_rate: int = 8000) -> np.ndarray:
    """Decode incoming telephony bytes (mulaw or pcm16) into 16 kHz float32 for VAD/ASR."""
    if not payload:
        return np.zeros(0, dtype=np.float32)
    enc = (encoding or "mulaw").strip().lower()
    if enc in {"mulaw", "ulaw", "pcmu"}:
        pcm16 = ulaw_to_pcm16(payload)
    else:
        pcm16 = np.frombuffer(payload, dtype="<i2")
    f32 = pcm16.astype(np.float32) / 32768.0
    return resample_float32(f32, sample_rate, 16000)


def encode_telephony_frame(samples: np.ndarray, src_sr: int, *, encoding: str = "mulaw", dst_sr: int = 8000) -> bytes:
    """Resample float32 TTS audio to telephony rate (default 8 kHz) and encode to mulaw or pcm16."""
    resampled = resample_float32(samples, src_sr, dst_sr)
    pcm16 = (np.clip(resampled, -1.0, 1.0) * 32767.0).astype("<i2")
    enc = (encoding or "mulaw").strip().lower()
    if enc in {"mulaw", "ulaw", "pcmu"}:
        return pcm16_to_ulaw(pcm16)
    return pcm16.tobytes()
