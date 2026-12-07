from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sherpa_onnx


@dataclass
class VadEvent:
    speech_started: bool = False
    speech_active: bool = False
    segment_audio: np.ndarray | None = None


class SileroVadEndpoint:
    """Silero VAD v5 wrapper with adaptive endpointing and barge-in detection."""

    def __init__(
        self,
        model_path: Path,
        *,
        sample_rate: int = 16000,
        threshold: float = 0.5,
        min_silence_duration: float = 0.45,
        min_speech_duration: float = 0.20,
        max_speech_duration: float = 25.0,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Silero VAD model missing: {model_path}")
        self.sample_rate = sample_rate
        self.window_size = 512 if sample_rate == 16000 else 256
        cfg = sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=str(model_path),
                threshold=threshold,
                min_silence_duration=min_silence_duration,
                min_speech_duration=min_speech_duration,
                window_size=self.window_size,
                max_speech_duration=max_speech_duration,
            ),
            sample_rate=sample_rate,
            num_threads=1,
            provider="cpu",
        )
        self._vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=35)
        self._was_speaking = False
        self._buf = np.zeros(0, dtype=np.float32)

    def reset(self) -> None:
        self._vad.reset()
        self._was_speaking = False
        self._buf = np.zeros(0, dtype=np.float32)

    def feed(self, pcm_float32: np.ndarray) -> list[VadEvent]:
        if pcm_float32.size == 0:
            return []
        self._buf = np.concatenate([self._buf, pcm_float32.astype(np.float32, copy=False)])
        events: list[VadEvent] = []
        while len(self._buf) >= self.window_size:
            frame = self._buf[: self.window_size]
            self._buf = self._buf[self.window_size :]
            self._vad.accept_waveform(frame)
            active = bool(self._vad.is_speech_detected())
            started = active and not self._was_speaking
            self._was_speaking = active

            seg_audio = None
            if not self._vad.empty():
                seg = self._vad.front
                seg_audio = np.asarray(seg.samples, dtype=np.float32)
                self._vad.pop()
                self._was_speaking = False

            if started or seg_audio is not None:
                events.append(VadEvent(speech_started=started, speech_active=active, segment_audio=seg_audio))
        return events

    def flush(self) -> np.ndarray | None:
        if len(self._buf) > 0:
            pad = np.zeros(self.window_size - len(self._buf), dtype=np.float32)
            self._vad.accept_waveform(np.concatenate([self._buf, pad]))
            self._buf = np.zeros(0, dtype=np.float32)
        self._vad.flush()
        chunks = []
        while not self._vad.empty():
            chunks.append(np.asarray(self._vad.front.samples, dtype=np.float32))
            self._vad.pop()
        self._was_speaking = False
        return np.concatenate(chunks) if chunks else None
