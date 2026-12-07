from __future__ import annotations

import collections
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import sounddevice as sd


@dataclass
class PlaybackSegment:
    segment_id: str
    text: str
    samples: np.ndarray
    sample_rate: int
    total_samples: int
    played_samples: int = 0
    done: bool = False


@dataclass
class InterruptSummary:
    interrupted_playback_id: str
    flushed_segments: int
    heard_text: str
    unheard_text: str
    played_ms: float
    stop_latency_ms: float


class AudioPlaybackQueue:
    """Thread-safe speaker playback queue with sample-accurate barge-in tracking."""

    def __init__(self, *, dry_run: bool = False, output_device: int | None = None) -> None:
        self.dry_run = dry_run
        self.output_device = output_device
        self._lock = threading.Lock()
        self._queue: collections.deque[PlaybackSegment] = collections.deque()
        self._played_history: list[PlaybackSegment] = []
        self._active_playback_id: str = ""
        self._stop_flag = False
        self._worker_thread: threading.Thread | None = None
        self._stream: sd.OutputStream | None = None

    def is_playing(self) -> bool:
        with self._lock:
            return bool(self._queue) or (self._worker_thread is not None and self._worker_thread.is_alive())

    def enqueue(self, samples: np.ndarray, sample_rate: int, text: str = "", playback_id: str | None = None) -> str:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        seg = PlaybackSegment(
            segment_id=f"seg_{uuid.uuid4().hex[:8]}",
            text=text,
            samples=arr,
            sample_rate=sample_rate,
            total_samples=len(arr),
        )
        with self._lock:
            pid = playback_id or self._active_playback_id or f"play_{uuid.uuid4().hex[:10]}"
            self._active_playback_id = pid
            self._stop_flag = False
            self._queue.append(seg)
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._worker_thread = threading.Thread(target=self._run_loop, daemon=True)
                self._worker_thread.start()
        return pid

    def _run_loop(self) -> None:
        while True:
            with self._lock:
                if self._stop_flag or not self._queue:
                    return
                seg = self._queue[0]

            if self.dry_run:
                # Simulated 20ms block playback for deterministic headless testing
                block = max(1, int(seg.sample_rate * 0.02))
                while seg.played_samples < seg.total_samples:
                    with self._lock:
                        if self._stop_flag:
                            return
                    step = min(block, seg.total_samples - seg.played_samples)
                    time.sleep(0.005)
                    with self._lock:
                        if self._stop_flag:
                            return
                        seg.played_samples += step
            else:
                block = max(256, int(seg.sample_rate * 0.02))
                try:
                    with sd.OutputStream(
                        samplerate=seg.sample_rate,
                        channels=1,
                        dtype="float32",
                        device=self.output_device,
                        blocksize=block,
                    ) as stream:
                        with self._lock:
                            self._stream = stream
                        pos = seg.played_samples
                        while pos < seg.total_samples:
                            with self._lock:
                                if self._stop_flag:
                                    return
                            end = min(seg.total_samples, pos + block)
                            chunk = seg.samples[pos:end].reshape(-1, 1)
                            stream.write(chunk)
                            with self._lock:
                                if self._stop_flag:
                                    return
                                seg.played_samples = end
                            pos = end
                finally:
                    with self._lock:
                        self._stream = None

            with self._lock:
                if self._queue and self._queue[0].segment_id == seg.segment_id:
                    seg.done = True
                    self._played_history.append(self._queue.popleft())

    def interrupt(self) -> InterruptSummary:
        t0 = time.perf_counter()
        with self._lock:
            self._stop_flag = True
            stream = self._stream
            pid = self._active_playback_id
            remaining = list(self._queue)
            self._queue.clear()
            completed = list(self._played_history)
            self._played_history.clear()
            self._active_playback_id = ""

        if stream is not None:
            try:
                stream.abort()
            except Exception:
                pass

        worker = self._worker_thread
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=0.35)

        heard_parts: list[str] = [s.text for s in completed if s.text]
        unheard_parts: list[str] = []
        played_ms = sum((s.played_samples / float(max(1, s.sample_rate))) * 1000.0 for s in completed)

        for idx, seg in enumerate(remaining):
            played_ms += (seg.played_samples / float(max(1, seg.sample_rate))) * 1000.0
            if idx == 0 and seg.played_samples > 0 and seg.total_samples > 0 and seg.text:
                ratio = min(1.0, seg.played_samples / float(seg.total_samples))
                words = seg.text.split()
                cut = max(1, min(len(words), int(round(len(words) * ratio)))) if ratio > 0.05 else 0
                if cut > 0:
                    heard_parts.append(" ".join(words[:cut]))
                if cut < len(words):
                    unheard_parts.append(" ".join(words[cut:]))
            elif seg.text:
                unheard_parts.append(seg.text)

        stop_ms = round((time.perf_counter() - t0) * 1000, 2)
        return InterruptSummary(
            interrupted_playback_id=pid,
            flushed_segments=len(remaining),
            heard_text=" ".join(heard_parts).strip(),
            unheard_text=" ".join(unheard_parts).strip(),
            played_ms=round(played_ms, 1),
            stop_latency_ms=stop_ms,
        )

    def wait_until_done(self, timeout_sec: float = 30.0) -> bool:
        deadline = time.perf_counter() + timeout_sec
        while time.perf_counter() < deadline:
            if not self.is_playing():
                return True
            time.sleep(0.02)
        return False

    def clear_history(self) -> dict[str, Any]:
        with self._lock:
            played = list(self._played_history)
            self._played_history.clear()
        return {
            "segments": len(played),
            "heard_text": " ".join(s.text for s in played if s.text).strip(),
        }
