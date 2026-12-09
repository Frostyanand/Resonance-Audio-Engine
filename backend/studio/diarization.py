"""Meeting intelligence, multi-speaker diarization, stereo preservation, and transcript exports."""

from __future__ import annotations

import json
import math
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy.signal import resample_poly
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from .artifacts import ArtifactStore, utc_now_iso
from .asr import AudioTranscriber
from .cache import StudioCacheManager
from .db import StudioDatabase
from .errors import StudioError
from .paths import StudioPaths
from .resource_adapter import LeaseRequest, ResourceManager
from .subtitles import _fmt_vtt_time, segments_to_srt, segments_to_vtt, transcript_to_markdown
from .vad import TARGET_SAMPLE_RATE, SileroVadSegmenter, load_normalized_audio_16k

_ACTION_RE = re.compile(
    r"\b(action item|todo|we need to|we will|i will|let's|should|must|follow up|deliver|deadline|by tomorrow|by friday)\b",
    re.IGNORECASE,
)
_DECISION_RE = re.compile(
    r"\b(decided|agreed|approved|confirmed|we'll use|selected|settled on|conclusion)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DiarizationTurn:
    """Detected speaker turn with uncertainty and overlap annotations."""

    start_s: float
    end_s: float
    raw_speaker: str
    speaker: str
    confidence: float
    overlap: bool
    overlapping_speakers: list[str]
    channel: str = "mono"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_raw_multichannel(audio_path: Path) -> tuple[np.ndarray, int]:
    """Decode audio preserving discrete channels at 16 kHz (`shape=(samples, channels)`)."""
    src = audio_path.resolve()
    if not src.is_file():
        raise StudioError(
            f"Audio file not found: {src}",
            error_code="audio_not_found",
            stage="diarization",
            retryable=False,
            status_code=404,
        )
    try:
        raw, sr = sf.read(str(src), dtype="float32")
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if sr != TARGET_SAMPLE_RATE and arr.shape[0] > 0:
            g = math.gcd(int(sr), TARGET_SAMPLE_RATE)
            up = TARGET_SAMPLE_RATE // g
            down = int(sr) // g
            chans = [
                resample_poly(arr[:, c], up, down).astype(np.float32)
                for c in range(arr.shape[1])
            ]
            arr = np.stack(chans, axis=1)
        return np.clip(arr, -1.0, 1.0).astype(np.float32), TARGET_SAMPLE_RATE
    except Exception:
        mono, sr, _ = load_normalized_audio_16k(src)
        return mono[:, None], sr


def _estimate_f0_hz(frame: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> float:
    """Estimate coarse fundamental frequency (Hz) via bounded autocorrelation."""
    x = np.asarray(frame, dtype=np.float32)
    if len(x) < 400:
        return 0.0
    energy = float(np.sqrt(np.mean(x**2)))
    if energy < 1e-4:
        return 0.0
    x = x - float(np.mean(x))
    n = len(x)
    ac = np.correlate(x, x, mode="full")[n - 1 :]
    min_lag = max(1, int(sr / 360.0))  # ~360 Hz max speech F0
    max_lag = min(len(ac) - 1, int(sr / 65.0))  # ~65 Hz min speech F0
    if max_lag <= min_lag or ac[0] <= 1e-9:
        return 0.0
    peak_idx = int(np.argmax(ac[min_lag:max_lag])) + min_lag
    strength = float(ac[peak_idx] / ac[0])
    if strength < 0.22:
        return 0.0
    return float(sr / peak_idx)


def _extract_speaker_embedding(window_audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Compute an L2-normalized acoustic voiceprint (MFCC + delta + spectral + F0 stats)."""
    x = np.asarray(window_audio, dtype=np.float32)
    if len(x) < 512:
        x = np.pad(x, (0, 512 - len(x)))
    peak = float(np.max(np.abs(x)))
    if peak > 1e-6:
        x = x / peak

    wav_t = torch.from_numpy(x).unsqueeze(0)
    mfcc_tx = torchaudio.transforms.MFCC(
        sample_rate=sr,
        n_mfcc=24,
        melkwargs={"n_fft": 512, "hop_length": 160, "n_mels": 40, "f_min": 60.0, "f_max": 7600.0},
    )
    with torch.no_grad():
        mfcc = mfcc_tx(wav_t).squeeze(0).numpy()  # (24, frames)

    # Skip c0 (energy loudness) to keep embedding invariant to mic gain; emphasize c1..c23 timbre
    cep = mfcc[1:, :] if mfcc.shape[0] > 1 else mfcc
    cep_mean = np.mean(cep, axis=1)
    cep_std = np.std(cep, axis=1)
    if cep.shape[1] >= 2:
        delta = np.diff(cep, axis=1)
        delta_mean = np.mean(delta, axis=1)
    else:
        delta_mean = np.zeros_like(cep_mean)

    # Coarse spectral centroid & rolloff balance + log F0 pitch register (heavily weighted for separation)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) + 1e-8
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
    spec_sum = float(np.sum(spec))
    centroid_khz = float(np.sum(freqs * spec) / spec_sum) / 1000.0 if spec_sum > 0 else 1.5
    low_band = float(np.sum(spec[freqs < 450.0]) / spec_sum)
    mid_band = float(np.sum(spec[(freqs >= 450.0) & (freqs < 2000.0)]) / spec_sum)
    high_band = float(np.sum(spec[freqs >= 2000.0]) / spec_sum)
    f0 = _estimate_f0_hz(x, sr)
    f0_feat = (math.log2(f0 / 130.0) * 4.5) if f0 > 0 else 0.0

    vec = np.concatenate(
        [
            cep_mean,
            0.5 * cep_std,
            0.4 * delta_mean,
            np.array([f0_feat, centroid_khz * 2.5, low_band * 4.0, mid_band * 3.0, high_band * 4.0], dtype=np.float32),
        ]
    ).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-9 else vec


def _normalize_speaker_label(raw: str) -> str:
    txt = str(raw or "").strip()
    if not txt:
        return "speaker_unknown"
    if txt.lower() in {"unknown", "speaker_unknown", "none"}:
        return "speaker_unknown"
    m = re.match(r"^SPEAKER_(\d+)$", txt, re.IGNORECASE)
    if m:
        return f"Speaker {int(m.group(1)) + 1}"
    return txt


def compute_turn_overlap(
    turns: list[DiarizationTurn],
    min_overlap_s: float = 0.08,
) -> list[DiarizationTurn]:
    """Annotate simultaneous speaker turns with `overlap=True` and `overlapping_speakers`."""
    out: list[DiarizationTurn] = []
    for idx, t in enumerate(turns):
        co_speakers: set[str] = set()
        for jdx, other in enumerate(turns):
            if idx == jdx or other.raw_speaker == t.raw_speaker:
                continue
            ov = min(t.end_s, other.end_s) - max(t.start_s, other.start_s)
            if ov >= min_overlap_s:
                co_speakers.add(other.raw_speaker)
        if co_speakers:
            all_spk = sorted({t.raw_speaker, *co_speakers})
            out.append(
                DiarizationTurn(
                    start_s=t.start_s,
                    end_s=t.end_s,
                    raw_speaker=t.raw_speaker,
                    speaker=t.speaker,
                    confidence=t.confidence,
                    overlap=True,
                    overlapping_speakers=all_spk,
                    channel=t.channel,
                )
            )
        else:
            out.append(t)
    return out


def extract_meeting_summary(
    segments: list[dict[str, Any]],
    *,
    duration_s: float = 0.0,
) -> dict[str, Any]:
    """Build deterministic talk-time breakdown, decisions, questions, and action items."""
    talk_sec: dict[str, float] = {}
    turn_counts: dict[str, int] = {}
    overlap_turns = 0
    action_items: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []

    for seg in segments:
        spk = str(seg.get("speaker") or "speaker_unknown")
        dur = max(0.0, float(seg.get("end_s", 0.0)) - float(seg.get("start_s", 0.0)))
        talk_sec[spk] = talk_sec.get(spk, 0.0) + dur
        turn_counts[spk] = turn_counts.get(spk, 0) + 1
        if seg.get("overlap"):
            overlap_turns += 1

        txt = str(seg.get("text") or "").strip()
        if not txt:
            continue
        item_base = {
            "speaker": spk,
            "start_s": float(seg.get("start_s", 0.0)),
            "end_s": float(seg.get("end_s", 0.0)),
            "text": txt,
        }
        if _ACTION_RE.search(txt):
            action_items.append(item_base)
        if _DECISION_RE.search(txt):
            decisions.append(item_base)
        if "?" in txt:
            questions.append(item_base)

    total_speech_s = sum(talk_sec.values())
    speaker_stats: list[dict[str, Any]] = []
    for spk, sec in sorted(talk_sec.items(), key=lambda kv: (-kv[1], kv[0])):
        speaker_stats.append(
            {
                "speaker": spk,
                "turns": turn_counts.get(spk, 0),
                "talk_time_s": round(sec, 3),
                "share_pct": round((sec / total_speech_s) * 100.0, 1) if total_speech_s > 0 else 0.0,
            }
        )

    return {
        "speaker_count": len([s for s in speaker_stats if s["speaker"] != "speaker_unknown"]),
        "unknown_turns": turn_counts.get("speaker_unknown", 0),
        "overlap_turns": overlap_turns,
        "total_speech_s": round(total_speech_s, 3),
        "duration_s": round(duration_s, 3),
        "speaker_stats": speaker_stats,
        "action_items": action_items,
        "decisions": decisions,
        "questions": questions,
    }


def _meeting_summary_markdown(diar_payload: dict[str, Any]) -> str:
    summary = diar_payload.get("summary") or {}
    lines = [
        "# Meeting Intelligence Summary",
        "",
        f"- **Diarization ID:** `{diar_payload.get('diarization_id', '')}`",
        f"- **Backend:** `{diar_payload.get('diarization_backend', 'auto')}`",
        f"- **Language:** `{diar_payload.get('language', 'en')}`",
        f"- **Duration:** `{diar_payload.get('duration_s', 0.0)}s`",
        f"- **Detected Speakers:** `{summary.get('speaker_count', 0)}`",
        f"- **Overlapping Turns:** `{summary.get('overlap_turns', 0)}`",
        "",
        "## Speaker Talk Time",
        "",
    ]
    for st in summary.get("speaker_stats") or []:
        lines.append(
            f"- **{st['speaker']}**: `{st['talk_time_s']}s` ({st['share_pct']}%, {st['turns']} turns)"
        )
    lines.extend(["", "## Action Items", ""])
    for item in summary.get("action_items") or []:
        lines.append(f"- **[{_fmt_vtt_time(item['start_s'])}] {item['speaker']}**: {item['text']}")
    if not (summary.get("action_items") or []):
        lines.append("- None detected.")

    lines.extend(["", "## Decisions", ""])
    for item in summary.get("decisions") or []:
        lines.append(f"- **[{_fmt_vtt_time(item['start_s'])}] {item['speaker']}**: {item['text']}")
    if not (summary.get("decisions") or []):
        lines.append("- None detected.")
    lines.append("")
    return "\n".join(lines)


class MeetingDiarizationService:
    """Multi-speaker diarization, stereo preservation, human mapping, and multi-format export."""

    def __init__(
        self,
        paths: StudioPaths,
        db: StudioDatabase,
        artifacts: ArtifactStore,
        cache: StudioCacheManager,
        asr: AudioTranscriber,
        resources: ResourceManager,
    ) -> None:
        self.paths = paths
        self.db = db
        self.artifacts = artifacts
        self.cache = cache
        self.asr = asr
        self.resources = resources
        self._lock = threading.RLock()

    def _get_vad(self) -> SileroVadSegmenter:
        vad_info = self.asr._ensure_installed("studio/silero-vad-v5")
        return SileroVadSegmenter(Path(vad_info["local_path"]) / "silero_vad_v5.onnx")

    def _resolve_source(self, artifact_id: str, audio_path: str) -> tuple[Path, str]:
        if artifact_id:
            art = self.artifacts.get_artifact(artifact_id)
            if art is None:
                raise StudioError(
                    f"Source artifact not found: {artifact_id}",
                    error_code="artifact_not_found",
                    stage="diarization",
                    retryable=False,
                    status_code=404,
                )
            return Path(art["file_path"]), artifact_id
        if audio_path:
            p = Path(audio_path).expanduser().resolve()
            if not p.is_file():
                raise StudioError(
                    f"Audio file not found: {p}",
                    error_code="audio_not_found",
                    stage="diarization",
                    retryable=False,
                    status_code=404,
                )
            return p, ""
        raise StudioError(
            "Provide either `artifact_id` or `audio_path` for diarization",
            error_code="invalid_request",
            stage="diarization",
            retryable=False,
            status_code=400,
        )

    def _detect_turns_stereo(
        self,
        stereo_16k: np.ndarray,
        vad: SileroVadSegmenter,
    ) -> list[DiarizationTurn]:
        """Run VAD independently on Left/Right channels so stereo speakers stay separated."""
        turns: list[DiarizationTurn] = []
        for ch_idx, (spk, ch_name) in enumerate((("Speaker 1", "left"), ("Speaker 2", "right"))):
            ch_audio = stereo_16k[:, ch_idx]
            if float(np.sqrt(np.mean(ch_audio**2))) < 1e-4:
                continue
            segs = vad.segment(ch_audio)
            if not segs and len(ch_audio) > 0:
                # Fallback energy envelope detection on separated stereo channel
                win = int(0.2 * TARGET_SAMPLE_RATE)
                active_start: float | None = None
                for pos in range(0, len(ch_audio), win):
                    rms = float(np.sqrt(np.mean(ch_audio[pos : pos + win] ** 2)))
                    t = pos / float(TARGET_SAMPLE_RATE)
                    if rms > 0.012 and active_start is None:
                        active_start = t
                    elif rms <= 0.012 and active_start is not None:
                        if t - active_start >= 0.25:
                            turns.append(
                                DiarizationTurn(
                                    round(active_start, 3),
                                    round(t, 3),
                                    spk,
                                    spk,
                                    0.95,
                                    False,
                                    [],
                                    channel=ch_name,
                                )
                            )
                        active_start = None
                if active_start is not None:
                    end_t = len(ch_audio) / float(TARGET_SAMPLE_RATE)
                    if end_t - active_start >= 0.25:
                        turns.append(
                            DiarizationTurn(
                                round(active_start, 3),
                                round(end_t, 3),
                                spk,
                                spk,
                                0.95,
                                False,
                                [],
                                channel=ch_name,
                            )
                        )
            else:
                for s in segs:
                    turns.append(
                        DiarizationTurn(
                            round(s.start_s, 3),
                            round(s.end_s, 3),
                            spk,
                            spk,
                            0.96,
                            False,
                            [],
                            channel=ch_name,
                        )
                    )
        turns.sort(key=lambda t: (t.start_s, t.end_s))
        return compute_turn_overlap(turns, min_overlap_s=0.10)

    def _detect_turns_acoustic(
        self,
        mono_16k: np.ndarray,
        vad: SileroVadSegmenter,
        *,
        num_speakers: int | None = None,
        min_speakers: int = 1,
        max_speakers: int = 6,
        unknown_margin: float = 0.02,
    ) -> list[DiarizationTurn]:
        """Cluster speech windows via Silero VAD + acoustic voiceprints, preserving uncertainty & overlap."""
        segs = vad.segment(mono_16k)
        if not segs and len(mono_16k) > 0:
            rms = float(np.sqrt(np.mean(mono_16k**2)))
            if rms > 0.005:
                from .vad import SpeechSegment

                dur = round(len(mono_16k) / float(TARGET_SAMPLE_RATE), 3)
                segs = [SpeechSegment(0, 0.0, dur, dur, mono_16k)]
        if not segs:
            return []

        # Build sliding acoustic windows inside each VAD speech segment
        win_samples = int(1.0 * TARGET_SAMPLE_RATE)
        hop_samples = int(0.45 * TARGET_SAMPLE_RATE)
        windows: list[tuple[float, float, np.ndarray]] = []
        for s in segs:
            n = len(s.samples)
            if n <= int(1.35 * TARGET_SAMPLE_RATE):
                windows.append((s.start_s, s.end_s, s.samples))
            else:
                pos = 0
                while pos < n:
                    end_pos = min(n, pos + win_samples)
                    sub = s.samples[pos:end_pos]
                    if len(sub) >= int(0.28 * TARGET_SAMPLE_RATE):
                        st = round(s.start_s + pos / float(TARGET_SAMPLE_RATE), 3)
                        en = round(s.start_s + end_pos / float(TARGET_SAMPLE_RATE), 3)
                        windows.append((st, en, sub))
                    if end_pos >= n:
                        break
                    pos += hop_samples

        if not windows:
            return []

        if len(windows) == 1 or (num_speakers is not None and num_speakers <= 1):
            return [
                DiarizationTurn(st, en, "Speaker 1", "Speaker 1", 0.92, False, [])
                for st, en, _ in windows
            ]

        embs = np.stack([_extract_speaker_embedding(w[2], TARGET_SAMPLE_RATE) for w in windows], axis=0)

        # Pick optimal speaker count `k` via cosine silhouette score when num_speakers is None
        max_k = min(max(1, max_speakers), len(windows))
        min_k = min(max(1, min_speakers), max_k)
        best_k = 1
        best_labels = np.zeros(len(windows), dtype=int)

        if num_speakers is not None:
            best_k = max(1, min(num_speakers, len(windows)))
            if best_k > 1:
                best_labels = AgglomerativeClustering(
                    n_clusters=best_k, metric="cosine", linkage="average"
                ).fit_predict(embs)
        else:
            best_sil = -1.0
            for k in range(max(2, min_k), min(max_k, len(windows) - 1) + 1):
                lbls = AgglomerativeClustering(
                    n_clusters=k, metric="cosine", linkage="average"
                ).fit_predict(embs)
                if len(set(lbls)) < 2:
                    continue
                sil = float(silhouette_score(embs, lbls, metric="cosine"))
                if sil > best_sil:
                    best_sil = sil
                    best_k = k
                    best_labels = lbls
            # Single speaker guard unless acoustic separation silhouette is meaningful
            if best_k > 1 and best_sil < 0.14:
                best_k = 1
                best_labels = np.zeros(len(windows), dtype=int)

        # Relabel cluster IDs in chronological order of first appearance -> Speaker 1, Speaker 2...
        remap: dict[int, str] = {}
        for lbl in best_labels:
            li = int(lbl)
            if li not in remap:
                remap[li] = f"Speaker {len(remap) + 1}"

        centroids: dict[str, np.ndarray] = {}
        for li, spk_name in remap.items():
            pts = embs[best_labels == li]
            c = np.mean(pts, axis=0)
            cn = float(np.linalg.norm(c))
            centroids[spk_name] = c / cn if cn > 1e-9 else c

        raw_turns: list[DiarizationTurn] = []
        for idx, (st, en, _) in enumerate(windows):
            assigned = remap[int(best_labels[idx])]
            if len(centroids) >= 2:
                sims = sorted(
                    ((float(np.dot(embs[idx], cent)), name) for name, cent in centroids.items()),
                    key=lambda kv: -kv[0],
                )
                top_sim, top_name = sims[0]
                second_sim, second_name = sims[1]
                margin = max(0.0, top_sim - second_sim)
                conf = round(max(0.0, min(1.0, 0.5 + margin * 2.5)), 3)
                # Preserve genuine ambiguity instead of overconfident assignment
                if margin < unknown_margin and (en - st) < 0.65:
                    raw_turns.append(
                        DiarizationTurn(
                            st, en, "speaker_unknown", "speaker_unknown", conf, True, sorted([top_name, second_name])
                        )
                    )
                    continue
                if margin < unknown_margin * 0.5:
                    raw_turns.append(
                        DiarizationTurn(
                            st, en, "speaker_unknown", "speaker_unknown", conf, False, []
                        )
                    )
                    continue
                is_overlap = margin < unknown_margin * 2.2 and top_sim > 0.72 and second_sim > 0.70
                ov_list = sorted([top_name, second_name]) if is_overlap else []
                raw_turns.append(
                    DiarizationTurn(st, en, top_name, top_name, conf, is_overlap, ov_list)
                )
            else:
                raw_turns.append(DiarizationTurn(st, en, assigned, assigned, 0.92, False, []))

        # Merge consecutive touching/overlapping turns from the same speaker without discarding overlaps
        merged: list[DiarizationTurn] = []
        for t in raw_turns:
            if (
                merged
                and merged[-1].raw_speaker == t.raw_speaker
                and t.start_s <= merged[-1].end_s + 0.18
                and not merged[-1].overlap
                and not t.overlap
            ):
                prev = merged[-1]
                merged[-1] = DiarizationTurn(
                    start_s=prev.start_s,
                    end_s=max(prev.end_s, t.end_s),
                    raw_speaker=prev.raw_speaker,
                    speaker=prev.speaker,
                    confidence=round((prev.confidence + t.confidence) / 2.0, 3),
                    overlap=False,
                    overlapping_speakers=[],
                    channel=prev.channel,
                )
            else:
                merged.append(t)
        return compute_turn_overlap(merged, min_overlap_s=0.05)

    def _detect_turns_pyannote(self, audio_path: Path, num_speakers: int | None) -> list[DiarizationTurn] | None:
        try:
            from services.model_manager import get_diarization_pipeline

            pipeline, err = get_diarization_pipeline(return_error=True)
            if pipeline is None or err:
                return None
            out = pipeline(str(audio_path), num_speakers=num_speakers) if num_speakers else pipeline(str(audio_path))
            turns: list[DiarizationTurn] = []
            for turn, _, spk in out.itertracks(yield_label=True):
                norm_spk = _normalize_speaker_label(str(spk))
                turns.append(
                    DiarizationTurn(
                        start_s=round(float(turn.start), 3),
                        end_s=round(float(turn.end), 3),
                        raw_speaker=norm_spk,
                        speaker=norm_spk,
                        confidence=0.95,
                        overlap=False,
                        overlapping_speakers=[],
                    )
                )
            return compute_turn_overlap(turns)
        except Exception:
            return None

    def _detect_turns_neural(
        self,
        mono_16k: np.ndarray,
        *,
        num_speakers: int | None = None,
        cluster_threshold: float = 0.5,
    ) -> list[DiarizationTurn] | None:
        """Run offline neural speaker diarization (pyannote-segmentation-3.0 + WeSpeaker ResNet34 LM ONNX)."""
        nd_dir = self.paths.models_dir / "studio_neural-diarizer"
        seg_onnx = nd_dir / "model.int8.onnx"
        if not seg_onnx.is_file():
            seg_onnx = nd_dir / "model.onnx"
        emb_onnx = nd_dir / "wespeaker_en_voxceleb_resnet34_LM.onnx"
        if not seg_onnx.is_file() or not emb_onnx.is_file() or len(mono_16k) < 1600:
            return None
        try:
            import sherpa_onnx

            cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
                segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                    pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg_onnx)),
                    num_threads=2,
                    provider="cpu",
                ),
                embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(emb_onnx),
                    num_threads=2,
                    provider="cpu",
                ),
                clustering=sherpa_onnx.FastClusteringConfig(
                    num_clusters=int(num_speakers) if num_speakers and num_speakers > 0 else -1,
                    threshold=float(cluster_threshold),
                ),
                min_duration_on=0.25,
                min_duration_off=0.35,
            )
            diarizer = sherpa_onnx.OfflineSpeakerDiarization(cfg)
            audio_arr = np.asarray(mono_16k, dtype=np.float32).reshape(-1)
            segs = diarizer.process(audio_arr).sort_by_start_time()
            turns: list[DiarizationTurn] = []
            spk_remapping: dict[int, str] = {}
            for seg in segs:
                sid_int = int(seg.speaker)
                if sid_int < 0:
                    spk_label = "speaker_unknown"
                else:
                    if sid_int not in spk_remapping:
                        spk_remapping[sid_int] = f"Speaker {len(spk_remapping) + 1}"
                    spk_label = spk_remapping[sid_int]
                turns.append(
                    DiarizationTurn(
                        start_s=round(float(seg.start), 3),
                        end_s=round(float(seg.end), 3),
                        raw_speaker=spk_label,
                        speaker=spk_label,
                        confidence=0.92,
                        overlap=False,
                        overlapping_speakers=[],
                    )
                )
            return compute_turn_overlap(turns, min_overlap_s=0.05) if turns else None
        except Exception:
            return None

    def _get_wespeaker_extractor(self, emb_onnx: Path, provider: str = "cpu") -> Any:
        key = f"{emb_onnx.resolve()}::{provider}"
        if not hasattr(self, "_wespeaker_cache"):
            self._wespeaker_cache: dict[str, Any] = {}
        cached = self._wespeaker_cache.get(key)
        if cached is not None:
            return cached
        import sherpa_onnx

        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(emb_onnx),
            num_threads=2,
            provider=provider,
        )
        inst = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self._wespeaker_cache[key] = inst
        return inst

    def _extract_wespeaker_embedding(self, window_audio: np.ndarray, extractor: Any) -> np.ndarray | None:
        arr = np.asarray(window_audio, dtype=np.float32).reshape(-1)
        if len(arr) < 1600:
            return None
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate=TARGET_SAMPLE_RATE, waveform=arr)
        stream.input_finished()
        if not extractor.is_ready(stream):
            return None
        vec = np.asarray(extractor.compute(stream), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 1e-9 else None

    def _detect_turns_neural_wespeaker(
        self,
        mono_16k: np.ndarray,
        vad: SileroVadSegmenter,
        *,
        num_speakers: int | None = None,
        min_speakers: int = 1,
        max_speakers: int = 8,
        similarity_threshold: float = 0.45,
        window_s: float = 2.0,
        step_s: float = 2.0,
        unknown_margin: float = 0.02,
    ) -> list[DiarizationTurn] | None:
        """Silero VAD segmentation + WeSpeaker ResNet34 LM neural embeddings + tunable cosine clustering."""
        nd_dir = self.paths.models_dir / "studio_neural-diarizer"
        emb_onnx = nd_dir / "wespeaker_en_voxceleb_resnet34_LM.onnx"
        if not emb_onnx.is_file() or len(mono_16k) < 1600:
            return None
        try:
            extractor = self._get_wespeaker_extractor(emb_onnx, provider="cpu")
        except Exception:
            return None

        segs = vad.segment(mono_16k, merge_gap_s=0.08, padding_s=0.03)
        if not segs and len(mono_16k) > 0:
            rms = float(np.sqrt(np.mean(mono_16k**2)))
            if rms > 0.005:
                from .vad import SpeechSegment

                dur = round(len(mono_16k) / float(TARGET_SAMPLE_RATE), 3)
                segs = [SpeechSegment(0, 0.0, dur, dur, mono_16k)]
        if not segs:
            return []

        win_samples = max(int(1.2 * TARGET_SAMPLE_RATE), int(window_s * TARGET_SAMPLE_RATE))
        min_tail = int(1.45 * TARGET_SAMPLE_RATE)
        min_sub = int(0.30 * TARGET_SAMPLE_RATE)
        windows: list[tuple[float, float, np.ndarray]] = []
        for s in segs:
            n = len(s.samples)
            if n <= int(win_samples + min_tail):
                if n >= min_sub:
                    windows.append((s.start_s, s.end_s, s.samples))
            else:
                pos = 0
                while pos < n:
                    rem = n - pos
                    # Absorb short trailing remainder into final chunk so tiny tail slices do not splinter clusters
                    end_pos = n if rem <= int(win_samples + min_tail) else pos + win_samples
                    sub = s.samples[pos:end_pos]
                    if len(sub) >= min_sub:
                        st = round(s.start_s + pos / float(TARGET_SAMPLE_RATE), 3)
                        en = round(s.start_s + end_pos / float(TARGET_SAMPLE_RATE), 3)
                        windows.append((st, en, sub))
                    pos = end_pos

        if not windows:
            return []

        valid_items: list[tuple[float, float, np.ndarray]] = []
        for st, en, sub in windows:
            vec = self._extract_wespeaker_embedding(sub, extractor)
            if vec is not None:
                valid_items.append((st, en, vec))
        if not valid_items:
            return None
        if len(valid_items) == 1 or (num_speakers is not None and num_speakers <= 1):
            return [
                DiarizationTurn(st, en, "Speaker 1", "Speaker 1", 0.94, False, [])
                for st, en, _ in valid_items
            ]

        embs = np.stack([item[2] for item in valid_items], axis=0)
        sim_thr = max(0.15, min(0.90, float(similarity_threshold)))

        if num_speakers is not None and num_speakers >= 2:
            k = max(1, min(int(num_speakers), len(valid_items)))
            labels = (
                AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(embs)
                if k > 1
                else np.zeros(len(valid_items), dtype=int)
            )
        else:
            dist_thr = 1.0 - sim_thr
            labels = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=dist_thr,
                metric="cosine",
                linkage="average",
            ).fit_predict(embs)
            uniq = np.unique(labels)
            max_k = min(max(1, max_speakers), len(valid_items))
            min_k = min(max(1, min_speakers), max_k)
            if len(uniq) > max_k:
                labels = AgglomerativeClustering(
                    n_clusters=max_k, metric="cosine", linkage="average"
                ).fit_predict(embs)
            elif len(uniq) < min_k and len(valid_items) >= min_k:
                labels = AgglomerativeClustering(
                    n_clusters=min_k, metric="cosine", linkage="average"
                ).fit_predict(embs)

            # Absorb sub-1s micro-sliver outlier clusters into closest major cluster when num_speakers is unconstrained
            cluster_durs: dict[int, float] = {}
            for idx_item, lb in enumerate(labels):
                cid = int(lb)
                st_i, en_i, _ = valid_items[idx_item]
                cluster_durs[cid] = cluster_durs.get(cid, 0.0) + max(0.0, en_i - st_i)
            major_cids = [cid for cid, dur in cluster_durs.items() if dur >= 1.0]
            if major_cids and len(major_cids) < len(cluster_durs):
                major_cents: dict[int, np.ndarray] = {}
                for cid in major_cids:
                    cvec = np.mean(embs[[i for i, l in enumerate(labels) if int(l) == cid]], axis=0)
                    cn = float(np.linalg.norm(cvec))
                    major_cents[cid] = cvec / cn if cn > 1e-9 else cvec
                new_labels = labels.copy()
                for idx_item, lb in enumerate(labels):
                    cid = int(lb)
                    if cid not in major_cids:
                        best_cid = max(major_cids, key=lambda mc: float(np.dot(embs[idx_item], major_cents[mc])))
                        if float(np.dot(embs[idx_item], major_cents[best_cid])) >= 0.18:
                            new_labels[idx_item] = best_cid
                labels = new_labels

        # Post-clustering centroid consolidation when num_speakers is unconstrained:
        # L2-normalized cluster centroids are much cleaner than single 2s windows and prevent over-splitting.
        if num_speakers is None:
            merge_cent_thr = max(0.32, sim_thr - 0.12)
            while True:
                cids = sorted({int(lb) for lb in labels})
                if len(cids) <= max(1, min_speakers):
                    break
                cents: dict[int, np.ndarray] = {}
                for cid in cids:
                    idxs = [i for i, lb in enumerate(labels) if int(lb) == cid]
                    c = np.mean(embs[idxs], axis=0)
                    cn = float(np.linalg.norm(c))
                    cents[cid] = c / cn if cn > 1e-9 else c
                best_pair: tuple[int, int] | None = None
                best_sim = -1.0
                for i_a in range(len(cids)):
                    for i_b in range(i_a + 1, len(cids)):
                        ca, cb = cids[i_a], cids[i_b]
                        sim = float(np.dot(cents[ca], cents[cb]))
                        if sim > best_sim:
                            best_sim = sim
                            best_pair = (ca, cb)
                if best_pair is None or best_sim < merge_cent_thr:
                    break
                keep_cid, drop_cid = best_pair
                labels = np.where(labels == drop_cid, keep_cid, labels)

        unique_clusters: list[int] = []
        for lb in labels:
            if int(lb) not in unique_clusters:
                unique_clusters.append(int(lb))
        cluster_names = {cid: f"Speaker {i + 1}" for i, cid in enumerate(unique_clusters)}
        centroids: dict[str, np.ndarray] = {}
        for cid in unique_clusters:
            idxs = [idx for idx, lb in enumerate(labels) if int(lb) == cid]
            c = np.mean(embs[idxs], axis=0)
            cnorm = float(np.linalg.norm(c))
            centroids[cluster_names[cid]] = c / cnorm if cnorm > 1e-9 else c

        raw_turns: list[DiarizationTurn] = []
        for idx, (st, en, _) in enumerate(valid_items):
            assigned = cluster_names[int(labels[idx])]
            emb = embs[idx]
            if len(centroids) >= 2:
                sims = sorted(
                    ((float(np.dot(emb, cvec)), cname) for cname, cvec in centroids.items()),
                    reverse=True,
                )
                top_sim, top_name = sims[0]
                second_sim, second_name = sims[1]
                margin = max(0.0, top_sim - second_sim)
                conf = round(min(0.99, max(0.35, 0.45 + 0.65 * max(0.0, top_sim) + 0.6 * margin)), 3)
                if top_sim < 0.20 and margin < unknown_margin * 0.5:
                    raw_turns.append(
                        DiarizationTurn(st, en, "speaker_unknown", "speaker_unknown", conf, False, [])
                    )
                    continue
                pair_cent_sim = float(np.dot(centroids[top_name], centroids[second_name]))
                is_overlap = (
                    (en - st) >= 0.40
                    and top_sim >= 0.50
                    and second_sim >= 0.50
                    and margin < max(0.03, unknown_margin * 1.5)
                    and pair_cent_sim < 0.38
                )
                ov_list = sorted([top_name, second_name]) if is_overlap else []
                raw_turns.append(
                    DiarizationTurn(st, en, top_name, top_name, conf, is_overlap, ov_list)
                )
            else:
                raw_turns.append(DiarizationTurn(st, en, assigned, assigned, 0.94, False, []))

        merged: list[DiarizationTurn] = []
        for t in raw_turns:
            if (
                merged
                and merged[-1].raw_speaker == t.raw_speaker
                and t.start_s <= merged[-1].end_s + 0.25
                and not merged[-1].overlap
                and not t.overlap
            ):
                prev = merged[-1]
                merged[-1] = DiarizationTurn(
                    start_s=prev.start_s,
                    end_s=max(prev.end_s, t.end_s),
                    raw_speaker=prev.raw_speaker,
                    speaker=prev.speaker,
                    confidence=round((prev.confidence + t.confidence) / 2.0, 3),
                    overlap=False,
                    overlapping_speakers=[],
                    channel=prev.channel,
                )
            else:
                merged.append(t)
        return compute_turn_overlap(merged, min_overlap_s=0.05)

    def _assign_speakers_to_segments(
        self,
        asr_segments: list[dict[str, Any]],
        asr_words: list[dict[str, Any]],
        turns: list[DiarizationTurn],
        speaker_map: dict[str, str],
    ) -> list[dict[str, Any]]:
        """Align ASR words & segments against speaker turns cleanly via VoiceStudio `resplit_segments_by_turns`."""
        from services.segmentation import Word, resplit_segments_by_turns

        if not asr_segments:
            return [
                {
                    "id": idx,
                    "start_s": t.start_s,
                    "end_s": t.end_s,
                    "raw_speaker": t.raw_speaker,
                    "speaker": speaker_map.get(t.raw_speaker, t.raw_speaker),
                    "text": "",
                    "confidence": t.confidence,
                    "overlap": t.overlap,
                    "overlapping_speakers": [
                        speaker_map.get(s, s) for s in t.overlapping_speakers
                    ],
                    "words": [],
                }
                for idx, t in enumerate(turns, start=1)
            ]

        seg_inputs = [
            {
                "id": seg.get("id", idx),
                "start": float(seg.get("start_s", 0.0)),
                "end": float(seg.get("end_s", 0.0)),
                "text": str(seg.get("text") or "").strip(),
                "confidence": float(seg.get("confidence", 1.0)),
                "words": list(seg.get("words") or []),
            }
            for idx, seg in enumerate(asr_segments, start=1)
        ]

        word_objs: list[Word] = []
        for w in asr_words:
            wt = str(w.get("word") or "").strip()
            if not wt:
                continue
            word_objs.append(
                Word(start=float(w.get("start_s", 0.0)), end=float(w.get("end_s", 0.0)), text=wt)
            )

        turn_dicts = [
            {"start": t.start_s, "end": t.end_s, "speaker": t.raw_speaker}
            for t in turns
        ]
        resplit: list[dict[str, Any]] = (
            resplit_segments_by_turns(seg_inputs, word_objs, turn_dicts) if word_objs and turn_dicts else seg_inputs
        )

        out_segments: list[dict[str, Any]] = []
        for idx, seg in enumerate(resplit, start=1):
            st = round(float(seg["start"]) if isinstance(seg.get("start"), (int, float, str)) else 0.0, 3)
            en = round(float(seg["end"]) if isinstance(seg.get("end"), (int, float, str)) else 0.0, 3)
            raw_spk = str(seg.get("speaker_id") or "").strip()

            # Majority overlap check when segment had no word-level label
            ov_flag = False
            ov_speakers: set[str] = set()
            best_overlap = 0.0
            best_turn_spk = raw_spk or "speaker_unknown"
            conf = float(seg["confidence"]) if isinstance(seg.get("confidence"), (int, float, str)) else 1.0

            for t in turns:
                ov = min(en, t.end_s) - max(st, t.start_s)
                if ov > 0.04:
                    ov_speakers.add(t.raw_speaker)
                    if t.overlap:
                        ov_flag = True
                        ov_speakers.update(t.overlapping_speakers)
                    if ov > best_overlap:
                        best_overlap = ov
                        best_turn_spk = t.raw_speaker
                        conf = t.confidence

            if not raw_spk:
                raw_spk = best_turn_spk if best_overlap > 0 else "speaker_unknown"
            if len([s for s in ov_speakers if s != "speaker_unknown"]) > 1:
                ov_flag = True

            mapped_spk = "speaker_unknown" if raw_spk == "speaker_unknown" else speaker_map.get(raw_spk, raw_spk)
            mapped_ov = sorted("speaker_unknown" if s == "speaker_unknown" else speaker_map.get(s, s) for s in ov_speakers)
            out_segments.append(
                {
                    "id": idx,
                    "start_s": st,
                    "end_s": max(st, en),
                    "raw_speaker": raw_spk,
                    "speaker": mapped_spk,
                    "text": str(seg.get("text") or "").strip(),
                    "confidence": round(conf, 3),
                    "overlap": ov_flag,
                    "overlapping_speakers": mapped_ov,
                    "words": seg.get("words") or [],
                }
            )
        return out_segments

    def _write_exports(
        self,
        diar_payload: dict[str, Any],
        *,
        stem: str,
        formats: list[str],
        source_artifact_id: str = "",
        job_id: str = "",
    ) -> tuple[dict[str, str], list[str]]:
        export_dir = self.paths.artifacts_dir / "diarization"
        export_dir.mkdir(parents=True, exist_ok=True)
        exports: dict[str, str] = {}
        uris: list[str] = []
        parent_ids = [source_artifact_id] if source_artifact_id else []
        tag = f"{stem}_{diar_payload['diarization_id']}"

        writers: dict[str, tuple[str, str, str]] = {}
        if "json" in formats:
            writers["json"] = (f"{tag}.json", json.dumps(diar_payload, indent=2), "application/json")
        if "srt" in formats:
            writers["srt"] = (
                f"{tag}.srt",
                segments_to_srt(diar_payload["segments"], include_speaker=True),
                "application/x-subrip",
            )
        if "vtt" in formats:
            writers["vtt"] = (f"{tag}.vtt", segments_to_vtt(diar_payload["segments"], include_speaker=True), "text/vtt")
        if "md" in formats:
            writers["md"] = (f"{tag}.md", transcript_to_markdown(diar_payload), "text/markdown")
        if "summary_md" in formats or "summary" in formats:
            writers["summary_md"] = (
                f"{tag}_summary.md",
                _meeting_summary_markdown(diar_payload),
                "text/markdown",
            )

        for fmt_key, (fname, content, mime) in writers.items():
            fpath = export_dir / fname
            fpath.write_text(content, encoding="utf-8")
            rec = self.artifacts.register_file(
                fpath,
                kind=f"diarization_{fmt_key}",
                media_type=mime,
                parent_ids=parent_ids,
                job_id=job_id,
                task="diarization",
                model_id=str(diar_payload.get("asr_model_id") or diar_payload.get("diarization_backend") or ""),
                parameters={
                    "diarization_id": diar_payload["diarization_id"],
                    "format": fmt_key,
                    "speaker_map": diar_payload.get("speaker_map", {}),
                },
            )
            exports[fmt_key] = rec["uri"]
            uris.append(rec["uri"])
        return exports, uris

    def diarize(
        self,
        *,
        artifact_id: str = "",
        audio_path: str = "",
        asr_model_id: str = "auto",
        diarization_backend: str = "auto",
        num_speakers: int | None = None,
        min_speakers: int = 1,
        max_speakers: int = 6,
        channel_mode: str = "auto",
        language: str = "",
        hotwords: str = "",
        speaker_map: dict[str, str] | None = None,
        export_formats: list[str] | None = None,
        unknown_margin: float = 0.02,
        cluster_threshold: float = 0.45,
        job_id: str = "",
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Run end-to-end Core-leased diarization, ASR alignment, and multi-format export."""
        t0 = time.perf_counter()
        src_path, resolved_art_id = self._resolve_source(artifact_id, audio_path)
        s_map = {str(k): str(v) for k, v in (speaker_map or {}).items()}
        formats = [f.lower() for f in (export_formats or ["json", "srt", "vtt", "md", "summary_md"])]
        backend_req = (diarization_backend or "auto").strip().lower()
        ch_mode = (channel_mode or "auto").strip().lower()

        if cancel_event is not None and cancel_event.is_set():
            raise StudioError(
                "Cancelled before diarization",
                error_code="cancelled",
                stage="diarization",
                retryable=False,
                status_code=499,
            )

        raw_multi, sr = _load_raw_multichannel(src_path)
        duration_s = round(raw_multi.shape[0] / float(sr), 3)
        vad = self._get_vad()

        # Check dual-channel stereo independence BEFORE any mono fold-down
        has_stereo_separation = False
        if raw_multi.shape[1] >= 2 and ch_mode in {"auto", "stereo"}:
            l_ch, r_ch = raw_multi[:, 0], raw_multi[:, 1]
            diff_rms = float(np.sqrt(np.mean((l_ch - r_ch) ** 2)))
            l_rms = float(np.sqrt(np.mean(l_ch**2)))
            r_rms = float(np.sqrt(np.mean(r_ch**2)))
            # Distinct speakers across channels produce significant L-R difference
            if ch_mode == "stereo" or (diff_rms > 0.015 and l_rms > 0.005 and r_rms > 0.005):
                has_stereo_separation = True

        used_backend = backend_req
        turns: list[DiarizationTurn] = []

        lease_req = LeaseRequest(
            task_type="diarization",
            engine="gpu-slot",
            model=f"studio/diarization-{backend_req}",
            vram_est_mb=1000 if backend_req == "pyannote" else 0,
            ram_est_mb=450 if backend_req in {"auto", "neural", "sherpa_pyannote"} else 1200,
        )
        with self.resources.acquire_context(lease_req, wait_timeout_sec=10.0, cancel_event=cancel_event):
            if has_stereo_separation:
                used_backend = "stereo_channels"
                turns = self._detect_turns_stereo(raw_multi, vad)
            elif backend_req in {"auto", "pyannote", "neural", "neural_wespeaker", "sherpa_pyannote", "sherpa_pyannote_neural"}:
                pya_turns = self._detect_turns_pyannote(src_path, num_speakers) if backend_req in {"auto", "pyannote"} else None
                if pya_turns is not None:
                    used_backend = "pyannote"
                    turns = pya_turns
                else:
                    mono = raw_multi.mean(axis=1).astype(np.float32) if raw_multi.shape[1] > 1 else raw_multi[:, 0]
                    if backend_req in {"auto", "neural", "neural_wespeaker", "sherpa_pyannote_neural"}:
                        ws_turns = self._detect_turns_neural_wespeaker(
                            mono,
                            vad,
                            num_speakers=num_speakers,
                            min_speakers=min_speakers,
                            max_speakers=max_speakers,
                            similarity_threshold=cluster_threshold,
                            unknown_margin=unknown_margin,
                        )
                        if ws_turns is not None:
                            used_backend = "neural_wespeaker"
                            turns = ws_turns
                        else:
                            neural_turns = self._detect_turns_neural(
                                mono, num_speakers=num_speakers, cluster_threshold=cluster_threshold
                            )
                            if neural_turns is not None:
                                used_backend = "sherpa_pyannote_neural"
                                turns = neural_turns
                            else:
                                used_backend = "acoustic_cluster"
                                turns = self._detect_turns_acoustic(
                                    mono,
                                    vad,
                                    num_speakers=num_speakers,
                                    min_speakers=min_speakers,
                                    max_speakers=max_speakers,
                                    unknown_margin=unknown_margin,
                                )
                    else:
                        neural_turns = self._detect_turns_neural(
                            mono, num_speakers=num_speakers, cluster_threshold=cluster_threshold
                        )
                        if neural_turns is not None:
                            used_backend = "sherpa_pyannote_neural"
                            turns = neural_turns
                        else:
                            used_backend = "acoustic_cluster"
                            turns = self._detect_turns_acoustic(
                                mono,
                                vad,
                                num_speakers=num_speakers,
                                min_speakers=min_speakers,
                                max_speakers=max_speakers,
                                unknown_margin=unknown_margin,
                            )
            else:
                used_backend = "acoustic_cluster"
                mono = raw_multi.mean(axis=1).astype(np.float32) if raw_multi.shape[1] > 1 else raw_multi[:, 0]
                turns = self._detect_turns_acoustic(
                    mono,
                    vad,
                    num_speakers=num_speakers,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                    unknown_margin=unknown_margin,
                )

        if has_stereo_separation:
            # Transcribe left and right channels independently to guarantee zero cross-channel interference
            all_asr_segs: list[dict[str, Any]] = []
            all_asr_words: list[dict[str, Any]] = []
            channel_texts: list[str] = []
            tmp_dir = self.paths.artifacts_dir / "diarization" / "_tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            resolved_asr_model = asr_model_id
            detected_lang = language or "en"
            for ch_idx, ch_spk in ((0, "Speaker 1"), (1, "Speaker 2")):
                ch_wav = tmp_dir / f"{src_path.stem}_ch{ch_idx}_{int(time.time() * 1000)}.wav"
                try:
                    sf.write(str(ch_wav), raw_multi[:, ch_idx], sr, subtype="PCM_16")
                    res_ch = self.asr.transcribe_file(
                        ch_wav,
                        model_id=asr_model_id,
                        language=language,
                        hotwords=hotwords,
                        use_vad=True,
                        export_formats=[],
                        job_id=job_id,
                        cancel_event=cancel_event,
                    )
                    resolved_asr_model = str(res_ch.get("model_id") or resolved_asr_model)
                    detected_lang = str(res_ch.get("language") or detected_lang)
                    if res_ch.get("text"):
                        channel_texts.append(f"[{ch_spk}] {res_ch['text']}")
                    for s in res_ch.get("segments") or []:
                        sd = dict(s)
                        sd["speaker_id"] = ch_spk
                        all_asr_segs.append(sd)
                    all_asr_words.extend(res_ch.get("words") or [])
                finally:
                    ch_wav.unlink(missing_ok=True)
            all_asr_segs.sort(key=lambda s: float(s.get("start_s", 0.0)))
            asr_out = {
                "model_id": resolved_asr_model,
                "language": detected_lang,
                "text": " ".join(channel_texts).strip(),
                "segments": all_asr_segs,
                "words": all_asr_words,
            }
            segments: list[dict[str, Any]] = []
            for idx, seg in enumerate(all_asr_segs, start=1):
                st = round(float(seg.get("start_s", 0.0)), 3)
                en = round(float(seg.get("end_s", 0.0)), 3)
                raw_spk = str(seg.get("speaker_id") or "Speaker 1")
                mapped_spk = s_map.get(raw_spk, raw_spk)
                ov_spks = {t.raw_speaker for t in turns if min(en, t.end_s) - max(st, t.start_s) > 0.05}
                segments.append(
                    {
                        "id": idx,
                        "start_s": st,
                        "end_s": max(st, en),
                        "raw_speaker": raw_spk,
                        "speaker": mapped_spk,
                        "text": str(seg.get("text") or "").strip(),
                        "confidence": float(seg.get("confidence", 0.95)),
                        "overlap": len(ov_spks) > 1 or any(
                            t.overlap and min(en, t.end_s) - max(st, t.start_s) > 0.05 for t in turns
                        ),
                        "overlapping_speakers": sorted(s_map.get(s, s) for s in ov_spks) if len(ov_spks) > 1 else [],
                        "words": seg.get("words") or [],
                    }
                )
        else:
            asr_out = self.asr.transcribe_file(
                src_path,
                model_id=asr_model_id,
                language=language,
                hotwords=hotwords,
                use_vad=True,
                export_formats=[],
                job_id=job_id,
                source_artifact_id=resolved_art_id,
                cancel_event=cancel_event,
            )
            segments = self._assign_speakers_to_segments(
                asr_out.get("segments") or [],
                asr_out.get("words") or [],
                turns,
                s_map,
            )

        diar_id = f"diar-{uuid.uuid4().hex[:12]}"
        summary = extract_meeting_summary(segments, duration_s=duration_s)
        elapsed_s = round(max(1e-4, time.perf_counter() - t0), 3)
        turn_confs = [float(t.confidence) for t in turns] if turns else [0.0]
        unknown_turns = sum(1 for t in turns if t.raw_speaker == "speaker_unknown")
        spk_count_conf = round(max(0.1, min(0.99, (sum(turn_confs) / len(turn_confs)) - 0.1 * unknown_turns)), 3)
        uncertainty_reason = ""
        if unknown_turns > 0:
            uncertainty_reason = f"{unknown_turns} turn(s) marked speaker_unknown due to low centroid margin"
        elif used_backend == "acoustic_cluster":
            uncertainty_reason = "acoustic_cluster fallback used (lower speaker separation confidence than neural)"

        payload: dict[str, Any] = {
            "ok": True,
            "diarization_id": diar_id,
            "source_artifact_id": resolved_art_id,
            "source_audio_path": str(src_path),
            "diarization_backend": used_backend,
            "asr_model_id": asr_out.get("model_id", asr_model_id),
            "language": asr_out.get("language", language or "en"),
            "duration_s": duration_s,
            "elapsed_s": elapsed_s,
            "stereo_preserved": has_stereo_separation,
            "speaker_count_confidence": spk_count_conf,
            "uncertainty_reason": uncertainty_reason,
            "speaker_map": s_map,
            "turns": [
                {
                    **t.to_dict(),
                    "speaker": "speaker_unknown" if t.raw_speaker == "speaker_unknown" else s_map.get(t.raw_speaker, t.raw_speaker),
                    "overlapping_speakers": [
                        "speaker_unknown" if s == "speaker_unknown" else s_map.get(s, s) for s in t.overlapping_speakers
                    ],
                }
                for t in turns
            ],
            "segments": segments,
            "summary": summary,
            "text": asr_out.get("text", ""),
        }
        exports, uris = self._write_exports(
            payload,
            stem=src_path.stem,
            formats=formats,
            source_artifact_id=resolved_art_id,
            job_id=job_id,
        )
        payload["exports"] = exports
        payload["artifact_uris"] = uris

        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO studio_diarization_sessions (
                    diarization_id, source_artifact_id, source_audio_path, backend, language,
                    speaker_map_json, result_json, artifact_uris_json, created_utc, updated_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    diar_id,
                    resolved_art_id,
                    str(src_path),
                    used_backend,
                    str(payload["language"]),
                    json.dumps(s_map),
                    json.dumps(payload),
                    json.dumps(uris),
                    now,
                    now,
                ),
            )
        return payload

    def get_session(self, diarization_id: str) -> dict[str, Any]:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM studio_diarization_sessions WHERE diarization_id = ?",
                (diarization_id,),
            ).fetchone()
        if row is None:
            raise StudioError(
                f"Diarization session not found: {diarization_id}",
                error_code="diarization_not_found",
                stage="diarization",
                retryable=False,
                status_code=404,
            )
        return json.loads(row["result_json"])

    def apply_speaker_map(
        self,
        diarization_id: str,
        speaker_map: dict[str, str],
        *,
        export_formats: list[str] | None = None,
    ) -> dict[str, Any]:
        """Update human speaker labels for an existing diarization session and regenerate exports."""
        with self._lock:
            payload = self.get_session(diarization_id)
            merged_map = {**dict(payload.get("speaker_map") or {}), **{str(k): str(v) for k, v in speaker_map.items()}}
            payload["speaker_map"] = merged_map

            for t in payload.get("turns") or []:
                raw_spk = str(t.get("raw_speaker") or "speaker_unknown")
                t["speaker"] = "speaker_unknown" if raw_spk == "speaker_unknown" else merged_map.get(raw_spk, raw_spk)
                t["overlapping_speakers"] = [
                    "speaker_unknown" if s == "speaker_unknown" else merged_map.get(s, s)
                    for s in (t.get("overlapping_speakers") or [])
                ]

            for seg in payload.get("segments") or []:
                raw_spk = str(seg.get("raw_speaker") or "speaker_unknown")
                seg["speaker"] = "speaker_unknown" if raw_spk == "speaker_unknown" else merged_map.get(raw_spk, raw_spk)
                if seg.get("overlapping_speakers"):
                    # Map using raw overlap turns if stored or direct mapping
                    seg["overlapping_speakers"] = [
                        merged_map.get(s, s) for s in (seg.get("overlapping_speakers") or [])
                    ]

            payload["summary"] = extract_meeting_summary(
                payload.get("segments") or [], duration_s=float(payload.get("duration_s", 0.0))
            )
            src_stem = Path(str(payload.get("source_audio_path") or "meeting.wav")).stem
            formats = [f.lower() for f in (export_formats or ["json", "srt", "vtt", "md", "summary_md"])]
            exports, uris = self._write_exports(
                payload,
                stem=src_stem,
                formats=formats,
                source_artifact_id=str(payload.get("source_artifact_id") or ""),
            )
            payload["exports"] = exports
            payload["artifact_uris"] = uris

            now = utc_now_iso()
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    UPDATE studio_diarization_sessions
                    SET speaker_map_json = ?, result_json = ?, artifact_uris_json = ?, updated_utc = ?
                    WHERE diarization_id = ?
                    """,
                    (json.dumps(merged_map), json.dumps(payload), json.dumps(uris), now, diarization_id),
                )
            return payload


def evaluate_diarization(
    reference_turns: list[tuple[float, float, str]],
    hypothesis_turns: list[dict[str, Any]],
    *,
    step_s: float = 0.02,
) -> dict[str, Any]:
    """Evaluate DER, JER, speaker-count error, and overlap recall with optimal speaker matching."""
    from scipy.optimize import linear_sum_assignment

    max_end = max(
        [float(e) for _, e, _ in reference_turns]
        + [float(t.get("end_s", 0.0)) for t in hypothesis_turns]
        + [0.1]
    )
    n_frames = max(1, int(math.ceil(max_end / step_s)))
    ref_spks = sorted({str(s) for _, _, s in reference_turns})
    hyp_spks = sorted({str(t.get("raw_speaker") or t.get("speaker") or "") for t in hypothesis_turns if str(t.get("raw_speaker") or t.get("speaker") or "") != "speaker_unknown"})

    ref_frames: list[set[str]] = [set() for _ in range(n_frames)]
    hyp_frames: list[set[str]] = [set() for _ in range(n_frames)]
    for st, en, spk in reference_turns:
        i0 = max(0, int(round(st / step_s)))
        i1 = min(n_frames, int(round(en / step_s)))
        for idx in range(i0, i1):
            ref_frames[idx].add(str(spk))
    for t in hypothesis_turns:
        st = float(t.get("start_s", 0.0))
        en = float(t.get("end_s", 0.0))
        spks = [str(t.get("raw_speaker") or t.get("speaker") or "")]
        if t.get("overlap") and t.get("overlapping_speakers"):
            spks = [str(s) for s in t["overlapping_speakers"]]
        i0 = max(0, int(round(st / step_s)))
        i1 = min(n_frames, int(round(en / step_s)))
        for idx in range(i0, i1):
            for s in spks:
                if s and s != "speaker_unknown":
                    hyp_frames[idx].add(s)

    mapping: dict[str, str] = {}
    if ref_spks and hyp_spks:
        co = np.zeros((len(ref_spks), len(hyp_spks)), dtype=np.float64)
        for idx in range(n_frames):
            for r_i, rs in enumerate(ref_spks):
                if rs in ref_frames[idx]:
                    for h_i, hs in enumerate(hyp_spks):
                        if hs in hyp_frames[idx]:
                            co[r_i, h_i] += 1.0
        row_ind, col_ind = linear_sum_assignment(-co)
        for r_i, h_i in zip(row_ind, col_ind):
            if co[r_i, h_i] > 0:
                mapping[hyp_spks[h_i]] = ref_spks[r_i]

    total_ref_speech = 0
    miss = 0
    fa = 0
    conf = 0
    ref_ov_frames = 0
    hyp_ov_frames = 0
    both_ov_frames = 0
    ref_frame_counts: dict[str, int] = {s: 0 for s in ref_spks}
    hyp_mapped_counts: dict[str, int] = {s: 0 for s in ref_spks}
    inter_counts: dict[str, int] = {s: 0 for s in ref_spks}

    for idx in range(n_frames):
        r_set = ref_frames[idx]
        h_mapped = {mapping.get(h, f"__unmapped_{h}") for h in hyp_frames[idx]}
        n_r = len(r_set)
        n_h = len(h_mapped)
        total_ref_speech += n_r
        matched = len(r_set & h_mapped)
        if n_r > n_h:
            miss += n_r - n_h
            conf += max(0, n_h - matched)
        elif n_h > n_r:
            fa += n_h - n_r
            conf += max(0, n_r - matched)
        else:
            conf += max(0, n_r - matched)

        if n_r >= 2:
            ref_ov_frames += 1
        if n_h >= 2:
            hyp_ov_frames += 1
        if n_r >= 2 and n_h >= 2:
            both_ov_frames += 1

        for s in ref_spks:
            in_r = s in r_set
            in_h = s in h_mapped
            if in_r:
                ref_frame_counts[s] += 1
            if in_h:
                hyp_mapped_counts[s] += 1
            if in_r and in_h:
                inter_counts[s] += 1

    denom = max(1, total_ref_speech)
    der = (miss + fa + conf) / float(denom)
    jers: list[float] = []
    for s in ref_spks:
        union = ref_frame_counts[s] + hyp_mapped_counts[s] - inter_counts[s]
        if union > 0:
            jers.append(1.0 - (inter_counts[s] / float(union)))
    jer = float(sum(jers) / len(jers)) if jers else 0.0

    return {
        "ok": True,
        "ref_speaker_count": len(ref_spks),
        "hyp_speaker_count": len(hyp_spks),
        "speaker_count_error": len(hyp_spks) - len(ref_spks),
        "der": round(der, 4),
        "jer": round(jer, 4),
        "miss_rate": round(miss / float(denom), 4),
        "false_alarm_rate": round(fa / float(denom), 4),
        "confusion_rate": round(conf / float(denom), 4),
        "overlap_recall": round(both_ov_frames / float(ref_ov_frames), 4) if ref_ov_frames > 0 else 1.0,
        "overlap_precision": round(both_ov_frames / float(hyp_ov_frames), 4) if hyp_ov_frames > 0 else 1.0,
        "speaker_mapping": mapping,
    }
