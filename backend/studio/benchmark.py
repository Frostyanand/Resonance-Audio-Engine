"""Reproducible ASR & Indian English benchmark suite evaluating WER, CER, entities, tokens, RTF, and Core co-residency."""

from __future__ import annotations

import importlib
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .asr import AudioTranscriber
from .errors import StudioError
from .paths import StudioPaths
from .resource_adapter import CoreResourceAdapter, LeaseRequest


@dataclass(frozen=True)
class BenchmarkCase:
    """Single labeled audio clip in the Indian English benchmark corpus."""

    case_id: str
    category: str
    reference_text: str
    audio_path: Path
    target_entities: tuple[str, ...] = ()
    target_tokens: tuple[str, ...] = ()


_DEFAULT_SYNTH_SPECS: tuple[dict[str, Any], ...] = (
    {
        "case_id": "in_tech_dictation",
        "category": "tech_dictation",
        "voice": "male",
        "text": "Deploy the FastAPI and PostgreSQL service on localhost port eleven thousand four hundred forty with WebSocket streaming and PyTorch CUDA acceleration.",
        "entities": ("fastapi", "postgresql", "localhost", "websocket", "pytorch", "cuda"),
        "tokens": ("11440",),
    },
    {
        "case_id": "in_cities_upi",
        "category": "indian_names_cities",
        "voice": "female",
        "text": "Please transfer rupees twelve thousand five hundred to Anurag Sharma in Bengaluru via UPI using the Hyderabad IFSC code before five PM.",
        "entities": ("anurag", "sharma", "bengaluru", "upi", "hyderabad", "ifsc"),
        "tokens": ("12500", "5"),
    },
    {
        "case_id": "in_govt_commerce",
        "category": "indian_commerce_geography",
        "voice": "male",
        "text": "The RBI circular updates GST compliance rules for businesses operating across Maharashtra, Karnataka, and Thiruvananthapuram.",
        "entities": ("rbi", "gst", "maharashtra", "karnataka", "thiruvananthapuram"),
        "tokens": (),
    },
    {
        "case_id": "in_phone_ticket",
        "category": "alphanumeric_phone",
        "voice": "female",
        "text": "Customer support ticket A seven four two B is assigned to Priya Nair on mobile nine eight seven six five four three two one zero.",
        "entities": ("priya", "nair"),
        "tokens": ("7", "4", "2", "9", "8", "5", "0"),
    },
    {
        "case_id": "in_hinglish_ops",
        "category": "code_mixed_ops",
        "voice": "male",
        "text": "Haan check karo whether Jarvis Core released the GPU slot before starting the audiobook export job, theek hai.",
        "entities": ("jarvis", "core", "gpu", "audiobook"),
        "tokens": (),
    },
    {
        "case_id": "in_hardware_local",
        "category": "numbers_units",
        "voice": "female",
        "text": "Our cloud bill dropped from four thousand five hundred rupees per month to zero because every model runs locally on RTX forty fifty with six gigabytes VRAM.",
        "entities": ("rtx", "vram"),
        "tokens": ("0", "6"),
    },
)

_WORD_TO_DIGIT: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "forty": "40",
    "fifty": "50",
    "hundred": "100",
    "thousand": "1000",
}


def normalize_eval_text(text: str) -> str:
    """Normalize English/Indian-English text for consistent WER/CER/token scoring."""
    s = (text or "").lower()
    s = s.replace("rs.", "rupees").replace("₹", "rupees ").replace("inr", "rupees")
    s = s.replace("-", " ")
    # Collapse commas inside numbers (12,500 -> 12500) and expand joined units (5pm -> 5 pm, 6gb -> 6 gb)
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = re.sub(r"(\d)(pm|am|gb|mb|tb|k)\b", r"\1 \2", s)
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Canonicalize standard spelled-out benchmark numerals to match ASR numeric formatting fairly
    for spoken, digits in (
        ("eleven thousand four hundred forty", "11440"),
        ("twelve thousand five hundred", "12500"),
        ("four thousand five hundred", "4500"),
        ("forty fifty", "4050"),
        ("nine eight seven six five four three two one zero", "9876543210"),
        ("six gigabytes", "6 gb"),
        ("five pm", "5 pm"),
    ):
        s = s.replace(spoken, digits)
    return s


def _levenshtein(a: list[str] | str, b: list[str] | str) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate between reference and hypothesis strings."""
    ref_words = normalize_eval_text(reference).split()
    hyp_words = normalize_eval_text(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return round(_levenshtein(ref_words, hyp_words) / float(len(ref_words)), 4)


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate between normalized reference and hypothesis strings."""
    ref_c = normalize_eval_text(reference).replace(" ", "")
    hyp_c = normalize_eval_text(hypothesis).replace(" ", "")
    if not ref_c:
        return 0.0 if not hyp_c else 1.0
    return round(_levenshtein(ref_c, hyp_c) / float(len(ref_c)), 4)


def _canonical_token_stream(text: str) -> str:
    norm = normalize_eval_text(text)
    words = norm.split()
    mapped = [_WORD_TO_DIGIT.get(w, w) for w in words]
    joined = "".join(mapped)
    # Collapse "eleven thousand four hundred forty" style numbers softly for match probes
    joined = joined.replace("111000410040", "11440").replace("1210005100", "12500")
    return " ".join(mapped) + " " + joined


def compute_entity_accuracy(hypothesis: str, entities: tuple[str, ...]) -> float:
    """Fraction of target domain/Indian entities present in hypothesis."""
    if not entities:
        return 1.0
    hyp_flat = normalize_eval_text(hypothesis).replace(" ", "")
    hits = 0
    for ent in entities:
        e_norm = normalize_eval_text(ent).replace(" ", "")
        if e_norm and e_norm in hyp_flat:
            hits += 1
    return round(hits / float(len(entities)), 4)


def compute_token_accuracy(hypothesis: str, tokens: tuple[str, ...]) -> float:
    """Fraction of target numeric/alphanumeric tokens present after digit canonicalization."""
    if not tokens:
        return 1.0
    stream = _canonical_token_stream(hypothesis).replace(" ", "")
    hits = 0
    for tok in tokens:
        t_norm = normalize_eval_text(tok).replace(" ", "")
        if t_norm and t_norm in stream:
            hits += 1
    return round(hits / float(len(tokens)), 4)


def _ensure_indian_english_corpus(paths: StudioPaths) -> list[BenchmarkCase]:
    corpus_dir = paths.data_dir / "benchmarks" / "indian_english"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = corpus_dir / "corpus_manifest.json"

    cases: list[BenchmarkCase] = []
    # 1. Include staged real human noisy English clip if available
    f1_wav = paths.jarvis_root / "_staged_audio_models" / "asr" / "qwen3-asr-0.6b-int8" / "test_wavs" / "f1_noise.wav"
    if f1_wav.is_file():
        cases.append(
            BenchmarkCase(
                case_id="real_f1_noise_en",
                category="noisy_real_speech",
                reference_text="Okay, Charles. It looks like we have a problem with the radio. What happened? Yeah, someone spilled water on their machine. I uh, yeah. Charles, can you hear us? Mamma mia.",
                audio_path=f1_wav,
                target_entities=("charles", "radio", "water"),
                target_tokens=(),
            )
        )

    # 2. Synthesize Indian-accented benchmark speech clips cleanly via staged Indic Tiny TTS if missing
    indic_dir = paths.jarvis_root / "_staged_audio_models" / "tts" / "indic-tiny-tts-english"
    missing_specs = [
        spec for spec in _DEFAULT_SYNTH_SPECS if not (corpus_dir / f"{spec['case_id']}.wav").is_file()
    ]
    if missing_specs and indic_dir.is_dir():
        if str(indic_dir) not in sys.path:
            sys.path.insert(0, str(indic_dir))
        tiny_tts_mod = importlib.import_module("indic_tiny_tts.infer")
        TinyTTS = tiny_tts_mod.TinyTTS

        tts = TinyTTS(indic_dir, device="cpu", threads=4)
        for spec in missing_specs:
            wav = tts.synthesize(spec["text"], voice=spec["voice"], speed=1.0, seed=42)
            out_path = corpus_dir / f"{spec['case_id']}.wav"
            sf.write(str(out_path), np.asarray(wav, dtype=np.float32), tts.sample_rate, subtype="FLOAT")

    for spec in _DEFAULT_SYNTH_SPECS:
        p = corpus_dir / f"{spec['case_id']}.wav"
        if p.is_file():
            cases.append(
                BenchmarkCase(
                    case_id=spec["case_id"],
                    category=spec["category"],
                    reference_text=spec["text"],
                    audio_path=p,
                    target_entities=tuple(spec["entities"]),
                    target_tokens=tuple(spec["tokens"]),
                )
            )

    manifest_path.write_text(
        json.dumps(
            [
                {
                    "case_id": c.case_id,
                    "category": c.category,
                    "reference_text": c.reference_text,
                    "audio_path": str(c.audio_path),
                    "target_entities": list(c.target_entities),
                    "target_tokens": list(c.target_tokens),
                }
                for c in cases
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    return cases


def _measure_ram_mb() -> int:
    try:
        import psutil

        return int(round(psutil.Process().memory_info().rss / (1024 * 1024)))
    except Exception:
        return 0


def run_asr_indian_english_benchmark(
    paths: StudioPaths,
    transcriber: AudioTranscriber,
    resources: CoreResourceAdapter,
    *,
    candidates: list[tuple[str, str]] | None = None,
    test_coresidency: bool = True,
) -> dict[str, Any]:
    """Execute Indian English ASR shootout across candidates & Dev Kit Ollama co-residency."""
    cases = _ensure_indian_english_corpus(paths)
    if not cases:
        raise StudioError(
            "No Indian English benchmark audio clips available",
            error_code="benchmark_corpus_empty",
            stage="benchmark",
            retryable=False,
            status_code=500,
        )

    cands = candidates or [
        ("studio/qwen3-asr-0.6b-int8", "cpu"),
        ("studio/faster-whisper-small", "cuda"),
        ("studio/faster-whisper-small", "cpu"),
    ]

    scorecard: list[dict[str, Any]] = []
    core_online = resources.is_core_online()

    for model_id, dev in cands:
        # Ensure clean installed + unloaded slate & cleared ASR chunk cache for fair measurement
        try:
            transcriber._ensure_installed(model_id)
            transcriber.workers.unload_model(model_id)
        except Exception as exc:
            scorecard.append(
                {
                    "model_id": model_id,
                    "requested_device": dev,
                    "ok": False,
                    "error": str(exc),
                }
            )
            continue
        transcriber.cache.clear_namespace("asr_chunks")

        ram_before = _measure_ram_mb()
        hw_before = resources.get_hardware() if core_online else {}
        free_vram_before = int(hw_before.get("free_vram_mb", 0))

        t_load0 = time.perf_counter()
        try:
            load_info = transcriber.workers.load_model(model_id, device=dev, task_type="asr")
            load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
            actual_dev = str(load_info.get("device") or dev)
        except StudioError as exc:
            scorecard.append(
                {
                    "model_id": model_id,
                    "requested_device": dev,
                    "ok": False,
                    "error": exc.message,
                }
            )
            continue

        hw_loaded = resources.get_hardware() if core_online else {}
        free_vram_loaded = int(hw_loaded.get("free_vram_mb", free_vram_before))
        vram_delta_mb = max(0, free_vram_before - free_vram_loaded)
        ram_delta_mb = max(0, _measure_ram_mb() - ram_before)

        per_case: list[dict[str, Any]] = []
        latencies_ms: list[float] = []
        total_audio_s = 0.0
        total_infer_s = 0.0

        for case in cases:
            tc0 = time.perf_counter()
            res = transcriber.transcribe_file(
                case.audio_path,
                model_id=model_id,
                device=actual_dev,
                export_formats=[],
            )
            tc_s = max(1e-4, time.perf_counter() - tc0)
            dur_s = float(res.get("duration_s") or 0.0)
            total_audio_s += dur_s
            total_infer_s += tc_s
            latencies_ms.append(round(tc_s * 1000.0, 2))

            hyp = str(res.get("text") or "")
            wer = compute_wer(case.reference_text, hyp)
            cer = compute_cer(case.reference_text, hyp)
            ent = compute_entity_accuracy(hyp, case.target_entities)
            tok = compute_token_accuracy(hyp, case.target_tokens)
            per_case.append(
                {
                    "case_id": case.case_id,
                    "category": case.category,
                    "duration_s": dur_s,
                    "infer_ms": round(tc_s * 1000.0, 2),
                    "wer": wer,
                    "cer": cer,
                    "entity_accuracy": ent,
                    "token_accuracy": tok,
                    "reference": case.reference_text,
                    "hypothesis": hyp,
                }
            )

        # Measure Core Co-Residency with Dev Kit LLM (~4000 MB VRAM occupied on laptop_6gb)
        coresident_ok = True
        coresident_note = "core_offline_skipped"
        if test_coresidency and core_online:
            transcriber.workers.unload_model(model_id)
            dev_lease = None
            try:
                dev_lease = resources.acquire_lease(
                    LeaseRequest(
                        task_type="foreground_job",
                        module="Portable_Agentic-dev-kit",
                        engine="gpu-slot",
                        model="qwen3.5:9b-sim",
                        vram_est_mb=4000,
                        ram_est_mb=1500,
                        priority=60,
                    )
                )
                try:
                    t_co = time.perf_counter()
                    # Clear chunk cache so co-residency exercises real Core lease + load + decode under active Dev Kit lease
                    transcriber.cache.clear_namespace("asr_chunks")
                    transcriber.workers.load_model(model_id, device=dev, task_type="asr")
                    probe = transcriber.transcribe_file(
                        cases[0].audio_path,
                        model_id=model_id,
                        device=dev,
                        export_formats=[],
                    )
                    coresident_ok = bool(probe.get("ok"))
                    coresident_note = f"succeeded_in_{round((time.perf_counter() - t_co)*1000, 1)}ms"
                except StudioError as co_exc:
                    coresident_ok = False
                    coresident_note = f"blocked_{co_exc.error_code}"
            except StudioError:
                coresident_note = "could_not_reserve_devkit_sim_lease"
            finally:
                if dev_lease is not None:
                    try:
                        resources.release_lease(dev_lease.lease_id, unload=False)
                    except Exception:
                        pass
                try:
                    transcriber.workers.unload_model(model_id)
                except Exception:
                    pass
        else:
            transcriber.workers.unload_model(model_id)

        avg_wer = round(sum(c["wer"] for c in per_case) / len(per_case), 4)
        avg_cer = round(sum(c["cer"] for c in per_case) / len(per_case), 4)
        avg_ent = round(sum(c["entity_accuracy"] for c in per_case) / len(per_case), 4)
        avg_tok = round(sum(c["token_accuracy"] for c in per_case) / len(per_case), 4)
        avg_rtf = round(total_infer_s / total_audio_s, 4) if total_audio_s > 0 else 0.0
        sorted_lat = sorted(latencies_ms)
        p50 = sorted_lat[len(sorted_lat) // 2]
        p95 = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))]

        # Weighted selection score (lower is better; co-residency penalty if blocked while Dev Kit LLM resident)
        composite = round(avg_wer * 0.55 + avg_cer * 0.15 + (1.0 - avg_ent) * 0.2 + min(avg_rtf, 2.0) * 0.1 + (0.0 if coresident_ok else 0.35), 4)

        scorecard.append(
            {
                "ok": True,
                "model_id": model_id,
                "requested_device": dev,
                "actual_device": actual_dev,
                "load_ms": load_ms,
                "vram_delta_mb": vram_delta_mb,
                "ram_delta_mb": ram_delta_mb,
                "avg_wer": avg_wer,
                "avg_cer": avg_cer,
                "avg_entity_accuracy": avg_ent,
                "avg_token_accuracy": avg_tok,
                "avg_rtf": avg_rtf,
                "p50_infer_ms": p50,
                "p95_infer_ms": p95,
                "coresident_with_devkit_llm_ok": coresident_ok,
                "coresident_note": coresident_note,
                "composite_score_lower_better": composite,
                "cases": per_case,
            }
        )

    passing = [row for row in scorecard if row.get("ok")]
    winner = min(passing, key=lambda r: r["composite_score_lower_better"]) if passing else None

    out_dir = paths.data_dir / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "ok": winner is not None,
        "suite": "asr_indian_english",
        "cases_count": len(cases),
        "core_online": core_online,
        "winner": (
            {
                "model_id": winner["model_id"],
                "actual_device": winner["actual_device"],
                "avg_wer": winner["avg_wer"],
                "avg_cer": winner["avg_cer"],
                "avg_entity_accuracy": winner["avg_entity_accuracy"],
                "avg_rtf": winner["avg_rtf"],
                "coresident_with_devkit_llm_ok": winner["coresident_with_devkit_llm_ok"],
            }
            if winner
            else None
        ),
        "results": scorecard,
    }
    (out_dir / "asr_indian_english_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if winner:
        (out_dir / "asr_default.json").write_text(
            json.dumps(
                {
                    "default_model_id": winner["model_id"],
                    "device": winner["actual_device"],
                    "selected_by_suite": "asr_indian_english",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return report
