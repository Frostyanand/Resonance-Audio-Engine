from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


_LINE_RE = re.compile(r"^\[(?P<start>\d+(?:\.\d+)?)\s*[-–]\s*(?P<end>\d+(?:\.\d+)?)\]\s*(?P<spk>[A-Za-z0-9_ -]+?):\s*(?P<text>.+)$")


def _parse_diarized_output(raw_text: str) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    for idx, line in enumerate((raw_text or "").splitlines()):
        ln = line.strip()
        if not ln:
            continue
        m = _LINE_RE.match(ln)
        if m:
            s_ms = int(round(float(m.group("start")) * 1000.0))
            e_ms = int(round(float(m.group("end")) * 1000.0))
            spk = re.sub(r"\s+", "_", m.group("spk").strip().upper())
            txt = m.group("text").strip()
            segments.append(
                {
                    "segment_id": f"seg_{idx + 1:06d}",
                    "start_ms": s_ms,
                    "end_ms": max(s_ms + 1, e_ms),
                    "speaker_id": spk or "speaker_unknown",
                    "text": txt,
                    "language": "en",
                    "confidence": None,
                    "confidence_status": "model_confidence_unavailable",
                    "flags": ["speaker_unknown"] if spk.lower() in {"unknown", "speaker_unknown"} else [],
                    "channel": None,
                }
            )
    if not segments and (raw_text or "").strip():
        segments.append(
            {
                "segment_id": "seg_000001",
                "start_ms": 0,
                "end_ms": 1000,
                "speaker_id": "speaker_unknown",
                "text": raw_text.strip(),
                "language": "en",
                "confidence": None,
                "confidence_status": "model_confidence_unavailable",
                "flags": ["speaker_unknown"],
                "channel": None,
            }
        )
    return segments


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated MOSS-Transcribe-Diarize Worker")
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    model_dir = req["model_dir"]
    audio_path = req["audio_path"]

    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    import soundfile as sf

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_dir, trust_remote_code=True, torch_dtype=dtype, device_map=device
    ).eval()

    audio, sr = sf.read(audio_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    inputs = processor(audio=audio, sampling_rate=int(sr), return_tensors="pt").to(device)
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=4096)
    decoded = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
    segs = _parse_diarized_output(decoded)

    Path(args.output).write_text(json.dumps({"ok": True, "device": device, "segments": segs}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr, flush=True)
        raise SystemExit(1)
