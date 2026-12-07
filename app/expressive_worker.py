from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def _run_qwen3_tts(req: dict[str, Any], out_path: Path) -> dict[str, Any]:
    import torch
    from qwen_tts import Qwen3TTSModel

    model_dir = req["model_dir"]
    device = "cuda:0" if torch.cuda.is_available() and req.get("device", "cuda") != "cpu" else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = Qwen3TTSModel.from_pretrained(model_dir, device_map=device, dtype=dtype)

    text = req["text"]
    lang = req.get("language_name", "English")
    model_id = req["model_id"]

    if model_id == "qwen3-tts-0.6b-base":
        ref_audio = req["reference_audio_path"]
        ref_text = req.get("reference_transcript", "")
        wavs, sr = model.generate_voice_clone(
            text=text,
            language=lang,
            ref_audio=ref_audio,
            ref_text=ref_text,
        )
    else:
        speaker = req.get("speaker_name") or "Vivian"
        instruct = req.get("instruct") or ""
        wavs, sr = model.generate_custom_voice(
            text=text,
            language=lang,
            speaker=speaker,
            instruct=instruct,
        )

    audio = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
    sf.write(str(out_path), audio, int(sr))
    return {"ok": True, "sample_rate": int(sr), "duration_s": round(len(audio) / float(sr), 3), "device": device}


def _run_moss_tts_nano(req: dict[str, Any], out_path: Path) -> dict[str, Any]:
    import torch
    from transformers import AutoModel, AutoProcessor

    model_dir = req["model_dir"]
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).eval()

    text = req["text"]
    ref_audio = req.get("reference_audio_path") or None
    inputs = processor(text=text, audio_prompt=ref_audio, return_tensors="pt")
    with torch.no_grad():
        audio_out = model.generate(**inputs)
    arr = audio_out.squeeze().cpu().numpy().astype(np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=0 if arr.shape[0] <= 2 else 1)
    sr = int(getattr(model.config, "sampling_rate", 48000))
    sf.write(str(out_path), arr, sr)
    return {"ok": True, "sample_rate": sr, "duration_s": round(len(arr) / float(sr), 3), "device": "cpu"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated Jarvis Expressive/Cloning TTS Worker")
    parser.add_argument("--request", required=True, help="JSON request path")
    parser.add_argument("--output", required=True, help="Output WAV file path")
    args = parser.parse_args()

    req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mid = req["model_id"]

    if mid.startswith("qwen3-tts"):
        res = _run_qwen3_tts(req, out_path)
    elif mid == "moss-tts-nano-100m":
        res = _run_moss_tts_nano(req, out_path)
    else:
        raise ValueError(f"Unsupported expressive worker model: {mid}")

    print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr, flush=True)
        raise SystemExit(1)
