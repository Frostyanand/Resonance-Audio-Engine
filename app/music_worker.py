from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated Jarvis ACE-Step 1.5 Music Worker")
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    model_dir = Path(req["model_dir"])
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import torch
        from acestep.pipeline_ace_step import ACEStepPipeline  # type: ignore
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"ACE-Step runtime package unavailable: {exc}"}), file=sys.stderr, flush=True)
        return 2

    device_id = 0 if torch.cuda.is_available() else -1
    dtype = "bf16" if torch.cuda.is_available() else "fp32"
    pipe = ACEStepPipeline(checkpoint_dir=str(model_dir), dtype=dtype, device_id=device_id)
    pipe(
        audio_duration=float(req.get("duration_seconds", 30.0)),
        prompt=req["prompt"],
        lyrics=req.get("lyrics_text") or "",
        infer_step=int(req.get("infer_steps", 27)),
        guidance_scale=float(req.get("guidance_scale", 7.0)),
        manual_seeds=req.get("seed"),
        save_path=str(out_path),
    )
    arr, sr = sf.read(str(out_path), dtype="float32")
    print(json.dumps({"ok": True, "sample_rate": int(sr), "duration_s": round(len(arr) / float(sr), 3)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
