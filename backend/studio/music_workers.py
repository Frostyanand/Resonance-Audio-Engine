"""Isolated ACE-Step 1.5 music generation worker adapter (runs inside `.venv-acestep`)."""

from __future__ import annotations

import base64
import gc
import importlib
import io
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


class AceStepTurboWorkerAdapter:
    """Runs ACE-Step 1.5 2B Turbo with RTX 4050 Tier-2 CPU+DiT offload & optional torchao INT8."""

    def __init__(self) -> None:
        self._handler: Any = None
        self._device: str = "cpu"
        self._offload_to_cpu: bool = True
        self._offload_dit_to_cpu: bool = True
        self._quantization: str | None = None
        self._local_path: str = ""
        self._repo_dir: Path | None = None

    def _ensure_repo_on_path(self) -> Path:
        repo_dir = Path(__file__).resolve().parent.parent / "engines" / "_acestep15_repo"
        if not (repo_dir / "acestep").is_dir():
            raise RuntimeError(f"ACE-Step 1.5 repo source missing at {repo_dir}")
        repo_str = str(repo_dir)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        return repo_dir

    def load(self, model_id: str, local_path: str, device: str, params: dict[str, Any]) -> dict[str, Any]:
        import torch

        t0 = time.perf_counter()
        self._repo_dir = self._ensure_repo_on_path()
        ckpt_root = str(Path(local_path).resolve())
        os.environ["ACESTEP_CHECKPOINTS_DIR"] = ckpt_root

        AceStepHandler = importlib.import_module("acestep.handler").AceStepHandler

        target_dev = "cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu"
        if target_dev == "cuda":
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            # Follow official GPU_COMPATIBILITY.md Tier 2 (<= 6.5 GB VRAM): CPU + DiT offload, No LM
            offload_cpu = bool(params.get("offload_to_cpu", vram_gb < 16.0))
            offload_dit = bool(params.get("offload_dit_to_cpu", vram_gb < 12.0))
            quant = params.get("quantization")
            if quant is None and vram_gb < 12.0 and params.get("use_int8", True):
                quant = "int8_weight_only"
            compile_model = bool(params.get("compile_model", bool(quant)))
        else:
            offload_cpu = False
            offload_dit = False
            quant = None
            compile_model = False

        handler = AceStepHandler()
        status_msg, ok = handler.initialize_service(
            project_root=str(self._repo_dir),
            config_path="acestep-v15-turbo",
            device=target_dev,
            use_flash_attention=False,
            compile_model=compile_model,
            offload_to_cpu=offload_cpu,
            offload_dit_to_cpu=offload_dit,
            quantization=quant,
            use_mlx_dit=False,
        )
        if not ok:
            # Retry without torch.compile/quantization if inductor compiler/triton unavailable on Windows
            if compile_model or quant:
                handler = AceStepHandler()
                status_msg, ok = handler.initialize_service(
                    project_root=str(self._repo_dir),
                    config_path="acestep-v15-turbo",
                    device=target_dev,
                    use_flash_attention=False,
                    compile_model=False,
                    offload_to_cpu=True,
                    offload_dit_to_cpu=True,
                    quantization=None,
                    use_mlx_dit=False,
                )
                quant = None
                compile_model = False
            if not ok:
                raise RuntimeError(f"ACE-Step initialize_service failed: {status_msg}")

        self._handler = handler
        self._device = target_dev
        self._offload_to_cpu = offload_cpu
        self._offload_dit_to_cpu = offload_dit
        self._quantization = quant
        self._local_path = ckpt_root

        vram_mb = int(torch.cuda.memory_allocated() / (1024 * 1024)) if target_dev == "cuda" and torch.cuda.is_available() else 0
        return {
            "loaded": True,
            "model_id": model_id,
            "device": self._device,
            "offload_to_cpu": offload_cpu,
            "offload_dit_to_cpu": offload_dit,
            "quantization": quant,
            "compile_model": compile_model,
            "actual_vram_mb": vram_mb,
            "load_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def unload(self) -> dict[str, Any]:
        self._handler = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception:
            pass
        return {"unloaded": True}

    def infer(self, payload: dict[str, Any], cancel_event: threading.Event) -> dict[str, Any]:
        if self._handler is None:
            raise RuntimeError("ACE-Step worker is not loaded")
        if cancel_event.is_set():
            raise InterruptedError("Music generation cancelled")

        import torch
        _acestep_inf = importlib.import_module("acestep.inference")
        GenerationConfig = _acestep_inf.GenerationConfig
        GenerationParams = _acestep_inf.GenerationParams
        generate_music = _acestep_inf.generate_music

        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("Music prompt cannot be empty")

        lyrics = str(payload.get("lyrics") or "[Instrumental]").strip() or "[Instrumental]"
        instrumental = bool(payload.get("instrumental", lyrics == "[Instrumental]"))
        duration_s = float(payload.get("duration_s", 10.0))
        bpm_val = payload.get("bpm")
        seed = int(payload.get("seed", 123))
        steps = int(payload.get("inference_steps", 8))

        params = GenerationParams(
            task_type="text2music",
            caption=prompt,
            lyrics=lyrics,
            instrumental=instrumental,
            bpm=int(round(float(bpm_val))) if bpm_val else None,
            duration=duration_s,
            inference_steps=steps,
            seed=seed,
            thinking=False,
            use_cot_metas=False,
            use_cot_caption=False,
            use_cot_language=False,
            use_cot_lyrics=False,
        )
        cfg = GenerationConfig(
            batch_size=1,
            use_random_seed=False,
            seeds=[seed],
            audio_format="wav",
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="acestep_out_") as tmp_dir:
            res = generate_music(
                dit_handler=self._handler,
                llm_handler=None,
                params=params,
                config=cfg,
                save_dir=tmp_dir,
            )
            if cancel_event.is_set():
                raise InterruptedError("Music generation cancelled")
            if not getattr(res, "success", False):
                raise RuntimeError(f"ACE-Step generation failed: {getattr(res, 'error', None) or res.status_message}")
            audios = getattr(res, "audios", []) or []
            if not audios:
                raise RuntimeError("ACE-Step returned no output audios")
            first = audios[0]
            wav_path = first.get("path") if isinstance(first, dict) else getattr(first, "path", None)
            if wav_path and Path(wav_path).is_file():
                pcm, sr = sf.read(str(wav_path), dtype="float32")
            else:
                tensor = first.get("tensor") if isinstance(first, dict) else getattr(first, "tensor", None)
                sr = int((first.get("sample_rate") if isinstance(first, dict) else getattr(first, "sample_rate", None)) or 48000)
                if tensor is None:
                    raise RuntimeError("ACE-Step output had neither file path nor tensor")
                arr_t = tensor.detach().cpu().float().numpy()
                if arr_t.ndim == 2 and arr_t.shape[0] <= 2 and arr_t.shape[1] > 2:
                    pcm = arr_t.T
                else:
                    pcm = arr_t

        infer_s = max(1e-4, time.perf_counter() - t0)
        arr = np.asarray(pcm, dtype=np.float32)
        buf = io.BytesIO()
        sf.write(buf, arr, int(sr), format="WAV", subtype="FLOAT")
        wav_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        peak_vram_mb = (
            int(torch.cuda.max_memory_allocated() / (1024 * 1024))
            if self._device == "cuda" and torch.cuda.is_available()
            else 0
        )
        dur_out = round(arr.shape[0] / float(sr), 3) if sr > 0 else 0.0
        return {
            "wav_b64": wav_b64,
            "sample_rate": int(sr),
            "duration_s": dur_out,
            "infer_ms": round(infer_s * 1000.0, 2),
            "rtf": round(infer_s / dur_out, 4) if dur_out > 0 else 0.0,
            "peak_vram_mb": peak_vram_mb,
            "device": self._device,
            "quantization": self._quantization,
            "offload_to_cpu": self._offload_to_cpu,
            "offload_dit_to_cpu": self._offload_dit_to_cpu,
        }

    def cancel(self) -> None:
        return
