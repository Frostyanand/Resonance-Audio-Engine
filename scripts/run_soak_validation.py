"""Configurable real-time + worker lifecycle stability soak validation harness.

Supports both quick CI smoke checks (`--duration-sec 20`) and full 30-minute
certification soak runs (`--duration-sec 1800`). Measures RSS memory growth,
VRAM growth, OS handle leaks, worker leaks, Core lease leaks, SQLite WAL
responsiveness, and per-cycle latency over time.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import soundfile as sf

_MODULE_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _MODULE_ROOT / "backend"
_JARVIS_ROOT = _MODULE_ROOT.parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _process_telemetry() -> dict[str, Any]:
    import psutil

    proc = psutil.Process(os.getpid())
    children = proc.children(recursive=True)
    rss_total = proc.memory_info().rss + sum(c.memory_info().rss for c in children)
    handles = proc.num_handles() if hasattr(proc, "num_handles") else 0
    worker_handles = sum((c.num_handles() if hasattr(c, "num_handles") else 0) for c in children)
    threads = proc.num_threads() if hasattr(proc, "num_threads") else 0
    try:
        open_files = len(proc.open_files())
    except Exception:
        open_files = -1
    try:
        net_conns = len(proc.net_connections() if hasattr(proc, "net_connections") else proc.connections())
    except Exception:
        net_conns = -1
    vram_mb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            vram_mb = round(float(torch.cuda.memory_allocated() / (1024.0 * 1024.0)), 2)
    except Exception:
        pass
    return {
        "rss_total_mb": round(rss_total / (1024.0 * 1024.0), 2),
        "child_processes": len(children),
        "open_handles": int(handles),
        "worker_handles": int(worker_handles),
        "num_threads": int(threads),
        "open_files": int(open_files),
        "net_connections": int(net_conns),
        "torch_vram_allocated_mb": vram_mb,
    }


def run_soak(
    *,
    duration_sec: float = 1800.0,
    interval_pause_sec: float = 0.25,
    output_json: Path | None = None,
) -> dict[str, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(var, None)

    core_exe = _JARVIS_ROOT / "core" / "bin" / "jarvis-core.exe"
    nptel_wav = (
        _JARVIS_ROOT / "workspaces" / "audio-engine" / "test_corpus" / "indian_english" / "nptel_000.wav"
    )
    if not nptel_wav.is_file():
        raise FileNotFoundError(f"Required Indian English soak speech file not found: {nptel_wav}")

    user_pcm, user_sr = sf.read(str(nptel_wav), dtype="float32")
    if user_pcm.ndim > 1:
        user_pcm = user_pcm[:, 0]

    with tempfile.TemporaryDirectory(prefix="studio_soak_") as tmp:
        tmp_path = Path(tmp)
        core_proc: subprocess.Popen[str] | None = None
        core_url = ""
        if core_exe.is_file():
            core_root = tmp_path / "core_soak"
            (core_root / "bin").mkdir(parents=True)
            (core_root / "state").mkdir(parents=True)
            (core_root / "logs").mkdir(parents=True)
            port = _free_port()
            core_proc = subprocess.Popen(
                [
                    str(core_exe),
                    "serve",
                    "--port",
                    str(port),
                    "--core-root",
                    str(core_root),
                    "--jarvis-root",
                    str(_JARVIS_ROOT),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            core_url = f"http://127.0.0.1:{port}"
            with httpx.Client(base_url=core_url, trust_env=False, timeout=2.0) as c:
                for _ in range(80):
                    if core_proc.poll() is not None:
                        raise RuntimeError("jarvis-core exited prematurely")
                    try:
                        if c.get("/health").status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.15)
            os.environ["JARVIS_CORE_URL"] = core_url

        os.environ["OMNIVOICE_DATA_DIR"] = str(tmp_path / "studio_data")
        os.environ["OMNIVOICE_EAGER_STARTUP"] = "1"

        from studio.api_v1 import get_studio_runtime, reset_studio_runtime

        reset_studio_runtime()
        rt = get_studio_runtime()

        # Warm one initial turn before baseline snapshot so cold model load does not mask leaks
        sess = rt.conversations.start_session(
            voice_id="jarvis_indian_en",
            asr_model_id="studio/qwen3-asr-0.6b-int8",
        )
        try:
            sess.run_turn_from_audio(
                user_pcm,
                user_sr,
                assistant_reply_override="Warmup turn complete.",
            )
        finally:
            sess.stop()
        rt.dsp.process_audio(audio_path=str(nptel_wav), profile="conversation")

        baseline = _process_telemetry()
        samples: list[dict[str, Any]] = []
        turn_latencies: list[float] = []
        barge_latencies: list[float] = []
        errors: list[dict[str, Any]] = []

        t_start = time.monotonic()
        deadline = t_start + max(5.0, float(duration_sec))
        cycle = 0

        try:
            while time.monotonic() < deadline:
                cycle += 1
                try:
                    # 1. Start duplex conversation session (P0 Core lease)
                    cs = rt.conversations.start_session(
                        voice_id="jarvis_indian_en",
                        asr_model_id="studio/qwen3-asr-0.6b-int8",
                    )
                    try:
                        # Alternate normal full turn vs multi-clause interrupted barge-in turn
                        barge_delay = 50.0 if (cycle % 3 == 0) else None
                        reply_txt = (
                            "Checking sentence one. Interrupting here on sentence two."
                            if barge_delay
                            else "Acknowledged cleanly."
                        )
                        out = cs.run_turn_from_audio(
                            user_pcm,
                            user_sr,
                            assistant_reply_override=reply_txt,
                            simulate_barge_in_after_ms=barge_delay,
                        )
                        turn_latencies.append(float(out["turn_latency_ms"]))
                        if out.get("barge_in"):
                            b_lat = out["barge_in"].get("latency_ms", out["barge_in"].get("barge_in_latency_ms"))
                            if b_lat is not None:
                                barge_latencies.append(float(b_lat))
                    finally:
                        cs.stop()

                    # 2. Periodic DSP + DB SQLite WAL check
                    rt.dsp.process_audio(audio_path=str(nptel_wav), profile="conversation")
                    with rt.db.transaction() as conn:
                        conn.execute("SELECT COUNT(*) FROM studio_artifacts").fetchone()

                    # 3. Every 5 cycles exercise clean worker unload + reload
                    if cycle % 5 == 0:
                        rt.workers.shutdown_all()

                    tel = _process_telemetry()
                    active_leases = len(rt.resources.list_leases())
                    active_workers = len(rt.workers.list_workers())
                    samples.append(
                        {
                            "cycle": cycle,
                            "elapsed_s": round(time.monotonic() - t_start, 2),
                            **tel,
                            "active_leases": active_leases,
                            "active_workers": active_workers,
                        }
                    )
                except Exception as exc:
                    errors.append({"cycle": cycle, "error": str(exc)})

                time.sleep(max(0.0, float(interval_pause_sec)))
        finally:
            rt.workers.shutdown_all()
            final_leases = rt.resources.list_leases()
            final_workers = rt.workers.list_workers()
            final_tel = _process_telemetry()
            reset_studio_runtime()
            if core_proc is not None:
                core_proc.terminate()
                try:
                    core_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    core_proc.kill()

        lat_sorted = sorted(turn_latencies) if turn_latencies else [0.0]
        b_sorted = sorted(barge_latencies) if barge_latencies else [0.0]
        peak_rss = max((s["rss_total_mb"] for s in samples), default=final_tel["rss_total_mb"])
        peak_handles = max((s["open_handles"] for s in samples), default=final_tel["open_handles"])
        rss_delta_mb = round(final_tel["rss_total_mb"] - baseline["rss_total_mb"], 2)
        handle_delta = int(final_tel["open_handles"] - baseline["open_handles"])

        report = {
            "ok": len(errors) == 0 and len(final_leases) == 0 and len(final_workers) == 0,
            "requested_duration_sec": float(duration_sec),
            "actual_duration_sec": round(time.monotonic() - t_start, 2),
            "cycles_completed": cycle,
            "error_count": len(errors),
            "errors": errors[:20],
            "baseline": baseline,
            "final": final_tel,
            "peak_rss_total_mb": peak_rss,
            "rss_delta_mb": rss_delta_mb,
            "peak_open_handles": peak_handles,
            "handle_delta": handle_delta,
            "leaked_leases": len(final_leases),
            "orphaned_workers": len(final_workers),
            "turn_latency_ms": {
                "count": len(turn_latencies),
                "min": min(lat_sorted),
                "p50": lat_sorted[len(lat_sorted) // 2],
                "p95": lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))],
                "max": max(lat_sorted),
            },
            "barge_in_latency_ms": {
                "count": len(barge_latencies),
                "p95": b_sorted[min(len(b_sorted) - 1, int(0.95 * len(b_sorted)))],
                "max": max(b_sorted),
            },
            "samples": samples[:: max(1, len(samples) // 60)],
        }
        if output_json is not None:
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Audio Studio real-time stability soak test")
    ap.add_argument("--duration-sec", type=float, default=1800.0)
    ap.add_argument("--pause-sec", type=float, default=0.25)
    ap.add_argument("--output", default="")
    args = ap.parse_args()
    out_p = Path(args.output) if args.output else None
    rep = run_soak(duration_sec=args.duration_sec, interval_pause_sec=args.pause_sec, output_json=out_p)
    print(json.dumps(rep, indent=2))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
