"""Diagnostic profiler pinpointing exact Windows OS handle allocation per soak operation."""

from __future__ import annotations

import gc
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import psutil
import soundfile as sf

_MOD_ROOT = Path(__file__).resolve().parents[1]
_BACKEND = _MOD_ROOT / "backend"
_JARVIS_ROOT = _MOD_ROOT.parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(var, None)

    p = psutil.Process(os.getpid())
    nptel = _JARVIS_ROOT / "workspaces" / "audio-engine" / "test_corpus" / "indian_english" / "nptel_000.wav"
    pcm, sr = sf.read(str(nptel), dtype="float32")
    if pcm.ndim > 1:
        pcm = pcm[:, 0]

    with tempfile.TemporaryDirectory(prefix="handle_diag_") as tmp:
        tp = Path(tmp)
        core_exe = _JARVIS_ROOT / "core" / "bin" / "jarvis-core.exe"
        port = _free_port()
        croot = tp / "core"
        for sub in ("bin", "state", "logs"):
            (croot / sub).mkdir(parents=True)
        cproc = subprocess.Popen(
            [str(core_exe), "serve", "--port", str(port), "--core-root", str(croot), "--jarvis-root", str(_JARVIS_ROOT)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.environ["JARVIS_CORE_URL"] = f"http://127.0.0.1:{port}"
        os.environ["OMNIVOICE_DATA_DIR"] = str(tp / "data")
        with httpx.Client(base_url=os.environ["JARVIS_CORE_URL"], trust_env=False, timeout=1.0) as hc:
            for _ in range(60):
                try:
                    if hc.get("/health").status_code == 200:
                        break
                except Exception:
                    time.sleep(0.1)

        from studio.api_v1 import get_studio_runtime, reset_studio_runtime

        reset_studio_runtime()
        rt = get_studio_runtime()

        # Warmup
        s0 = rt.conversations.start_session(voice_id="jarvis_indian_en", asr_model_id="studio/qwen3-asr-0.6b-int8")
        s0.run_turn_from_audio(pcm, sr, assistant_reply_override="Warmup.")
        s0.stop()
        rt.dsp.process_audio(audio_path=str(nptel), profile="conversation")
        gc.collect()

        def _snap() -> dict:
            return {
                "handles": p.num_handles(),
                "threads": p.num_threads(),
                "files": len(p.open_files()),
                "conns": len(p.net_connections(kind="inet")),
                "children": len(p.children(recursive=True)),
            }

        deltas = {"start_session": 0, "run_turn": 0, "stop": 0, "dsp": 0, "db": 0, "shutdown": 0, "gc": 0}
        b_start = _snap()
        history = []
        try:
            for c in range(1, 21):
                s_0 = _snap()
                cs = rt.conversations.start_session(voice_id="jarvis_indian_en", asr_model_id="studio/qwen3-asr-0.6b-int8")
                s_1 = _snap()
                deltas["start_session"] += s_1["handles"] - s_0["handles"]

                cs.run_turn_from_audio(pcm, sr, assistant_reply_override="OK.")
                s_2 = _snap()
                deltas["run_turn"] += s_2["handles"] - s_1["handles"]

                cs.stop()
                s_3 = _snap()
                deltas["stop"] += s_3["handles"] - s_2["handles"]

                rt.dsp.process_audio(audio_path=str(nptel), profile="conversation")
                s_4 = _snap()
                deltas["dsp"] += s_4["handles"] - s_3["handles"]

                with rt.db.transaction() as conn:
                    conn.execute("SELECT COUNT(*) FROM studio_artifacts").fetchone()
                s_5 = _snap()
                deltas["db"] += s_5["handles"] - s_4["handles"]

                if c % 5 == 0:
                    rt.workers.shutdown_all()
                s_6 = _snap()
                deltas["shutdown"] += s_6["handles"] - s_5["handles"]

                gc.collect()
                s_7 = _snap()
                deltas["gc"] += s_7["handles"] - s_6["handles"]

                history.append({"cycle": c, **s_7})
        finally:
            rt.workers.shutdown_all()
            reset_studio_runtime()
            cproc.terminate()
            cproc.wait(timeout=5)

        print(json.dumps({"baseline": b_start, "step_handle_deltas_over_20_cycles": deltas, "last_5_cycles": history[-5:]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
