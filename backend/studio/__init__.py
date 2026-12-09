"""Adaptive Local AI Audio Studio — modular extensions over VoiceStudio."""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

__all__ = ["__version__"]
__version__ = "0.1.0-phase1"
