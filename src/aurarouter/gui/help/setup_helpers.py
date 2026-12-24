"""Setup wizard helpers — backward-compatible re-exports over ``aurarouter.hardware``.

Pure logic, no Qt dependencies. All functions are designed to be called from
background threads in the wizard UI.
"""

from __future__ import annotations

import importlib.metadata  # noqa: F401
import logging
import os  # noqa: F401
import subprocess
import sys

from aurarouter.hardware import (
    HardwareInfo,
    detect_cloud_providers,
    detect_hardware,
    detect_ollama,
    suggest_cuda_sidecar,
)

logger = logging.getLogger(__name__)


def get_recommended_models(hw: HardwareInfo) -> list[dict]:
    """Return models appropriate for the detected hardware (delegates to recommender)."""
    from aurarouter.recommender import get_fallback_models_for_hardware

    return get_fallback_models_for_hardware(hw)


def pip_install_sync(package: str) -> tuple[bool, str]:
    """Install a pip package synchronously. Returns (success, output_text)."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", package],
            capture_output=True,
            text=True,
            timeout=300,
        )
        output = result.stdout + result.stderr
        return result.returncode == 0, output
    except subprocess.TimeoutExpired:
        return False, "Installation timed out after 5 minutes"
    except Exception as e:
        return False, str(e)


__all__ = [
    "HardwareInfo",
    "detect_cloud_providers",
    "detect_hardware",
    "detect_ollama",
    "get_recommended_models",
    "pip_install_sync",
    "suggest_cuda_sidecar",
]
