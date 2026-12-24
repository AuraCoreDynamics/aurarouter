"""Lightweight GPU VRAM probing helper using nvidia-smi.

Works in standalone and AuraGrid modes with no external dependencies.
"""

from __future__ import annotations

import subprocess
import threading
import time

_CACHE_LOCK = threading.Lock()
_CACHED_AT: float = 0.0
_CACHED_RESULT: tuple[float | None, float | None] = (None, None)


def clear_gpu_vram_cache() -> None:
    """Reset the cached VRAM probe result."""
    global _CACHED_AT, _CACHED_RESULT
    with _CACHE_LOCK:
        _CACHED_AT = 0.0
        _CACHED_RESULT = (None, None)


def probe_gpu_vram_mb(timeout: float = 2.0) -> tuple[float | None, float | None]:
    """Query local NVIDIA GPU VRAM usage and total via ``nvidia-smi``.

    Sums across all visible GPUs on multi-GPU systems.

    Returns:
        ``(used_mb, total_mb)`` as floats, or ``(None, None)`` when ``nvidia-smi``
        is unavailable, times out, or returns unparseable output.
    """
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            encoding="utf-8",
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return (None, None)

    used_sum = 0.0
    total_sum = 0.0
    parsed_any = False

    for line in output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) < 2:
            continue
        try:
            used_val = float(parts[0])
            total_val = float(parts[1])
        except ValueError:
            continue
        if used_val < 0 or total_val <= 0:
            continue
        used_sum += used_val
        total_sum += total_val
        parsed_any = True

    if not parsed_any:
        return (None, None)
    return (used_sum, total_sum)


def probe_gpu_vram_mb_cached(
    ttl_s: float = 5.0,
    timeout: float = 2.0,
) -> tuple[float | None, float | None]:
    """Return cached ``(used_mb, total_mb)`` from :func:`probe_gpu_vram_mb`.

    Avoids spawning ``nvidia-smi`` more frequently than once per ``ttl_s``.
    """
    global _CACHED_AT, _CACHED_RESULT
    now = time.monotonic()
    with _CACHE_LOCK:
        if _CACHED_AT > 0.0 and (now - _CACHED_AT) < ttl_s:
            return _CACHED_RESULT
    result = probe_gpu_vram_mb(timeout=timeout)
    with _CACHE_LOCK:
        _CACHED_AT = time.monotonic()
        _CACHED_RESULT = result
    return result
