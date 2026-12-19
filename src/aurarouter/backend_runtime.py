"""Shared runtime loader, archive extractor, and diagnostics for binary backend sidecars."""

from __future__ import annotations

import ctypes
import io
import logging
import os
import platform
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_EXTRACT_MARKER = ".aurarouter_extracted"
_EXTRACT_LOCK = ".aurarouter_extract.lock"
_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, threading.Lock] = {}


def get_backend_logger(name: str) -> logging.Logger:
    """Return a logger prefixed with the ``AuraRouter.Backend`` namespace."""
    cleaned = name.strip(".")
    if not cleaned:
        return logging.getLogger("AuraRouter.Backend")
    if cleaned.startswith("AuraRouter.Backend"):
        return logging.getLogger(cleaned)
    return logging.getLogger(f"AuraRouter.Backend.{cleaned}")


def detect_platform() -> str:
    """Detect the current platform identifier for bundled binary sidecars."""
    machine = platform.machine().lower()
    if sys.platform == "win32" and machine in ("amd64", "x86_64"):
        return "win-x64"
    if sys.platform == "linux" and machine == "x86_64":
        return "linux-x64"
    if sys.platform == "darwin" and machine == "arm64":
        return "macos-arm64"
    if sys.platform == "darwin" and machine == "x86_64":
        return "macos-x64"
    raise RuntimeError(
        f"Unsupported platform for backend package: {sys.platform}/{machine}"
    )


def _get_thread_lock(target_dir: Path) -> threading.Lock:
    key = target_dir.resolve()
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = lock
        return lock


def _is_dir_writable(path: Path) -> bool:
    if not path.exists():
        return False
    probe = path / f".write_test_{os.getpid()}_{threading.get_ident()}"
    try:
        probe.touch()
        probe.unlink()
        return True
    except OSError:
        return False


def _archive_signature(single_archive: Path, chunks: Sequence[Path]) -> str:
    if single_archive.exists():
        stat = single_archive.stat()
        return f"single:{single_archive.name}:{stat.st_size}:{int(stat.st_mtime)}"
    parts = [f"{c.name}:{c.stat().st_size}:{int(c.stat().st_mtime)}" for c in chunks]
    return "chunks:" + "|".join(parts)


class _ChunkedReader(io.RawIOBase):
    """Stream bytes sequentially across chunked payload files without loading all into RAM."""

    def __init__(self, chunks: Sequence[Path]) -> None:
        self._chunks = list(chunks)
        self._index = 0
        self._fh: io.BufferedReader | None = None

    def readable(self) -> bool:
        return True

    def readinto(self, b: Any) -> int:
        view = memoryview(b).cast("B")
        total = 0
        while total < len(view):
            if self._fh is None:
                if self._index >= len(self._chunks):
                    break
                self._fh = self._chunks[self._index].open("rb")
                self._index += 1
            n = self._fh.readinto(view[total:])
            if not n:
                self._fh.close()
                self._fh = None
                continue
            total += n
        return total

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        super().close()


def _acquire_file_lock(lock_path: Path, timeout_s: float = 120.0) -> int:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for extraction lock: {lock_path}")
            time.sleep(0.05)


def _release_file_lock(fd: int, lock_path: Path) -> None:
    try:
        os.close(fd)
    finally:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def _extract_archive(
    single_archive: Path,
    chunks: Sequence[Path],
    target_dir: Path,
    logger: logging.Logger,
) -> None:
    if single_archive.exists():
        logger.info("Extracting %s to %s...", single_archive.name, target_dir)
        with tarfile.open(single_archive, "r:gz") as tf:
            tf.extractall(target_dir, filter="data")
        return

    logger.info("Extracting %d payload chunks to %s...", len(chunks), target_dir)
    reader = _ChunkedReader(chunks)
    try:
        with io.BufferedReader(reader) as buffered:
            with tarfile.open(fileobj=buffered, mode="r|gz") as tf:
                tf.extractall(target_dir, filter="data")
    finally:
        reader.close()


def ensure_extracted(bin_dir: Path, package_name: str, plat: str) -> Path:
    """Extract ``payload.tar.gz`` or chunked ``payload.tar.gz.00+`` safely and atomically.

    Falls back to ``~/.auracore/aurarouter/bin/<package_name>/<plat>`` when
    ``bin_dir`` is read-only (e.g., system site-packages).
    """
    logger = get_backend_logger(package_name)
    binary_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    if (bin_dir / binary_name).exists():
        return bin_dir

    single_archive = bin_dir / "payload.tar.gz"
    chunks = sorted(bin_dir.glob("payload.tar.gz.[0-9][0-9]"))
    if not single_archive.exists() and not chunks:
        return bin_dir

    signature = _archive_signature(single_archive, chunks)
    target_dir = (
        bin_dir
        if _is_dir_writable(bin_dir)
        else Path.home() / ".auracore" / "aurarouter" / "bin" / package_name / plat
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    thread_lock = _get_thread_lock(target_dir)
    with thread_lock:
        marker = target_dir / _EXTRACT_MARKER
        if (target_dir / binary_name).exists():
            if not marker.exists() or marker.read_text(encoding="utf-8").strip() == signature:
                return target_dir

        lock_path = target_dir / _EXTRACT_LOCK
        fd = _acquire_file_lock(lock_path)
        try:
            if (target_dir / binary_name).exists():
                if not marker.exists() or marker.read_text(encoding="utf-8").strip() == signature:
                    return target_dir

            _extract_archive(single_archive, chunks, target_dir, logger)
            tmp_marker = target_dir / f"{_EXTRACT_MARKER}.{os.getpid()}.tmp"
            tmp_marker.write_text(signature, encoding="utf-8")
            os.replace(tmp_marker, marker)
        finally:
            _release_file_lock(fd, lock_path)

    return target_dir


def get_backend_bin_dir(package_file: str | Path, package_name: str) -> Path:
    """Resolve and lazily extract the platform binary directory for a sidecar package."""
    plat = detect_platform()
    pkg_dir = Path(package_file).resolve().parent
    candidate = pkg_dir / "bin" / plat
    # macOS universal/x64 fallback when arm64 package bundles under macos-x64
    if plat == "macos-arm64" and not candidate.exists():
        legacy = pkg_dir / "bin" / "macos-x64"
        if legacy.exists():
            candidate = legacy
            plat = "macos-x64"
    return ensure_extracted(candidate, package_name, plat)


def setup_backend_runtime_environment(bin_dir: Path) -> None:
    """Configure DLL / shared-library / PATH search paths for a backend binary directory."""
    logger = get_backend_logger("runtime")
    resolved = str(bin_dir)

    if sys.platform == "win32" and hasattr(os, "add_dll_directory") and bin_dir.exists():
        logger.debug("Adding DLL directory: %s", resolved)
        os.add_dll_directory(resolved)

    current_path = os.environ.get("PATH", "")
    path_parts = current_path.split(os.pathsep) if current_path else []
    if resolved not in path_parts:
        logger.debug("Prepending to PATH: %s", resolved)
        os.environ["PATH"] = f"{resolved}{os.pathsep}{current_path}" if current_path else resolved

    if sys.platform == "linux":
        current_ld = os.environ.get("LD_LIBRARY_PATH", "")
        ld_parts = current_ld.split(os.pathsep) if current_ld else []
        if resolved not in ld_parts:
            logger.debug("Prepending to LD_LIBRARY_PATH: %s", resolved)
            os.environ["LD_LIBRARY_PATH"] = (
                f"{resolved}{os.pathsep}{current_ld}" if current_ld else resolved
            )


def _query_nvidia_smi(logger: logging.Logger) -> tuple[bool, str, int, int]:
    try:
        smi = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=driver_version,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            encoding="utf-8",
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
        first_line = smi.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 3:
            return True, parts[0], max(0, int(parts[1])), max(0, int(parts[2]))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        logger.warning("nvidia-smi failed or not found: %s", exc)
    return False, "Unknown", 0, 0


def run_cuda_diagnostic(bin_dir: Path, cuda_major: int) -> dict[str, Any]:
    """Verify NVIDIA GPU visibility and load the OS-appropriate CUDA runtime library."""
    logger = get_backend_logger(f"CUDA{cuda_major}.diagnostics")
    logger.info("Starting GPU/CUDA %d diagnostics...", cuda_major)

    gpu_present, driver_version, vram_total_mb, vram_free_mb = _query_nvidia_smi(logger)
    results: dict[str, Any] = {
        "gpu_present": gpu_present,
        "driver_version": driver_version,
        "dll_load_status": "Not Tested",
        "vram_total_mb": vram_total_mb,
        "vram_free_mb": vram_free_mb,
    }

    if sys.platform == "win32":
        lib_name = f"cudart64_{cuda_major}.dll"
        loader = getattr(ctypes, "WinDLL", ctypes.CDLL)
    elif sys.platform == "linux":
        lib_name = f"libcudart.so.{cuda_major}"
        loader = ctypes.CDLL
    else:
        results["dll_load_status"] = f"Unsupported platform: {sys.platform}"
        return results

    lib_path = bin_dir / lib_name
    if not lib_path.exists():
        results["dll_load_status"] = f"Missing: {lib_name}"
        logger.error("CUDA runtime library not found in backend bin directory: %s", lib_path)
        return results

    try:
        logger.debug("Attempting to load %s from %s", lib_name, bin_dir)
        loader(str(lib_path))
        results["dll_load_status"] = "Success"
        logger.info("CUDA runtime library load successful: %s", lib_name)
    except OSError as exc:
        results["dll_load_status"] = f"Error: {exc}"
        logger.error("Failed to load CUDA runtime library %s: %s", lib_name, exc)

    return results
