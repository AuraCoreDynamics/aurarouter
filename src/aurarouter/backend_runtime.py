"""Shared runtime loader, archive extractor, and diagnostics for binary backend sidecars."""

from __future__ import annotations

import ctypes
import hashlib
import io
import json
import logging
import lzma
import os
import platform
import shutil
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
_MANIFEST_NAME = "payload.manifest.json"
_STALE_LOCK_SECONDS = 300.0
_HASH_CHUNK_BYTES = 1024 * 1024
_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, threading.Lock] = {}
_DLL_DIR_HANDLES: dict[str, Any] = {}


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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _archive_signature(single_archive: Path, chunks: Sequence[Path]) -> str:
    """Compute a deterministic content signature immune to ``mtime`` churn."""
    if single_archive.exists():
        entries = [
            [single_archive.name, single_archive.stat().st_size, _sha256_file(single_archive)]
        ]
        return json.dumps({"kind": "single", "entries": entries}, separators=(",", ":"))
    entries = [[c.name, c.stat().st_size, _sha256_file(c)] for c in chunks]
    return json.dumps({"kind": "chunks", "entries": entries}, separators=(",", ":"))


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        kernel32 = getattr(ctypes, "windll", None)
        if kernel32 is not None and hasattr(kernel32, "kernel32"):
            process_query_limited_information = 0x1000
            handle = kernel32.kernel32.OpenProcess(process_query_limited_information, False, pid)
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if kernel32.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    still_active = 259
                    return exit_code.value == still_active
                return True
            finally:
                kernel32.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _is_lock_stale(lock_path: Path, now: float | None = None) -> bool:
    current_ts = time.time() if now is None else now
    try:
        raw = lock_path.read_text(encoding="utf-8").strip()
    except OSError:
        return False

    if not raw:
        try:
            age = current_ts - lock_path.stat().st_mtime
            return age > _STALE_LOCK_SECONDS
        except OSError:
            return False

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        try:
            age = current_ts - lock_path.stat().st_mtime
            return age > _STALE_LOCK_SECONDS
        except OSError:
            return False

    if not isinstance(payload, dict):
        return False

    lock_ts = payload.get("ts")
    if isinstance(lock_ts, (int, float)) and (current_ts - float(lock_ts)) > _STALE_LOCK_SECONDS:
        return True

    lock_pid = payload.get("pid")
    if isinstance(lock_pid, int) and lock_pid > 0 and not _is_pid_alive(lock_pid):
        return True

    return False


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
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if _is_lock_stale(lock_path):
                try:
                    lock_path.unlink(missing_ok=True)
                    continue
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timed out reclaiming stale extraction lock: {lock_path}"
                        )
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for extraction lock: {lock_path}")
            time.sleep(0.05)
            continue

        meta = json.dumps({"pid": os.getpid(), "ts": time.time()}).encode("utf-8")
        try:
            os.write(fd, meta)
        except OSError:
            os.close(fd)
            lock_path.unlink(missing_ok=True)
            raise
        return fd


def _release_file_lock(fd: int, lock_path: Path) -> None:
    try:
        os.close(fd)
    finally:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def _clear_extracted_files(target_dir: Path) -> None:
    """Remove previously extracted binaries/DLLs while preserving payload archives and locks."""
    for entry in list(target_dir.iterdir()):
        name = entry.name
        if name == _EXTRACT_LOCK or name == _EXTRACT_MARKER or name == _MANIFEST_NAME:
            continue
        if (
            name == "payload.tar.gz"
            or name.startswith("payload.tar.gz.")
            or name.endswith(".tar.xz")
            or ".tar.xz." in name
        ):
            continue
        if name.endswith(".tmp") and name.startswith(_EXTRACT_MARKER):
            continue
        try:
            if entry.is_symlink() or entry.is_file():
                entry.unlink()
            elif entry.is_dir():
                shutil.rmtree(entry)
        except OSError:
            raise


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


def _is_extraction_ready(target_dir: Path, binary_name: str, signature: str) -> bool:
    if not (target_dir / binary_name).exists():
        return False
    marker = target_dir / _EXTRACT_MARKER
    if not marker.exists():
        return False
    try:
        return marker.read_text(encoding="utf-8").strip() == signature
    except OSError:
        return False


def _extract_v2_manifest(
    bin_dir: Path,
    manifest: dict[str, Any],
    target_dir: Path,
    logger: logging.Logger,
) -> None:
    for layer in manifest.get("layers", []):
        layer_name = str(layer.get("name") or "layer")
        chunk_entries = layer.get("chunks") or []
        chunks: list[Path] = []
        for entry in chunk_entries:
            fname = str(entry.get("file") or "")
            cpath = bin_dir / fname
            if not cpath.is_file():
                raise FileNotFoundError(f"Missing payload chunk {fname!r} in {bin_dir}")
            expected_sha = str(entry.get("sha256") or "")
            if expected_sha and _sha256_file(cpath) != expected_sha:
                raise RuntimeError(f"Corrupt payload chunk {fname!r}: SHA-256 mismatch")
            chunks.append(cpath)

        if not chunks:
            continue

        logger.info("Extracting v2 layer %s (%d chunk(s)) to %s...", layer_name, len(chunks), target_dir)
        reader = _ChunkedReader(chunks)
        try:
            with io.BufferedReader(reader) as buffered:
                with lzma.open(buffered, "rb") as lzf:
                    with tarfile.open(fileobj=lzf, mode="r|") as tf:
                        tf.extractall(target_dir, filter="data")
        finally:
            reader.close()


def _is_v2_extraction_ready(
    target_dir: Path,
    binary_name: str,
    signature: str,
    manifest: dict[str, Any],
) -> bool:
    if not _is_extraction_ready(target_dir, binary_name, signature):
        return False
    for layer in manifest.get("layers", []):
        for fentry in layer.get("files", []):
            if fentry.get("symlink_to"):
                continue
            fpath = target_dir / str(fentry.get("name") or "")
            if not fpath.exists():
                return False
            expected_size = fentry.get("size")
            if isinstance(expected_size, int) and fpath.stat().st_size != expected_size:
                return False
    return True


def ensure_extracted(bin_dir: Path, package_name: str, plat: str) -> Path:
    """Extract v2 layered ``*.tar.xz`` or v1 ``payload.tar.gz`` safely and atomically.

    Falls back to ``~/.auracore/aurarouter/bin/<package_name>/<plat>`` when
    ``bin_dir`` is read-only (e.g., system site-packages).
    """
    logger = get_backend_logger(package_name)
    binary_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"

    manifest_path = bin_dir / _MANIFEST_NAME
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        signature = json.dumps(
            {
                "kind": "v2",
                "bundle_sha256": manifest.get("bundle_sha256", ""),
                "manifest_sha256": _sha256_file(manifest_path),
            },
            separators=(",", ":"),
        )
        target_dir = (
            bin_dir
            if _is_dir_writable(bin_dir)
            else Path.home() / ".auracore" / "aurarouter" / "bin" / package_name / plat
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        thread_lock = _get_thread_lock(target_dir)
        with thread_lock:
            if _is_v2_extraction_ready(target_dir, binary_name, signature, manifest):
                return target_dir
            lock_path = target_dir / _EXTRACT_LOCK
            fd = _acquire_file_lock(lock_path)
            try:
                if _is_v2_extraction_ready(target_dir, binary_name, signature, manifest):
                    return target_dir
                _clear_extracted_files(target_dir)
                _extract_v2_manifest(bin_dir, manifest, target_dir, logger)
                tmp_marker = target_dir / f"{_EXTRACT_MARKER}.{os.getpid()}.tmp"
                tmp_marker.write_text(signature, encoding="utf-8")
                os.replace(tmp_marker, target_dir / _EXTRACT_MARKER)
            finally:
                _release_file_lock(fd, lock_path)
        return target_dir

    single_archive = bin_dir / "payload.tar.gz"
    chunks = sorted(bin_dir.glob("payload.tar.gz.[0-9][0-9]"))
    has_payload = single_archive.exists() or bool(chunks)

    if not has_payload:
        return bin_dir

    # Always compute the deterministic content signature first so stale/partial
    # binaries are never trusted blindly.
    signature = _archive_signature(single_archive, chunks)
    target_dir = (
        bin_dir
        if _is_dir_writable(bin_dir)
        else Path.home() / ".auracore" / "aurarouter" / "bin" / package_name / plat
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    thread_lock = _get_thread_lock(target_dir)
    with thread_lock:
        if _is_extraction_ready(target_dir, binary_name, signature):
            return target_dir

        lock_path = target_dir / _EXTRACT_LOCK
        fd = _acquire_file_lock(lock_path)
        try:
            if _is_extraction_ready(target_dir, binary_name, signature):
                return target_dir

            _clear_extracted_files(target_dir)
            _extract_archive(single_archive, chunks, target_dir, logger)
            tmp_marker = target_dir / f"{_EXTRACT_MARKER}.{os.getpid()}.tmp"
            tmp_marker.write_text(signature, encoding="utf-8")
            os.replace(tmp_marker, target_dir / _EXTRACT_MARKER)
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
        if resolved not in _DLL_DIR_HANDLES:
            logger.debug("Adding DLL directory: %s", resolved)
            _DLL_DIR_HANDLES[resolved] = os.add_dll_directory(resolved)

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
