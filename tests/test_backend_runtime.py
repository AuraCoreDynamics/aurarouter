"""Unit tests for aurarouter.backend_runtime and thin sidecar delegation."""

from __future__ import annotations

import ctypes
import importlib
import io
import sys
import tarfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from aurarouter import backend_runtime


def _build_tar_gz_bytes(filename: str, payload: bytes) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo(name=filename)
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def _expected_binary_name() -> str:
    return "llama-server.exe" if sys.platform == "win32" else "llama-server"


def test_detect_platform_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(backend_runtime.platform, "machine", lambda: "AMD64")
    assert backend_runtime.detect_platform() == "win-x64"

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(backend_runtime.platform, "machine", lambda: "x86_64")
    assert backend_runtime.detect_platform() == "linux-x64"

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(backend_runtime.platform, "machine", lambda: "arm64")
    assert backend_runtime.detect_platform() == "macos-arm64"

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(backend_runtime.platform, "machine", lambda: "x86_64")
    assert backend_runtime.detect_platform() == "macos-x64"

    monkeypatch.setattr(sys, "platform", "freebsd13")
    monkeypatch.setattr(backend_runtime.platform, "machine", lambda: "riscv64")
    with pytest.raises(RuntimeError, match="Unsupported platform"):
        backend_runtime.detect_platform()


def test_ensure_extracted_single_archive(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin" / "win-x64"
    bin_dir.mkdir(parents=True)
    binary = _expected_binary_name()
    archive = bin_dir / "payload.tar.gz"
    archive.write_bytes(_build_tar_gz_bytes(binary, b"fake-binary"))

    result = backend_runtime.ensure_extracted(bin_dir, "aurarouter-test", "win-x64")
    assert result == bin_dir
    assert (bin_dir / binary).read_bytes() == b"fake-binary"
    assert (bin_dir / backend_runtime._EXTRACT_MARKER).exists()


def test_ensure_extracted_chunked_archive(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin" / "win-x64"
    bin_dir.mkdir(parents=True)
    binary = _expected_binary_name()
    raw = _build_tar_gz_bytes(binary, b"chunked-binary-" * 200)
    mid = len(raw) // 2
    (bin_dir / "payload.tar.gz.00").write_bytes(raw[:mid])
    (bin_dir / "payload.tar.gz.01").write_bytes(raw[mid:])

    result = backend_runtime.ensure_extracted(bin_dir, "aurarouter-cuda12", "win-x64")
    assert result == bin_dir
    assert (bin_dir / binary).read_bytes() == b"chunked-binary-" * 200


def test_ensure_extracted_readonly_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ro_dir = tmp_path / "readonly" / "win-x64"
    ro_dir.mkdir(parents=True)
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    binary = _expected_binary_name()
    (ro_dir / "payload.tar.gz").write_bytes(_build_tar_gz_bytes(binary, b"ro-binary"))

    monkeypatch.setattr(backend_runtime, "_is_dir_writable", lambda p: False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    result = backend_runtime.ensure_extracted(ro_dir, "aurarouter-cuda13", "win-x64")
    expected = fake_home / ".auracore" / "aurarouter" / "bin" / "aurarouter-cuda13" / "win-x64"
    assert result == expected
    assert (expected / binary).read_bytes() == b"ro-binary"


def test_run_cuda_diagnostic_os_branching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "cuda"
    bin_dir.mkdir()
    monkeypatch.setattr(
        backend_runtime.subprocess,
        "check_output",
        lambda *args, **kwargs: "570.86, 24576, 20480\n",
    )

    # Windows path with existing DLL
    monkeypatch.setattr(sys, "platform", "win32")
    dll_path = bin_dir / "cudart64_13.dll"
    dll_path.write_bytes(b"mz")
    fake_windll = MagicMock()
    monkeypatch.setattr(ctypes, "WinDLL", fake_windll, raising=False)
    res_win = backend_runtime.run_cuda_diagnostic(bin_dir, cuda_major=13)
    assert res_win["gpu_present"] is True
    assert res_win["driver_version"] == "570.86"
    assert res_win["vram_total_mb"] == 24576
    assert res_win["vram_free_mb"] == 20480
    assert res_win["dll_load_status"] == "Success"
    fake_windll.assert_called_once_with(str(dll_path))

    # Linux path with missing .so
    monkeypatch.setattr(sys, "platform", "linux")
    res_linux_missing = backend_runtime.run_cuda_diagnostic(bin_dir, cuda_major=12)
    assert res_linux_missing["dll_load_status"] == "Missing: libcudart.so.12"

    # Linux path with existing .so
    so_path = bin_dir / "libcudart.so.12"
    so_path.write_bytes(b"elf")
    fake_cdll = MagicMock()
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    res_linux = backend_runtime.run_cuda_diagnostic(bin_dir, cuda_major=12)
    assert res_linux["dll_load_status"] == "Success"
    fake_cdll.assert_called_once_with(str(so_path))


def test_run_cuda_diagnostic_nvidia_smi_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_smi(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi not found")

    monkeypatch.setattr(backend_runtime.subprocess, "check_output", fail_smi)
    monkeypatch.setattr(sys, "platform", "win32")
    res = backend_runtime.run_cuda_diagnostic(tmp_path, cuda_major=12)
    assert res["gpu_present"] is False
    assert res["driver_version"] == "Unknown"
    assert res["dll_load_status"] == "Missing: cudart64_12.dll"


@pytest.mark.parametrize(
    ("repo_dir", "pkg_name", "dist_name"),
    [
        ("aurarouter-cuda12", "aurarouter_cuda12", "aurarouter-cuda12"),
        ("aurarouter-cuda13", "aurarouter_cuda13", "aurarouter-cuda13"),
        ("aurarouter-linux-x64", "aurarouter_linux_x64", "aurarouter-linux-x64"),
        ("aurarouter-macos-x64", "aurarouter_macos_x64", "aurarouter-macos-x64"),
        ("aurarouter-vulkan", "aurarouter_vulkan", "aurarouter-vulkan"),
        ("aurarouter-win-x64", "aurarouter_win_x64", "aurarouter-win-x64"),
    ],
)
def test_sidecar_packages_delegate_to_backend_runtime(
    monkeypatch: pytest.MonkeyPatch,
    repo_dir: str,
    pkg_name: str,
    dist_name: str,
) -> None:
    src_path = Path(__file__).resolve().parents[2] / repo_dir / "src"
    if not src_path.exists():
        pytest.skip(f"Sibling repo not present: {src_path}")

    monkeypatch.syspath_prepend(str(src_path))
    if pkg_name in sys.modules:
        del sys.modules[pkg_name]
    mod = importlib.import_module(pkg_name)
    assert mod.PACKAGE_NAME == dist_name
    assert callable(mod.get_bin_dir)
    assert callable(mod.setup_runtime_environment)
    # Also ensure diagnostics and logging submodules import with zero syntax errors.
    importlib.import_module(f"{pkg_name}.logging")
    diag_mod = importlib.import_module(f"{pkg_name}.diagnostics")
    assert callable(diag_mod.run_diagnostic)


def test_ensure_extracted_replaces_stale_binary_on_payload_change(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin" / "win-x64"
    bin_dir.mkdir(parents=True)
    binary = _expected_binary_name()
    archive = bin_dir / "payload.tar.gz"
    archive.write_bytes(_build_tar_gz_bytes(binary, b"arch-sm80-v1"))

    backend_runtime.ensure_extracted(bin_dir, "aurarouter-cuda12", "win-x64")
    assert (bin_dir / binary).read_bytes() == b"arch-sm80-v1"
    # Simulate an old leftover DLL from the previous architecture build.
    stale_dll = bin_dir / "old_sm80_only.dll"
    stale_dll.write_bytes(b"stale")

    # Replace archive with new payload (different content -> different SHA-256).
    archive.write_bytes(_build_tar_gz_bytes(binary, b"arch-sm90-v2"))
    backend_runtime.ensure_extracted(bin_dir, "aurarouter-cuda12", "win-x64")
    assert (bin_dir / binary).read_bytes() == b"arch-sm90-v2"
    assert not stale_dll.exists()


def test_ensure_extracted_recovers_from_partial_extraction_without_marker(
    tmp_path: Path,
) -> None:
    bin_dir = tmp_path / "bin" / "win-x64"
    bin_dir.mkdir(parents=True)
    binary = _expected_binary_name()
    (bin_dir / "payload.tar.gz").write_bytes(_build_tar_gz_bytes(binary, b"good-binary"))
    # Pre-create truncated binary with NO .aurarouter_extracted marker.
    (bin_dir / binary).write_bytes(b"partial-corrupt")

    backend_runtime.ensure_extracted(bin_dir, "aurarouter-cuda13", "win-x64")
    assert (bin_dir / binary).read_bytes() == b"good-binary"
    assert (bin_dir / backend_runtime._EXTRACT_MARKER).exists()


def test_stale_lockfile_reclaimed_without_timeout(tmp_path: Path) -> None:
    import json
    import time

    lock_path = tmp_path / backend_runtime._EXTRACT_LOCK
    # Dead PID + expired timestamp.
    lock_path.write_text(
        json.dumps({"pid": 999999999, "ts": time.time() - 600.0}),
        encoding="utf-8",
    )

    fd = backend_runtime._acquire_file_lock(lock_path, timeout_s=2.0)
    try:
        meta = json.loads(lock_path.read_text(encoding="utf-8"))
        assert meta["pid"] > 0
        assert meta["ts"] > time.time() - 10.0
    finally:
        backend_runtime._release_file_lock(fd, lock_path)
    assert not lock_path.exists()


def test_binary_manager_discovers_payload_only_and_readonly_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.metadata
    import importlib.util
    import types

    from aurarouter.runtime.binary_manager import BinaryManager

    plat = BinaryManager.detect_platform()
    binary = BinaryManager._binary_name()
    pkg_dir = tmp_path / "site_packages" / "aurarouter_fake_cuda"
    payload_dir = pkg_dir / "bin" / plat
    payload_dir.mkdir(parents=True)
    (payload_dir / "payload.tar.gz").write_bytes(
        _build_tar_gz_bytes(binary, b"extracted-sidecar-bin")
    )

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(backend_runtime, "_is_dir_writable", lambda p: False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    fake_mod = types.ModuleType("aurarouter_fake_cuda")
    fake_mod.get_bin_dir = lambda: backend_runtime.ensure_extracted(
        payload_dir, "aurarouter-fake-cuda", plat
    )
    fake_mod.setup_runtime_environment = lambda: None

    fake_diag = types.ModuleType("aurarouter_fake_cuda.diagnostics")
    fake_diag.run_diagnostic = lambda: {
        "gpu_present": True,
        "dll_load_status": "Success",
    }
    fake_meta = types.ModuleType("aurarouter_fake_cuda.metadata")
    fake_meta.METADATA = {
        "package_name": "aurarouter-fake-cuda",
        "flavor": "CUDA 13.1",
        "compute_type": "GPU (NVIDIA)",
    }

    class _FakeDist:
        metadata = {"Name": "aurarouter-fake-cuda"}
        version = "0.5.13171"

    class _FakeSpec:
        origin = str(pkg_dir / "__init__.py")

    real_import = importlib.import_module
    real_find_spec = importlib.util.find_spec

    def _fake_import(name: str, package: str | None = None):
        if name == "aurarouter_fake_cuda":
            return fake_mod
        if name == "aurarouter_fake_cuda.diagnostics":
            return fake_diag
        if name == "aurarouter_fake_cuda.metadata":
            return fake_meta
        return real_import(name, package)

    def _fake_spec(name: str, package: str | None = None):
        if name == "aurarouter_fake_cuda":
            return _FakeSpec()
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.metadata, "distributions", lambda: [_FakeDist()])
    monkeypatch.setattr(importlib, "import_module", _fake_import)
    monkeypatch.setattr(importlib.util, "find_spec", _fake_spec)
    monkeypatch.setattr(BinaryManager, "validate_binary", classmethod(lambda cls, p: Path(p).exists()))

    discovered = BinaryManager.get_discovered_backends()
    assert len(discovered) == 1
    assert discovered[0]["name"] == "aurarouter_fake_cuda"
    assert discovered[0]["is_valid"] is True

    expected_extracted = (
        fake_home / ".auracore" / "aurarouter" / "bin" / "aurarouter-fake-cuda" / plat / binary
    )
    assert expected_extracted.exists()
    resolved = BinaryManager.resolve_server_binary()
    assert resolved == expected_extracted.resolve()


def test_ensure_extracted_v2_layered_xz_and_tamper_rejection(tmp_path: Path) -> None:
    import hashlib
    import json
    import lzma

    bin_dir = tmp_path / "bin" / "win-x64"
    bin_dir.mkdir(parents=True)
    binary = _expected_binary_name()

    def _make_xz(files: dict[str, bytes]) -> bytes:
        tar_buf = io.BytesIO()
        with tarfile.open(fileobj=tar_buf, mode="w:") as tf:
            for name, content in files.items():
                ti = tarfile.TarInfo(name=name)
                ti.size = len(content)
                tf.addfile(ti, io.BytesIO(content))
        return lzma.compress(tar_buf.getvalue(), format=lzma.FORMAT_XZ)

    rt_bytes = _make_xz({"cudart64_13.dll": b"rt-payload-" * 30})
    eng_bytes = _make_xz({binary: b"eng-payload-" * 20})
    (bin_dir / "cuda-runtime.tar.xz.00").write_bytes(rt_bytes[: len(rt_bytes) // 2])
    (bin_dir / "cuda-runtime.tar.xz.01").write_bytes(rt_bytes[len(rt_bytes) // 2 :])
    (bin_dir / "engine.tar.xz").write_bytes(eng_bytes)

    manifest = {
        "format_version": 2,
        "compression": "xz",
        "platform": "win-x64",
        "bundle_sha256": "test-bundle-sha",
        "layers": [
            {
                "name": "cuda-runtime",
                "chunks": [
                    {
                        "file": "cuda-runtime.tar.xz.00",
                        "size": len(rt_bytes[: len(rt_bytes) // 2]),
                        "sha256": hashlib.sha256(rt_bytes[: len(rt_bytes) // 2]).hexdigest(),
                    },
                    {
                        "file": "cuda-runtime.tar.xz.01",
                        "size": len(rt_bytes) - len(rt_bytes) // 2,
                        "sha256": hashlib.sha256(rt_bytes[len(rt_bytes) // 2 :]).hexdigest(),
                    },
                ],
                "files": [{"name": "cudart64_13.dll", "size": len(b"rt-payload-" * 30)}],
            },
            {
                "name": "engine",
                "chunks": [
                    {
                        "file": "engine.tar.xz",
                        "size": len(eng_bytes),
                        "sha256": hashlib.sha256(eng_bytes).hexdigest(),
                    }
                ],
                "files": [{"name": binary, "size": len(b"eng-payload-" * 20)}],
            },
        ],
    }
    (bin_dir / "payload.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    out = backend_runtime.ensure_extracted(bin_dir, "aurarouter-cuda13", "win-x64")
    assert out == bin_dir
    assert (bin_dir / "cudart64_13.dll").read_bytes() == b"rt-payload-" * 30
    assert (bin_dir / binary).read_bytes() == b"eng-payload-" * 20

    # Tamper chunk and remove marker -> must reject SHA-256 mismatch
    (bin_dir / backend_runtime._EXTRACT_MARKER).unlink()
    (bin_dir / "engine.tar.xz").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        backend_runtime.ensure_extracted(bin_dir, "aurarouter-cuda13", "win-x64")

