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
