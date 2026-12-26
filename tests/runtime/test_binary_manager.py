"""Tests for aurarouter.runtime.binary_manager."""

import os
import sys

import pytest

from aurarouter.runtime.binary_manager import BinaryManager


class TestDetectPlatform:
    def test_returns_valid_key(self):
        """detect_platform() returns one of the three supported keys."""
        try:
            key = BinaryManager.detect_platform()
            assert key in ("win-x64", "linux-x64", "macos-x64")
        except RuntimeError:
            # Unsupported platform is acceptable in CI
            pytest.skip("Running on unsupported platform")

    def test_win_platform(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr("platform.machine", lambda: "AMD64")
        assert BinaryManager.detect_platform() == "win-x64"

    def test_linux_platform(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr("platform.machine", lambda: "x86_64")
        assert BinaryManager.detect_platform() == "linux-x64"

    def test_darwin_platform(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr("platform.machine", lambda: "x86_64")
        assert BinaryManager.detect_platform() == "macos-x64"

    def test_unsupported_raises(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "freebsd")
        monkeypatch.setattr("platform.machine", lambda: "x86_64")
        with pytest.raises(RuntimeError, match="Unsupported platform"):
            BinaryManager.detect_platform()


class TestResolveServerBinary:
    def test_env_var_takes_priority(self, tmp_path, monkeypatch):
        """AURAROUTER_LLAMACPP_BIN env var takes priority over bundled."""
        binary = tmp_path / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
        binary.write_bytes(b"fake")
        if sys.platform != "win32":
            os.chmod(binary, 0o755)
        monkeypatch.setenv("AURAROUTER_LLAMACPP_BIN", str(binary))
        result = BinaryManager.resolve_server_binary()
        assert result == binary.resolve()

    def test_env_var_invalid_falls_to_bundled(self, tmp_path, monkeypatch):
        """Invalid AURAROUTER_LLAMACPP_BIN falls back to bundled binary."""
        monkeypatch.setenv("AURAROUTER_LLAMACPP_BIN", str(tmp_path / "nope.exe"))

        plat_dir = tmp_path / "bin" / "win-x64"
        plat_dir.mkdir(parents=True)
        binary = plat_dir / "llama-server.exe"
        binary.write_bytes(b"fake")

        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr("platform.machine", lambda: "AMD64")
        monkeypatch.setattr(
            BinaryManager, "get_bundled_bin_dir", staticmethod(lambda: plat_dir)
        )
        result = BinaryManager.resolve_server_binary()
        assert result == binary.resolve()

    def test_bundled_binary(self, tmp_path, monkeypatch):
        """Falls back to bundled binary in the package bin/ directory."""
        plat_dir = tmp_path / "bin" / "win-x64"
        plat_dir.mkdir(parents=True)
        binary = plat_dir / "llama-server.exe"
        binary.write_bytes(b"fake")

        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr("platform.machine", lambda: "AMD64")
        monkeypatch.setattr(
            BinaryManager, "get_bundled_bin_dir", staticmethod(lambda: plat_dir)
        )
        monkeypatch.delenv("AURAROUTER_LLAMACPP_BIN", raising=False)
        result = BinaryManager.resolve_server_binary()
        assert result == binary.resolve()

    def test_not_found_raises(self, monkeypatch, tmp_path):
        """Raises FileNotFoundError when no binary can be found."""
        monkeypatch.delenv("AURAROUTER_LLAMACPP_BIN", raising=False)
        monkeypatch.setattr(
            BinaryManager,
            "get_bundled_bin_dir",
            staticmethod(lambda: tmp_path / "nonexistent"),
        )
        with pytest.raises(FileNotFoundError, match="llama.cpp backend|llama-server binary"):
            BinaryManager.resolve_server_binary()


class TestValidateBinary:
    def test_existing_file(self, tmp_path):
        """Returns True for an existing file."""
        binary = tmp_path / "llama-server"
        binary.write_bytes(b"fake")
        if sys.platform != "win32":
            os.chmod(binary, 0o755)
        assert BinaryManager.validate_binary(binary) is True

    def test_missing_file(self, tmp_path):
        """Returns False for a non-existent path."""
        assert BinaryManager.validate_binary(tmp_path / "nope") is False


    def test_explicit_backend_selection_via_config_and_env(self, tmp_path, monkeypatch):
        """config['backend'] and AURAROUTER_BACKEND select a sidecar deterministically."""
        import importlib
        import importlib.util
        import types

        monkeypatch.delenv("AURAROUTER_LLAMACPP_BIN", raising=False)
        binary_name = BinaryManager._binary_name()
        bin_dir = tmp_path / "fake_cuda12"
        bin_dir.mkdir()
        fake_bin = bin_dir / binary_name
        fake_bin.write_bytes(b"fake")

        setup_called = []
        fake_mod = types.SimpleNamespace(
            get_bin_dir=lambda: bin_dir,
            setup_runtime_environment=lambda: setup_called.append(True),
        )

        class _Spec:
            origin = str(tmp_path / "fake_cuda12" / "__init__.py")

        real_find_spec = importlib.util.find_spec
        real_import = importlib.import_module
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name, *a, **kw: _Spec() if name == "aurarouter_cuda12" else real_find_spec(name, *a, **kw),
        )
        monkeypatch.setattr(
            importlib,
            "import_module",
            lambda name, *a, **kw: fake_mod if name == "aurarouter_cuda12" else real_import(name, *a, **kw),
        )
        monkeypatch.setattr(BinaryManager, "validate_binary", classmethod(lambda cls, p: p == fake_bin))

        resolved = BinaryManager.resolve_server_binary({"backend": "aurarouter-cuda12"})
        assert resolved == fake_bin.resolve()
        assert setup_called == [True]

        monkeypatch.setenv("AURAROUTER_BACKEND", "aurarouter-cuda12")
        resolved_env = BinaryManager.resolve_server_binary()
        assert resolved_env == fake_bin.resolve()

        monkeypatch.setenv("AURAROUTER_BACKEND", "aurarouter-nonexistent")
        with pytest.raises(FileNotFoundError, match="Explicitly requested backend"):
            BinaryManager.resolve_server_binary()
