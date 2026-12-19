"""Headless runtime and GUI-backend seam tests (no PySide6 required)."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from aurarouter.gui_backend import ENV_GUI_BACKEND, resolve_gui_backend


def test_pyproject_extracts_pyside6_and_declares_gui_extras() -> None:
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    deps = data["project"]["dependencies"]
    extras = data["project"]["optional-dependencies"]

    assert not any(dep.lower().startswith("pyside6") for dep in deps)
    assert any(dep.lower().startswith("pyside6") for dep in extras["gui"])
    assert any(dep.lower().startswith("pyside6") for dep in extras["gui-qt"])
    assert any(dep.lower().startswith("pywebview") for dep in extras["gui-webview"])


def test_resolve_gui_backend_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_GUI_BACKEND, raising=False)
    assert resolve_gui_backend() == "qt"
    assert resolve_gui_backend("qt") == "qt"

    monkeypatch.setenv(ENV_GUI_BACKEND, "webview")
    with pytest.raises(NotImplementedError, match="pywebview"):
        resolve_gui_backend()

    monkeypatch.setenv(ENV_GUI_BACKEND, "tk")
    with pytest.raises(ValueError, match="Unknown GUI backend"):
        resolve_gui_backend()


def test_headless_imports_and_cli_help_with_pyside6_blocked() -> None:
    script = (
        "import sys\n"
        "sys.modules['PySide6'] = None\n"
        "sys.modules['PySide6.QtCore'] = None\n"
        "sys.modules['PySide6.QtWidgets'] = None\n"
        "sys.modules['PySide6.QtGui'] = None\n"
        "import aurarouter\n"
        "from aurarouter.fabric import ComputeFabric\n"
        "from aurarouter.api import AuraRouterAPI\n"
        "from aurarouter import cli\n"
        "assert ComputeFabric is not None and AuraRouterAPI is not None\n"
        "sys.argv = ['aurarouter', '--help']\n"
        "try:\n"
        "    cli.main()\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0, f'Unexpected exit code: {exc.code}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "usage:" in proc.stdout.lower()
