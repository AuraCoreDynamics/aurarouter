"""GUI backend selector seam preparing AuraRouter for PySide6 -> pywebview migration."""

from __future__ import annotations

import os
from typing import Literal

GuiBackend = Literal["qt", "webview"]

ENV_GUI_BACKEND = "AURAROUTER_GUI_BACKEND"
DEFAULT_GUI_BACKEND: GuiBackend = "qt"


def resolve_gui_backend(explicit: str | None = None) -> GuiBackend:
    """Resolve the active GUI backend from ``explicit`` or ``AURAROUTER_GUI_BACKEND``.

    Currently defaults to ``"qt"`` (PySide6). Setting ``"webview"`` reserves the
    forward AuraCore ``pywebview`` extra (``pip install "aurarouter[gui-webview]"``)
    and raises ``NotImplementedError`` until the GUI refactor epic lands.
    """
    raw = explicit if explicit is not None else os.environ.get(ENV_GUI_BACKEND, "")
    candidate = raw.strip().lower() or DEFAULT_GUI_BACKEND

    if candidate == "qt":
        return "qt"
    if candidate == "webview":
        raise NotImplementedError(
            "The 'webview' GUI backend is staged for the upcoming pywebview GUI refactor "
            "(extra: pip install \"aurarouter[gui-webview]\"). "
            "Use AURAROUTER_GUI_BACKEND=qt with pip install \"aurarouter[gui]\" for now."
        )
    raise ValueError(
        f"Unknown GUI backend '{candidate}'. Supported values: 'qt', 'webview'."
    )
