"""One registration point for the Updates and "What I learned about you" Settings panels (row 2400, lane K4).

``desktop_qt`` calls ``add_panels(self)`` once where it builds the Settings page and ``set_language(self, code)``
where it fans a language change out, so the window file needs two small lines, not two panels' worth of wiring.
"""

from __future__ import annotations

import logging

from .. import learning
from .learned_panel import LearnedPanel
from .update_panel import UpdateController, UpdatePanel

log = logging.getLogger(__name__)


def _raw(window) -> dict:
    try:
        return window.store.merged()
    except Exception as exc:  # noqa: BLE001 - a settings read problem must not stop the window opening
        log.warning("k4 panels: could not read settings: %s: %s", type(exc).__name__, exc)
        return {}


def add_panels(window) -> None:
    """Create both panels and add them to ``window.settings_content_layout``."""
    language = getattr(window, "language", None)
    window.learned_panel = LearnedPanel(
        lambda: learning.build_service(_raw(window)),
        lambda: learning.parse_mode((_raw(window).get("memory") or {}).get("auto_facts", False)),
        language=language, lazy=True,
    )
    window.update_panel = UpdatePanel(UpdateController(lambda: _raw(window)), language=language, lazy=True)
    window.settings_content_layout.addWidget(window.learned_panel)
    window.settings_content_layout.addWidget(window.update_panel)


def set_language(window, language: str | None) -> None:
    for name in ("learned_panel", "update_panel"):
        panel = getattr(window, name, None)
        if panel is not None:
            panel.set_language(language)


def refresh(window) -> None:
    for name in ("learned_panel", "update_panel"):
        panel = getattr(window, name, None)
        if panel is not None and getattr(panel, "_loaded", False):
            panel.refresh()
