"""Small helpers so page text and accessible names follow the app language (row 2376, F29/F30).

``window._bind`` only knows ``text`` and ``placeholder``. These helpers register
tiny adapters in the same list, so the window's existing language switch also
retitles stat captions and accessible names without any change to the window.
"""

from __future__ import annotations

from PySide6.QtWidgets import QLabel, QWidget


class _AccessibleProxy:
    """Looks like a label to ``_apply_language_ui`` (``setText``) but sets a11y text."""

    def __init__(self, widget: QWidget, field: str):
        self._widget, self._field = widget, field

    def setText(self, text: str) -> None:  # noqa: N802 - the window's loop calls this name
        if self._field == "name":
            self._widget.setAccessibleName(text)
        else:
            self._widget.setAccessibleDescription(text)


def bind_accessible(window, widget: QWidget, name_key: str, desc_key: str | None = None) -> None:
    """Set the accessible name (and description) from i18n now and on every language change."""
    from . import a11y

    a11y.describe(widget, window._t(name_key), window._t(desc_key) if desc_key else "", focus=False)
    window._bind(_AccessibleProxy(widget, "name"), name_key)
    if desc_key:
        window._bind(_AccessibleProxy(widget, "desc"), desc_key)


def translate_chips(window, labels: dict[str, QLabel], keys: dict[str, str]) -> None:
    """Translate the caption above each stat value. ``labels`` keeps its English keys
    (the refresh code reads ``labels["Profile"]``); only the visible caption changes."""
    for caption, key in keys.items():
        chip = labels[caption].parentWidget()
        cap = chip.layout().itemAt(0).widget()
        cap.setText(window._t(key))
        window._bind(cap, key)
