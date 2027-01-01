"""The Calendar tab inside Things: event counts and the next 7 days.

Extracted unchanged from ``desktop_qt.DesktopWindow._build_calendar`` (J-26).
Sets ``calendar_stats`` and ``calendar_text`` on the window; the refresh code
stays there."""

from __future__ import annotations

from PySide6.QtWidgets import QWidget


def build_calendar_page(window) -> QWidget:
    panel, labels, text = window._readonly_panel(
        "calendar", [("Events", "…"), ("Today", "…"), ("Backend", "…")]
    )
    window.calendar_stats = labels
    window.calendar_text = text
    return panel
