"""The Things page: Tasks, Approvals and Calendar as three tabs.

Extracted unchanged from ``desktop_qt.DesktopWindow._build_things`` (J-26).
Sets ``_things_views`` and ``things`` on the window; tab refresh stays there."""

from __future__ import annotations

from PySide6.QtWidgets import QWidget


def build_things_page(window) -> QWidget:
    """Tasks + Approvals + Calendar as tabs; Tasks is the real to-do list (J-35)."""

    from ..desktop_qt import THINGS_TABS, ThingsPage  # late: desktop_qt imports this package

    window._things_views = {
        "tasks": None,
        "approvals": window._build_approvals(),
        "calendar": window._build_calendar(),
    }
    window.things = ThingsPage(
        [(k, f"nav.{k}", window._things_views[k]) for k in THINGS_TABS], language=window.language
    )
    window.things.new_reminder.connect(lambda: window.quick_action("reminder"))
    window.things.tab_changed.connect(lambda _k: window._refresh_things())
    return window.things
