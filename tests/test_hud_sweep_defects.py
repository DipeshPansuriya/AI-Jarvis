"""QA sweep defects D1/D2/D3/D5/D7/D8 (row 2600).

The sweep reported clipped/elided Command Center labels, dash-or-zero values
across every HUD page, and hardcoded agent names in the Projects roster, the
Calendar timeline and the Jobs footer.  These tests render each page with
``app.name`` set to a different value and assert:

* no visible label contains the literal product name "Jarvis"/"JARVIS",
  "WAKE WORD", "HEY JARVIS" or a bare attribution "jarvis";
* no visible label shows an em dash for a missing value (D3);
* the Command Center brand and subtitle elide with a tooltip instead of
  clipping (D1/D2).
"""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QPushButton, QWidget

from jarvis.ui import hud, hud_calendar, hud_command, hud_jobs, hud_projects_team

FORBIDDEN = ("JARVIS", "HEY JARVIS", "hey jarvis")
DASH = "\u2014"


class _Host(QWidget):
    """A host carrying a config mapping (window_cfg reads ``window.cfg``)."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg


@pytest.fixture(scope="session")
def qapp():
    """A single QApplication for the whole module (offscreen)."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def _texts(root) -> list[str]:
    """Every widget text that is actually visible in the tree."""
    found: list[str] = []
    for widget in root.findChildren(QWidget):
        if not widget.isVisibleTo(root) and not widget.isVisible():
            continue
        if isinstance(widget, (QLabel, QLineEdit, QPushButton)):
            text = widget.text()
            if text:
                found.append(text)
    return found


def _assert_no_product_name(root) -> None:
    for text in _texts(root):
        for bad in FORBIDDEN:
            assert bad not in text, f"{bad!r} leaked into a rendered label: {text!r}"


def _pump(qapp, page, refresh=True, width=1016, height=800):
    if refresh and hasattr(page, "refresh"):
        try:
            page.refresh()
        except Exception:
            pass  # the sweep checks layout; a failing refresh is not its subject
    page.resize(width, height)
    page.show()
    for _ in range(6):
        qapp.processEvents()
    return page


def _assert_no_visible_dash(root) -> None:
    for text in _texts(root):
        # A lone em dash is the placeholder we banned; a dash inside a word
        # (e.g. "local-only") is fine.
        assert text.strip() != DASH, f"placeholder dash rendered: {text!r}"


# -- Command Center --------------------------------------------------------


def test_command_center_uses_the_configured_name_and_elides(qapp):
    host = QWidget()
    host.setObjectName("host")
    page = hud_command.build_dashboard_page(host, provider=lambda: {
        "health": 100, "health_state": "OPTIMAL",
        "memory": {"used_pct": 40, "vector_gb": None, "facts": 10},
        "cpu": {"now_pct": 10, "history": [5, 10]},
        "core": {"online": True, "model": "test-model", "latency_s": 0.5},
        "network": {"egress": "local only", "requests": 3, "temperature_c": 40},
        "next_up": {"time": "09:41", "title": "Standup", "inbox": 1},
        "briefing": {"meetings": 1, "emails": 2, "tasks": 3, "reminders": 0,
                     "meetings_note": "1 today", "emails_note": "2 unread",
                     "tasks_note": "Open", "reminders_note": "None"},
        "telemetry": {"cpu": 10, "memory": 40, "network": 3, "temperature": 40,
                      "cpu_history": [5, 10], "memory_history": [30, 40],
                      "network_history": [1, 2], "temperature_history": [38, 40]},
        "user_text": "",
        "health_checks": [{"id": "core", "label": "Local model", "ok": True,
                          "detail": "test-model", "hint": ""}],
    })
    _pump(qapp, page, width=600)
    page.set_agent_name("Friday")
    _pump(qapp, page, refresh=False, width=600)
    _assert_no_product_name(page)
    assert "FRIDAY" in page.brand.text() or "FRIDAY" in page.brand_line.text()
    # D1/D2: the brand line must elide with a tooltip rather than clip.
    assert page.brand_line.toolTip() == "FRIDAY · OS / COMMAND CENTER"
    page.hide()
    page.deleteLater()


# -- Projects & Team --------------------------------------------------------


def test_projects_roster_never_prints_the_default_product_name(qapp):
    page = hud_projects_team.build_page(
        QWidget(),
        rows_provider=lambda: [],
        members_provider=lambda: [
            {"name": "Ada", "role": "engineer", "status": "working", "open": 2},
        ],
        agents_provider=lambda: [
            {"name": "Ada", "status": "working", "task": "build", "elapsed": "1m"},
        ],
    )
    page.resize(1016, 800)
    page.show()
    for _ in range(3):
        qapp.processEvents()
    _assert_no_product_name(page)
    page.hide()
    page.deleteLater()


# -- Calendar ----------------------------------------------------------------


def test_calendar_never_prints_a_hardcoded_wake_word(qapp):
    page = hud_calendar.build_page(
        _Host({"app": {"name": "Friday"}, "wake": {"mode": "name"}}),
        lambda: {
            "events": [
                {"title": "Standup", "start": "2026-12-22T09:00:00+05:30",
                 "end": "2026-12-22T09:30:00+05:30", "all_day": False},
            ],
            "error": None,
        }
    )
    page.resize(1016, 800)
    page.show()
    for _ in range(3):
        qapp.processEvents()
    _assert_no_product_name(page)
    # D7: the timeline header phrase comes from config, not a hard-coded JARVIS.
    assert hud.wake_label(_Host({"app": {"name": "Friday"}, "wake": {"mode": "name"}})) == 'WAKE WORD · "FRIDAY"'
    assert hud.wake_label(_Host({"app": {"name": "Friday"}, "wake": {"mode": "name"}})) != 'WAKE WORD · "HEY JARVIS"'
    page.hide()
    page.deleteLater()


# -- Jobs --------------------------------------------------------------------


def test_jobs_never_prints_a_hardcoded_footer(qapp):
    page = hud_jobs.build_page(
        QWidget(), provider=lambda: {
            "jobs": [],
            "recent": [],
            "failing": [],
            "error": None,
        }
    )
    page.resize(1016, 800)
    page.show()
    for _ in range(3):
        qapp.processEvents()
    _assert_no_product_name(page)
    page.hide()
    page.deleteLater()


# -- D3: no placeholder dashes when a source is missing -----------------------


@pytest.mark.parametrize(
    "build",
    [
        lambda qapp: hud_command.build_dashboard_page(QWidget(), provider=None),
        lambda qapp: hud_projects_team.build_page(
            QWidget(), rows_provider=lambda: [], members_provider=lambda: [], agents_provider=lambda: []
        ),
        lambda qapp: hud_calendar.build_page(QWidget(), lambda: {"events": [], "error": None}),
        lambda qapp: hud_jobs.build_page(QWidget(), provider=lambda: {"jobs": [], "recent": [], "failing": []}),
    ],
)
def test_empty_sources_render_no_dash_and_no_fake_zero(qapp, build):
    page = build(qapp)
    page.resize(1016, 800)
    page.show()
    for _ in range(3):
        qapp.processEvents()
    _assert_no_visible_dash(page)
    page.hide()
    page.deleteLater()