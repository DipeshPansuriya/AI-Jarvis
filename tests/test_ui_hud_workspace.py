"""The Workspace HUD page (row 2493).

Headless (offscreen) checks for the page's contract:

* injected task/project/completed providers render grouped to-dos, project
  cards, blockers and milestones, with no real to-do store touched;
* memory numbers come from a real temp SQLite file opened read-only, and a
  missing file or an over-budget recall probe falls back to dashes;
* done-in-past uses ``digest.done_in_past`` over the last seven days;
* refresh runs off the UI thread, every control has an accessible name, the
  language switch reaches ``hi_en``, caps hold, and no colour literal or
  network call is used.
"""

import json
import os
import re
import socket
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("JARVIS_NO_QSETTINGS", "1")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QWidget  # noqa: E402

from jarvis.ui import a11y, design, hud, hud_workspace  # noqa: E402
from qt_support import corner_lightness  # noqa: E402
from test_desktop_qt import qapp, pump  # noqa: E402,F401

UI = Path(__file__).resolve().parents[1] / "src" / "jarvis" / "ui"
HEX = re.compile(r"#[0-9a-fA-F]{3,8}\b")

NOW = datetime(2026, 12, 19, 18, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _temp_home(monkeypatch, tmp_path):
    """No test can reach the developer's ~/.jarvis, even through a default path."""
    monkeypatch.setenv("HOME", str(tmp_path))


TASKS = [
    {"title": "Wire memory panel", "project": "AI-Jarvis", "due": "TODAY", "done": False, "priority": "high"},
    {"title": "HUD mockup", "project": "AI-Jarvis", "due": "TODAY", "done": True, "priority": "normal"},
    {"title": "Pick microphone", "project": "Jarvis OS", "due": "TODAY", "done": False, "priority": "high"},
    {"title": "Theme pass", "project": "Embed Bot", "due": "TOMORROW", "done": False, "priority": "low"},
]

PROJECTS = {
    "projects": [
        {
            "name": "AI-Jarvis",
            "pct": 78,
            "phases": [("P1", 100), ("P2", 100), ("P3", 100), ("P4", 34)],
            "chips": ["GREEN", {"text": "1 BLOCKER", "tone": "warn"}],
        },
        {"name": "Embed Bot", "pct": 45, "phases": [], "chips": ["6 OPEN"]},
    ],
    "blockers": [
        {"name": "Microphone dead on launch", "owner": "DIPESH", "severity": "critical"},
        {"name": "Ruff ruleset not chosen", "owner": "MIRA", "severity": "medium"},
    ],
    "milestones": [
        {"name": "Phase 1 exit", "status": "DONE"},
        {"name": "HUD workspace build", "status": "NEXT"},
    ],
}

COMPLETED = [
    {"title": "HUD command mockup shipped", "done_at": "2026-12-19T10:32:00+00:00", "owner": "MIRA"},
    {"title": "Old work", "done_at": "2026-12-10T09:00:00+00:00", "owner": "DIPESH"},
    {"title": "Future work", "done_at": "2026-12-20T09:00:00+00:00", "owner": "DIPESH"},
]


def make_page(tmp_path, **kwargs):
    """A page with every store injected; the default memory file never exists."""
    kwargs.setdefault("tasks_provider", lambda: TASKS)
    kwargs.setdefault("projects_provider", lambda: PROJECTS)
    kwargs.setdefault("completed_provider", lambda: COMPLETED)
    kwargs.setdefault("memory_path", tmp_path / "missing-memory.db")
    kwargs.setdefault("now_fn", lambda: NOW)
    page = hud_workspace.build_page(QWidget(), **kwargs)
    page.resize(1280, 760)
    return page


# -- row 2511: the name comes from config, the header never overlaps ----------


class _NameHost(QWidget):
    """A stand-in host: a config mapping and/or an injected name."""

    def __init__(self, name: str | None = None, cfg: dict | None = None):
        super().__init__()
        self.cfg = cfg or {}
        if name is not None:
            self.name = name


def _rect(widget, root):
    """The widget's rect in ``root`` coordinates (Qt geometry is parent-relative)."""
    from PySide6.QtCore import QRect

    return QRect(widget.mapTo(root, widget.rect().topLeft()), widget.size())


def _settle(qapp, page, width, height=760):
    page.resize(width, height)
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None, timeout_s=4.0)
    qapp.processEvents()


def test_the_brand_is_the_configured_app_name(qapp, tmp_path):
    page = hud_workspace.build_page(_NameHost(cfg={"app": {"name": "Mira"}}))
    assert page.agent_name == "Mira"
    assert page.brand.text() == "MIRA"
    page.set_agent_name("Ada")
    assert page.brand.text() == "ADA"
    page.deleteLater()


def test_a_page_without_a_host_uses_the_neutral_default(qapp, tmp_path):
    page = hud_workspace.build_page(QWidget())
    assert page.brand.text() == hud.AGENT_NAME.upper()
    page.deleteLater()


@pytest.mark.parametrize("width", (835, 1016, 1176, 1440))
def test_header_columns_never_overlap(qapp, tmp_path, width):
    """Fixed columns: brand | search | chips | status | spacer | clock.

    835 is the page inside a 1440-wide window with the rail and the chat dock
    open: the narrow case that used to push the clock over the status.
    """
    page = make_page(tmp_path)
    _settle(qapp, page, width)
    strip = page.header
    columns = {
        "brand": [page.brand, page.brand_sub],
        "search": [page.search],
        "status": [page.pill],
        "clock": [page.clock, page.clock_date],
    }
    if page.tabs_host.isVisible():
        columns["chips"] = [page.tabs_host]
    rects = {}
    for name, widgets in columns.items():
        merged = _rect(widgets[0], page)
        for widget in widgets[1:]:
            merged = merged.united(_rect(widget, page))
        rects[name] = merged
        inside = merged.translated(-strip.mapTo(page, strip.rect().topLeft()))
        assert strip.rect().contains(inside), (name, merged, strip.geometry())
    order = [name for name in ("brand", "search", "chips", "status", "clock") if name in rects]
    for left, right in zip(order, order[1:]):
        assert rects[left].right() < rects[right].left(), (left, right, rects[left], rects[right])
    page.hide()
    page.deleteLater()


def test_the_page_fits_a_1280_wide_window(qapp, tmp_path):
    page = make_page(tmp_path)
    assert page.minimumSizeHint().width() <= 1016
    page.deleteLater()


@pytest.mark.parametrize("width", (835, 1016, 1440))
def test_all_projects_link_keeps_its_column_and_never_touches_the_chips(qapp, tmp_path, width):
    """Row 2511: the section link is not pushed onto the project chips."""
    page = make_page(tmp_path)
    _settle(qapp, page, width)
    assert page.project_cards, "the fixture renders project cards"
    link = _rect(page.projects_link, page)
    assert page.projects_link.text() == "ALL PROJECTS ›"
    card = page.projects_link.parentWidget()
    assert _rect(card, page).contains(link), (link, card.geometry())
    for project in page.project_cards:
        for chip in project.chips:
            assert not link.intersects(_rect(chip, page)), (chip.text(), link)
    # The kicker yields first: it elides before the link loses a character.
    kicker = page.projects_kicker
    assert kicker.shown_text() == kicker.text() or kicker.shown_text().endswith("…")
    assert page.projects_link.shown_text() == page.projects_link.text()
    page.hide()
    page.deleteLater()


def test_a_narrow_column_elides_the_heading_not_the_link(qapp, tmp_path):
    page = make_page(tmp_path)
    _settle(qapp, page, 1016)
    kicker = page.projects_kicker
    assert kicker.text() == "PROJECT STATUS"
    if kicker.width() < kicker.sizeHint().width():
        assert kicker.shown_text().endswith("…")
    assert page.projects_link.shown_text() == page.projects_link.text()
    page.hide()
    page.deleteLater()



def memory_db(tmp_path) -> Path:
    """A small real memory file: FTS chunks, facts with a triple, timestamps."""
    path = tmp_path / "memory.db"
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            "CREATE VIRTUAL TABLE memory_fts USING fts5("
            "content, source UNINDEXED, meta UNINDEXED)"
        )
        chunks = [
            ("Jarvis HUD project notes", "MEMORY.md"),
            ("Jarvis voice loop and memory recall", "NOTES.md"),
            ("Project phase plan for the HUD", "PLAN.md"),
            ("Voice sample and project status", "MEMORY.md"),
        ]
        for content, source in chunks:
            conn.execute(
                "INSERT INTO memory_fts(content, source, meta) VALUES (?, ?, ?)",
                (content, source, json.dumps({"source": source})),
            )
        conn.execute(
            "CREATE TABLE facts (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL,"
            " created_at TEXT NOT NULL, confidence REAL NOT NULL DEFAULT 0.8,"
            " subject TEXT NOT NULL DEFAULT '', predicate TEXT NOT NULL DEFAULT '',"
            " object TEXT NOT NULL DEFAULT '')"
        )
        facts = [
            ("Arjun leads the HUD project", "Arjun", "leads", "HUD project", 0.9, "2026-12-18T10:00:00"),
            ("Arjun works at Nous Research", "Arjun", "works at", "Nous Research", 0.8, "2026-12-19T09:30:00"),
        ]
        for text, subject, predicate, obj, confidence, created_at in facts:
            conn.execute(
                "INSERT INTO facts(text, created_at, confidence, subject, predicate, object)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (text, created_at, confidence, subject, predicate, obj),
            )
        conn.commit()
    finally:
        conn.close()
    return path


def rows_text(rows, attribute):
    return [getattr(row, attribute).text() for row in rows]


# -- palette -----------------------------------------------------------------


def test_workspace_module_has_no_colour_literal():
    offenders = [
        f"{number}: {line.strip()}"
        for number, line in enumerate((UI / "hud_workspace.py").read_text().splitlines(), 1)
        if HEX.search(line)
    ]
    assert offenders == []


def test_theme_sheet_comes_from_the_shared_hud_builder(qapp, tmp_path):
    page = make_page(tmp_path)
    page.apply_theme("light")
    sheet = page.styleSheet()
    assert design.HUD_LIGHT["cyan"] in sheet
    assert sheet.count("{") == sheet.count("}")
    assert min(int(px) for px in re.findall(r"font-size:\s*(\d+)px", sheet)) >= 12
    page.deleteLater()


class _Host(QWidget):
    """A window stub with the resolved theme name ``desktop_qt`` keeps."""

    def __init__(self, theme: str):
        super().__init__()
        self._theme_name = theme


def test_page_paints_and_styles_from_its_own_theme(qapp, tmp_path):
    previous = design.active_theme()
    try:
        design.set_active("dark")
        page = make_page(tmp_path)
        page.show()
        pump(qapp)
        page.apply_theme("dark")
        dark = corner_lightness(page)
        assert design.HUD["cyan"] in page.styleSheet()
        assert design.HUD_LIGHT["cyan"] not in page.styleSheet()
        page.apply_theme("light")
        light = corner_lightness(page)
        assert dark < 60.0, dark
        assert light > 180.0, light
        assert light - dark > 100.0, (dark, light)
        assert design.HUD_LIGHT["cyan"] in page.styleSheet()
        assert design.HUD["cyan"] not in page.styleSheet()
        page.hide()
        page.deleteLater()
    finally:
        design.set_active(previous)


def test_show_follows_the_window_theme_switch(qapp, tmp_path):
    previous = design.active_theme()
    host = _Host("dark")
    try:
        design.set_active("dark")
        page = hud_workspace.build_page(
            host,
            tasks_provider=lambda: [],
            projects_provider=lambda: {},
            completed_provider=lambda: [],
            memory_path=tmp_path / "missing.db",
        )
        page.resize(1280, 760)
        page.show()
        pump(qapp)
        assert design.HUD["cyan"] in page.styleSheet()
        assert corner_lightness(page) < 60.0
        host._theme_name = "light"
        page.hide()
        page.show()
        pump(qapp)
        assert design.HUD_LIGHT["cyan"] in page.styleSheet()
        assert design.HUD["cyan"] not in page.styleSheet()
        assert corner_lightness(page) > 180.0
        page.hide()
        page.deleteLater()
    finally:
        design.set_active(previous)


# -- tasks -------------------------------------------------------------------


def test_tasks_are_grouped_by_project_with_ring_counts(qapp, tmp_path):
    page = make_page(tmp_path)
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)
    assert page.ring.text() == "1/4"
    assert page.ring.counts() == (1, 4)
    assert page.left_label.text() == "3 left today"
    assert list(page.task_groups) == ["AI-Jarvis", "Jarvis OS", "Embed Bot"]
    assert [row.title_label.text() for row in page.task_rows] == [
        "Wire memory panel", "HUD mockup", "Pick microphone", "Theme pass",
    ]
    assert page.task_rows[0].done is False
    assert page.task_rows[1].done is True
    assert page.task_rows[0].title_label.font().strikeOut() is False
    assert page.task_rows[1].title_label.font().strikeOut() is True
    assert "HIGH" in page.task_rows[0].meta_label.text()
    assert "DONE" in page.task_rows[1].meta_label.text()
    assert page.tasks_empty.isHidden()
    page.hide()
    page.deleteLater()


def test_filters_are_visual_only(qapp, tmp_path):
    page = make_page(tmp_path)
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)
    before = [row.title_label.text() for row in page.task_rows]
    page.filter_buttons["mine"].click()
    assert page.active_filter == "mine"
    assert page.filter_buttons["mine"].isChecked()
    assert [row.title_label.text() for row in page.task_rows] == before
    page.filter_buttons["team"].click()
    assert page.active_filter == "team"
    assert [row.title_label.text() for row in page.task_rows] == before
    page.hide()
    page.deleteLater()


def test_task_cap_keeps_the_whole_ring_count(qapp, tmp_path):
    many = [
        {"title": f"Task {index}", "project": "Cap", "done": index % 2 == 0, "priority": "normal"}
        for index in range(250)
    ]
    page = make_page(
        tmp_path, tasks_provider=lambda: many, projects_provider=lambda: [], completed_provider=lambda: []
    )
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)
    assert page.task_total == 250
    assert page.task_done == 125
    assert page.ring.text() == "125/250"
    assert len(page.task_rows) == hud_workspace.MAX_TASKS == 200
    assert sum(len(rows) for rows in page.task_groups.values()) == 200
    page.hide()
    page.deleteLater()


# -- projects, blockers, milestones -----------------------------------------


def test_project_cards_phases_chips_and_blockers(qapp, tmp_path):
    page = make_page(tmp_path)
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)
    assert len(page.project_cards) == 2
    first, second = page.project_cards
    assert first.name == "AI-Jarvis"
    assert first.pct_label.text() == "78%"
    assert first.meter.fraction() == pytest.approx(0.78)
    assert [meter.fraction() for meter in first.phase_meters] == pytest.approx([1.0, 1.0, 1.0, 0.34])
    assert [label.text() for label in first.phase_labels] == ["P1", "P2", "P3", "P4"]
    assert first.chip_texts_now() == ["GREEN", "1 BLOCKER"]
    assert second.pct_label.text() == "45%"
    assert first.chip_texts_now() and page.projects_empty.isHidden()

    assert [(row.name, row.owner, row.level) for row in page.blocker_rows] == [
        ("Microphone dead on launch", "DIPESH", "high"),
        ("Ruff ruleset not chosen", "MIRA", "medium"),
    ]
    assert [(row.name, row.status) for row in page.milestone_rows] == [
        ("Phase 1 exit", "DONE"),
        ("HUD workspace build", "NEXT"),
    ]
    assert page.blockers_empty.isHidden()
    assert page.milestones_empty.isHidden()
    page.hide()
    page.deleteLater()


def test_project_and_blocker_caps(qapp, tmp_path):
    projects = [{"name": f"Project {i}", "pct": i, "phases": [], "chips": []} for i in range(20)]
    blockers = [{"name": f"Blocker {i}", "owner": "X", "severity": "low"} for i in range(20)]
    milestones = [{"name": f"Milestone {i}", "status": "NEXT"} for i in range(20)]
    page = make_page(
        tmp_path,
        tasks_provider=lambda: [],
        projects_provider=lambda: {"projects": projects, "blockers": blockers, "milestones": milestones},
        completed_provider=lambda: [],
    )
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)
    assert len(page.project_cards) == hud_workspace.MAX_PROJECTS == 12
    assert len(page.blocker_rows) == hud_workspace.MAX_BLOCKERS == 12
    assert len(page.milestone_rows) == hud_workspace.MAX_MILESTONES == 12
    page.hide()
    page.deleteLater()


# -- done in the past --------------------------------------------------------


def test_done_in_past_renders_only_the_last_seven_days(qapp, tmp_path):
    page = make_page(tmp_path)
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)
    assert page.done_total == 1
    assert [row.title for row in page.done_rows] == ["HUD command mockup shipped"]
    assert re.fullmatch(r"\d{2}:\d{2}", page.done_rows[0].when_text)
    assert page.done_empty.isHidden()
    assert "1 done" in page.done_total_label.text()
    page.hide()
    page.deleteLater()


# -- memory ------------------------------------------------------------------


def test_memory_stats_come_from_a_real_read_only_sqlite_file(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))  # no developer ~/.jarvis is reachable
    path = memory_db(tmp_path)
    before = path.read_bytes()
    page = make_page(tmp_path, memory_path=path)
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)
    data = page.memory_data
    assert data["available"] is True
    assert data["chunks"] == 4
    assert data["facts"] == 2
    assert data["conversations"] == 0
    assert data["nodes"] >= 6
    assert data["edges"] >= 1
    assert data["recall_runs"] == 4
    assert data["recall_median_ms"] is not None
    assert page.memory_tiles["chunks"].value_text() == "4"
    assert page.memory_tiles["facts"].value_text() == "2"
    assert page.memory_tiles["graph"].value_text() == str(data["nodes"])
    assert page.memory_tiles["recall"].value_text() != hud.DASH
    assert "P95" in page.memory_tiles["recall"].detail_text()
    assert page.graph_view.node_count() == data["nodes"]
    assert "2026-12-19 09:30" in page.memory_last.text()
    assert page.memory_note.isHidden()
    assert "MEMORY HOT" in page.pill.text()
    assert path.read_bytes() == before  # opened read-only, never written
    page.hide()
    page.deleteLater()


def test_missing_memory_falls_back_to_dashes(qapp, tmp_path):
    page = make_page(tmp_path, memory_path=tmp_path / "no-such.db")
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)
    assert page.memory_data["available"] is False
    for key in ("recall", "chunks", "facts", "graph"):
        assert page.memory_tiles[key].value_text() == hud.DASH
    assert not page.memory_note.isHidden()
    assert "MEMORY \u2014" in page.pill.text()
    page.hide()
    page.deleteLater()


def test_recall_probe_stops_at_the_total_budget(tmp_path):
    path = memory_db(tmp_path)

    class Clock:
        now = 0.0

        def __call__(self):
            return self.now

    clock = Clock()

    def slow_probe(conn, queries, k=5):
        clock.now += 0.2
        return {"median_ms": 9.0, "p95_ms": 9.0, "runs": 1}

    data = hud_workspace.memory_snapshot(path, probe=slow_probe, clock=clock)
    assert data["available"] is True
    assert data["probe_over_budget"] is True
    assert data["recall_median_ms"] is None
    assert data["recall_p95_ms"] is None
    assert data["recall_runs"] == 0


def test_recall_probe_uses_all_four_queries_inside_budget(tmp_path):
    path = memory_db(tmp_path)
    seen = []

    class Clock:
        now = 0.0

        def __call__(self):
            return self.now

    clock = Clock()

    def probe(conn, queries, k=5):
        seen.append(tuple(queries))
        clock.now += 0.1
        return {"median_ms": 1.0, "p95_ms": 1.0, "runs": 1}

    data = hud_workspace.memory_snapshot(path, probe=probe, clock=clock)
    assert seen == [(query,) for query in hud_workspace.SAMPLE_QUERIES]
    assert data["probe_over_budget"] is False
    assert data["recall_runs"] == 4
    assert data["recall_median_ms"] == pytest.approx(1.0)
    assert data["recall_p95_ms"] == pytest.approx(1.0)


# -- empty, error and language states ---------------------------------------


def test_empty_providers_render_empty_states_and_zero_ring(qapp, tmp_path):
    page = hud_workspace.build_page(
        QWidget(),
        tasks_provider=lambda: [],
        projects_provider=lambda: [],
        completed_provider=lambda: [],
        memory_path=tmp_path / "missing.db",
        now_fn=lambda: NOW,
    )
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)
    assert page.ring.text() == "0/0"
    assert page.task_rows == [] and page.task_groups == {}
    assert not page.tasks_empty.isHidden()
    assert page.project_cards == [] and not page.projects_empty.isHidden()
    assert page.blocker_rows == [] and not page.blockers_empty.isHidden()
    assert page.milestone_rows == [] and not page.milestones_empty.isHidden()
    assert page.done_total == 0 and not page.done_empty.isHidden()
    for key in ("recall", "chunks", "facts", "graph"):
        assert page.memory_tiles[key].value_text() == hud.DASH
    assert page.updated.text() == "● UPDATED JUST NOW"
    page.hide()
    page.deleteLater()


def test_a_raising_provider_shows_an_error_state_without_clearing_others(qapp, tmp_path):
    def boom():
        raise RuntimeError("tasks exploded")

    page = make_page(tmp_path, tasks_provider=boom)
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)
    assert page.task_rows == []
    assert not page.tasks_error.isHidden()
    assert page.tasks_error.text() == "TASKS UNAVAILABLE"
    assert page.tasks_empty.isHidden()
    assert len(page.project_cards) == 2  # other providers still rendered
    assert page.errors["tasks"].startswith("RuntimeError")
    page.hide()
    page.deleteLater()


def test_project_and_done_provider_errors_are_isolated(qapp, tmp_path):
    def boom_projects():
        raise RuntimeError("projects exploded")

    def boom_done():
        raise RuntimeError("done exploded")

    page = make_page(tmp_path, projects_provider=boom_projects, completed_provider=boom_done)
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)
    assert page.project_cards == []
    assert not page.projects_error.isHidden()
    assert not page.blockers_error.isHidden()
    assert not page.milestones_error.isHidden()
    assert len(page.task_rows) == 4  # tasks still render
    assert page.done_rows == []
    assert not page.done_error.isHidden()
    assert page.done_empty.isHidden()
    page.hide()
    page.deleteLater()


def test_a_foreign_memory_file_falls_back_to_dashes(qapp, tmp_path):
    foreign = tmp_path / "not-a-memory.db"
    foreign.write_bytes(b"this is not sqlite " * 32)
    page = make_page(tmp_path, memory_path=foreign)
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)
    assert page.memory_data["available"] is False
    assert page.memory_tiles["chunks"].value_text() == hud.DASH
    assert "MEMORY UNAVAILABLE" in page.memory_note.text()
    page.hide()
    page.deleteLater()


def test_hi_en_switch_reaches_labels_and_rows(qapp, tmp_path):
    page = make_page(tmp_path)
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)
    page.set_language("hi_en")
    assert page.language == "hi_en"
    for text in (page.todo_kicker.text(), page.filter_buttons["all"].text(), page.accessibleName(), page.updated.text()):
        assert text and not any("\u0900" <= ch <= "\u097f" for ch in text), text  # UX 14: English labels
    page.set_language("en")
    assert page.todo_kicker.text() == "TO-DO · TODAY"
    assert page.filter_buttons["all"].text() == "ALL"
    assert page.updated.text() == "● UPDATED JUST NOW"
    page.hide()
    page.deleteLater()


def test_every_actionable_control_has_an_accessible_name(qapp, tmp_path):
    page = make_page(tmp_path)
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)
    assert page.accessibleName() == "Workspace"
    assert page.accessibleDescription()
    assert page.ring.accessibleName()
    assert page.refresh_button.accessibleName()
    for button in page.filter_buttons.values():
        assert button.accessibleName()
    missing = a11y.apply_names(page)
    assert missing == [], [type(widget).__name__ for widget in missing]
    page.hide()
    page.deleteLater()


# -- threading, timers, safety ----------------------------------------------


def test_refresh_runs_off_the_ui_thread_and_stops_when_hidden(qapp, tmp_path):
    def slow():
        time.sleep(0.35)
        return TASKS

    started = time.monotonic()
    page = make_page(tmp_path, tasks_provider=slow)
    page.show()
    elapsed = time.monotonic() - started
    assert elapsed < 0.25, f"the provider ran on the UI thread ({elapsed:.2f}s)"
    assert page.task_rows == []
    assert page._refresh_timer.isActive()
    assert pump(qapp, lambda: bool(page.task_rows), timeout_s=5.0)
    assert page.updated.text() == "● UPDATED JUST NOW"
    page.hide()
    pump(qapp)
    assert not page._refresh_timer.isActive()
    page.deleteLater()


def test_refresh_uses_no_network_and_no_task_store(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    tasks_db = tmp_path / "tasks.db"
    monkeypatch.setenv("JARVIS_TASKS_DB", str(tasks_db))

    def no_network(*_args, **_kwargs):
        raise AssertionError("the workspace page opened a network socket")

    monkeypatch.setattr(socket, "socket", no_network)
    page = hud_workspace.build_page(
        QWidget(),
        tasks_provider=lambda: [],
        projects_provider=lambda: [],
        completed_provider=lambda: [],
        now_fn=lambda: NOW,
    )
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)
    assert not tasks_db.exists()
    assert page.memory_data["available"] is False  # the temp HOME has no memory file
    page.hide()
    page.deleteLater()


# -- search (row 2504) -------------------------------------------------------


def search_for(page, text):
    """Type into the shared field and deliver the query at once (no debounce wait)."""
    page.search.set_text(text, notify=True)
    return page


def test_search_narrows_tasks_projects_and_blockers(qapp, tmp_path):
    page = make_page(tmp_path)
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)

    search_for(page, "memory")
    assert [row.title_label.text() for row in page.task_rows] == ["Wire memory panel"]
    assert page.project_cards == []
    assert page.blocker_rows == []
    assert page.search_note.isHidden()

    search_for(page, "blocker")  # a chip on the AI-Jarvis card
    assert page.task_rows == []
    assert [card.name for card in page.project_cards] == ["AI-Jarvis"]

    search_for(page, "ruleset")  # a blocker's name
    assert page.task_rows == [] and page.project_cards == []
    assert [row.owner for row in page.blocker_rows] == ["MIRA"]

    search_for(page, "")
    assert len(page.task_rows) == 4
    assert len(page.project_cards) == 2
    assert len(page.blocker_rows) == 2
    assert page.search_note.isHidden()
    page.hide()
    page.deleteLater()


def test_no_match_shows_one_plain_line_and_clearing_restores(qapp, tmp_path):
    page = make_page(tmp_path)
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)

    search_for(page, "zzzz")
    assert page.task_rows == [] and page.project_cards == [] and page.blocker_rows == []
    assert page.search_note.text() == "No matches for zzzz."
    assert not page.search_note.isHidden()
    # The data is not empty, so the per-section empty states stay quiet.
    assert page.tasks_empty.isHidden()
    assert page.projects_empty.isHidden()
    assert page.blockers_empty.isHidden()
    assert page.ring.text() == "1/4"  # counts still describe the whole snapshot

    search_for(page, "")
    assert len(page.task_rows) == 4 and len(page.project_cards) == 2
    assert page.search_note.isHidden()
    page.hide()
    page.deleteLater()


def test_search_never_reads_a_provider(qapp, tmp_path):
    reads = {"tasks": 0, "projects": 0, "completed": 0}

    def counted(name, payload):
        def read():
            reads[name] += 1
            return payload

        return read

    page = make_page(
        tmp_path,
        tasks_provider=counted("tasks", TASKS),
        projects_provider=counted("projects", PROJECTS),
        completed_provider=counted("completed", COMPLETED),
    )
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)
    before = dict(reads)

    search_for(page, "memory")
    search_for(page, "blocker")
    search_for(page, "")
    assert reads == before  # filtering only re-renders the last snapshot
    page.hide()
    page.deleteLater()


def test_search_matches_hinglish_and_devanagari(qapp, tmp_path):
    tasks = [
        {"title": "Yaar dost kahan hai", "project": "", "done": False, "priority": "normal"},
        {"title": "\u0926\u094b\u0938\u094d\u0924 \u0915\u0939\u093e\u0901", "project": "",
         "done": False, "priority": "normal"},
    ]
    page = make_page(
        tmp_path,
        tasks_provider=lambda: tasks,
        projects_provider=lambda: [],
        completed_provider=lambda: [],
    )
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)

    search_for(page, "dost")
    assert [row.title_label.text() for row in page.task_rows] == ["Yaar dost kahan hai"]
    assert [row.title_label.text() for rows in page.task_groups.values() for row in rows] == [
        "Yaar dost kahan hai"
    ]

    search_for(page, "\u0915\u0939\u093e\u0901")
    assert [row.title_label.text() for row in page.task_rows] == [
        "\u0926\u094b\u0938\u094d\u0924 \u0915\u0939\u093e\u0901"
    ]
    page.hide()
    page.deleteLater()


def test_search_field_is_named_for_a_screen_reader(qapp, tmp_path):
    page = make_page(tmp_path)
    page.show()
    assert pump(qapp, lambda: page.last_refreshed is not None)
    assert page.search.edit.placeholderText() == "Search tasks\u2026"
    assert page.search.accessibleName() == "Search tasks"
    assert page.search.edit.accessibleName() == "Search tasks"
    assert "Clear Search tasks" == page.search.clear_button.accessibleName()
    assert a11y.apply_names(page) == []
    page.hide()
    page.deleteLater()
