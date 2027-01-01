"""Quiet empty states on Projects & Team, Calendar, Jobs and Workspace.

A page with nothing to show says so in a sentence instead of a row of zeros and
dashes, "not available" never looks like zero, a control that does nothing is
not drawn, and the real window's Calendar and Workspace show the real stores.
"""

import copy
import os
from datetime import datetime, timedelta

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("JARVIS_NO_QSETTINGS", "1")

import pytest
import yaml

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QWidget  # noqa: E402

from jarvis.tasks import TaskStore  # noqa: E402
from jarvis.ui import hud_calendar, hud_jobs, hud_projects_team, hud_workspace  # noqa: E402
from test_desktop_qt import qapp, pump  # noqa: E402,F401


@pytest.fixture(autouse=True)
def _temp_stores(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("JARVIS_TASKS_DB", str(tmp_path / "tasks.db"))


def _show(qapp, page, ready):
    page.resize(1016, 700)
    page.show()
    assert pump(qapp, ready, timeout_s=4.0)
    qapp.processEvents()
    return page


class _Cfg:
    def __init__(self, raw):
        self.raw = raw

    def calendar_cfg(self):
        return dict(self.raw.get("calendar") or {})


class _Data:
    def __init__(self, raw, events=()):
        self.raw = raw
        self.events = list(events)
        self.calls = []

    def cfg(self):
        return _Cfg(self.raw)

    def calendar(self, days=7, past_days=0):
        self.calls.append((days, past_days))
        return {"events": self.events, "error": None}


class _Host(QWidget):
    """The parts of DesktopWindow the two default providers use."""

    def __init__(self, raw=None, events=()):
        super().__init__()
        self.data = _Data(raw or {}, events)
        self.opened = []

    def show_panel(self, key):
        self.opened.append(key)


# -- projects & team -----------------------------------------------------------


def test_projects_hides_zero_counts_and_the_agents_card_without_a_source(qapp):
    page = hud_projects_team.build_page(
        QWidget(), rows_provider=lambda: [], members_provider=lambda: []
    )
    _show(qapp, page, lambda: page.snapshot().updated is not None)
    assert not page.projects_count.isVisible()
    assert not page.team_count.isVisible()
    assert not page.agents_card.isVisible()  # nothing reports agents: not "0 running"
    assert page.projects_note.isVisible()
    page.deleteLater()


def test_projects_hides_missing_member_and_agent_cells(qapp):
    page = hud_projects_team.build_page(
        QWidget(),
        rows_provider=lambda: [],
        members_provider=lambda: [{"name": "Mira"}],
        agents_provider=lambda: [{"name": "Mira"}],
    )
    _show(qapp, page, lambda: page.snapshot().updated is not None)
    assert page.agents_card.isVisible()
    assert page.team_count.isVisible()
    row, agent = page.roster_rows[0], page.agent_rows[0]
    assert not row.role.isVisible() and not row.task.isVisible()
    assert not agent.detail.isVisible() and not agent.elapsed.isVisible()
    assert row.open.text() == "0 open"  # a real zero still reads as zero
    page.deleteLater()


# -- calendar ------------------------------------------------------------------


def test_calendar_off_says_how_to_turn_it_on_and_shows_no_free_time(qapp):
    host = _Host({"calendar": {"enabled": False}})
    page = hud_calendar.build_page(host)
    _show(qapp, page, lambda: page.off_box.isVisible())
    assert "off" in page.off_label.text() and page.turn_on_button.isVisible()
    assert host.data.calls == []  # an off calendar is never read
    assert not page.free_card.isVisible()
    assert not page.body_holder.isVisible()
    page.deleteLater()


def test_calendar_reads_the_window_calendar_including_last_week(qapp):
    now = datetime.now().astimezone().replace(hour=10, minute=0, second=0, microsecond=0)
    event = {"id": "1", "title": "Standup", "start": now.isoformat(),
             "end": (now + timedelta(minutes=30)).isoformat()}
    host = _Host({"calendar": {"enabled": True}}, [event])
    page = hud_calendar.build_page(host)
    _show(qapp, page, lambda: bool(page.timeline.blocks))
    assert host.data.calls[0][1] >= 7  # "Past · last 7 days" is really asked for
    assert page.free_card.isVisible()
    assert not page.conflict_card.isVisible()  # no overlaps: nothing to show
    page.deleteLater()


def test_dashboard_calendar_can_look_back(tmp_path, shipped_cfg):
    from jarvis.dashboard_data import DashboardData

    yesterday = (datetime.now().astimezone() - timedelta(days=1)).replace(hour=10)
    raw = copy.deepcopy(shipped_cfg.raw)
    raw["calendar"].update(enabled=True, backend="fake", fake={"fixtures": [{
        "id": "a", "title": "Old", "start": yesterday.isoformat(),
        "end": (yesterday + timedelta(hours=1)).isoformat(),
    }]})
    config = tmp_path / "jarvis.yaml"
    config.write_text(yaml.safe_dump(raw))
    data = DashboardData(str(config))
    assert data.calendar(days=7)["events"] == []
    assert [e["title"] for e in data.calendar(days=7, past_days=7)["events"]] == ["Old"]


def test_calendar_draws_no_placeholder_counts(qapp):
    page = hud_calendar.build_page(QWidget())
    _show(qapp, page, lambda: True)
    for label in (page.updated, page.today_count, page.past_count,
                  page.upcoming_count, page.prep_count):
        assert not label.isVisible()
    assert not page.free_card.isVisible()  # never read: "540 min free" would be invented
    page.deleteLater()


# -- jobs ----------------------------------------------------------------------


def test_jobs_with_nothing_scheduled_is_one_quiet_card(qapp):
    page = hud_jobs.build_page(QWidget(), provider=lambda: {"jobs": [], "recent": []})
    _show(qapp, page, lambda: page.jobs_empty.isVisible())
    assert not page.summary_box.isVisible()
    assert not page.table.isVisible()
    assert not page.recent_card.isVisible() and not page.failing_card.isVisible()
    assert not page.jobs_count.isVisible()
    page.deleteLater()


def test_jobs_history_unavailable_is_not_shown_as_zero(qapp):
    payload = {
        "jobs": [{"name": "Briefing", "enabled": True}],
        "recent": [],
        "summary": {"jobs": 1, "enabled": 1, "success": 0, "failure": 0, "skipped": 0, "failing": 0},
        "reason": "history is unavailable (no such table: runs); run counts are zero",
    }
    page = hud_jobs.build_page(QWidget(), provider=lambda: payload)
    _show(qapp, page, lambda: page.table.rowCount() == 1)
    for key in ("success", "failure", "skipped"):
        assert not page.tiles[key].value_label.isVisible(), key
    for key in ("jobs", "enabled", "failing"):
        assert page.tiles[key].value_label.isVisible(), key
    assert page.tiles["failing"].value_text() == "0"  # a real zero
    assert page.table.isVisible()
    page.deleteLater()


# -- workspace -----------------------------------------------------------------


def test_workspace_empty_state_draws_no_zeros_dead_controls_or_dashes(qapp, tmp_path):
    host = _Host()
    host.cfg = {"app": {"name": "Friday"}}
    page = hud_workspace.build_page(
        host, tasks_provider=lambda: [], projects_provider=lambda: [],
        completed_provider=lambda: [], memory_path=tmp_path / "none.db",
    )
    _show(qapp, page, lambda: page.last_refreshed is not None)
    assert not page.ring.isVisible()
    assert not page.left_label.isVisible() and not page.done_total_label.isVisible()
    assert not any(button.isVisible() for button in page.filter_buttons.values())
    assert not page.tabs_host.isVisible()
    assert not page.pill.isVisible()
    assert not page.memory_tiles["chunks"].value_label.isVisible()
    assert not page.memory_last.isVisible()
    assert not any(label.isVisible() for label in page.probe_labels)
    assert not page.milestones_card.isVisible()
    assert "Friday" in page.memory_note.text()
    assert page.tasks_empty.isVisible()
    page.deleteLater()


def test_workspace_links_open_their_page_by_mouse_and_keyboard(qapp, tmp_path):
    host = _Host()
    page = hud_workspace.build_page(
        host, projects_provider=lambda: [], memory_path=tmp_path / "none.db"
    )
    _show(qapp, page, lambda: page.last_refreshed is not None)
    QTest.mouseClick(page.projects_link, Qt.MouseButton.LeftButton)
    QTest.keyClick(page.bench_link, Qt.Key.Key_Return)
    QTest.keyClick(page.new_link, Qt.Key.Key_Space)
    assert host.opened == ["hud-projects", "hud-memory", "things"]
    assert page.projects_link.focusPolicy() != Qt.FocusPolicy.NoFocus
    assert page.projects_link.accessibleName()
    page.deleteLater()


def test_workspace_shows_the_real_tasks_and_ledger_projects(qapp, tmp_path, monkeypatch):
    store = TaskStore()
    store.add("Renew passport", priority="high")
    done = store.add("Buy milk")
    store.complete(done.id)
    store.add("Next month", due=(datetime.now().astimezone() + timedelta(days=30)).isoformat())
    store.close()
    rows = [
        {"project": "Alpha", "state": "Blocked", "task": "Wire it", "owner": "qa"},
        {"project": "Alpha", "state": "Done", "task": "Draw it", "owner": "qa"},
    ]
    monkeypatch.setattr(hud_projects_team, "_default_rows_provider", lambda: lambda: rows)
    page = hud_workspace.build_page(_Host(), memory_path=tmp_path / "none.db")
    _show(qapp, page, lambda: page.last_refreshed is not None)
    assert sorted(row.title for row in page.task_rows) == ["Buy milk", "Renew passport"]
    assert page.task_done == 1
    assert page.done_total == 1
    assert [card.name for card in page.project_cards] == ["Alpha"]
    assert page.project_cards[0].pct == 50
    assert len(page.blocker_rows) == 1
    page.deleteLater()


def test_workspace_never_creates_a_task_store(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(hud_projects_team, "_default_rows_provider", lambda: lambda: [])
    page = hud_workspace.build_page(_Host(), memory_path=tmp_path / "none.db")
    _show(qapp, page, lambda: page.last_refreshed is not None)
    assert not (tmp_path / "tasks.db").exists()
    page.deleteLater()
