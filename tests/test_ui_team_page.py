"""Team page (row 2476): roster, open assignments, quick assign, offscreen.

No hub, no network: every test injects a fake bridge (or no bridge at all) and
the window's teams config points at a temp file (the `win` fixture does that).
The page is a view: these tests prove what it renders, that one click is one
`assign(agent, task)` call with the exact arguments, and that a missing bridge
is a plain hint with the controls disabled.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["JARVIS_NO_QSETTINGS"] = "1"

import pytest

pytest.importorskip("PySide6")

from pathlib import Path  # noqa: E402

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QLabel  # noqa: E402

from jarvis import desktop_qt, i18n  # noqa: E402
from jarvis.ui import a11y, team_page  # noqa: E402
from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401

DESKTOP_QT = Path(__file__).resolve().parents[1] / "src" / "jarvis" / "desktop_qt.py"
UPDATED = 1_700_000_000.0  # fixed epoch: the stamp is local HH:MM of this moment

STATUS = {
    "members": [{"id": "arjun", "name": "Arjun", "role": "lead", "team": "Ops"}],
    "owners": ["meera"],
    "assignments": [
        {"id": "a1", "agent": "arjun", "task": "Review the inbox", "state": "open"},
        {"id": "a2", "agent": "meera", "task": "Fix the export", "state": "blocked"},
    ],
    "updated": UPDATED,
}


class FakeBridge:
    """The three methods the page is allowed to use; records every call."""

    def __init__(self, status=None, tasks=None, error: str = "") -> None:
        self._status = dict(STATUS if status is None else status)
        self._tasks = tasks
        self._error = error
        self.assign_calls: list[tuple[str, str]] = []
        self.status_calls = 0
        self.tasks_calls = 0

    def status(self):
        self.status_calls += 1
        if self._error:
            raise RuntimeError(self._error)
        return dict(self._status)

    def tasks(self):
        self.tasks_calls += 1
        return [] if self._tasks is None else list(self._tasks)

    def assign(self, agent, task):
        self.assign_calls.append((agent, task))
        return {"ok": True}


def _page(qapp, win, bridge) -> team_page.TeamPage:
    """A standalone page on the test window: same builder the nav uses."""
    page = team_page.build_team_page(win, bridge=bridge)
    page.show()
    pump(qapp)
    return page


def _roster_texts(page) -> list[str]:
    return [page.roster.item(index).text() for index in range(page.roster.count())]


def _chip_texts(page) -> list[str]:
    return [label.text() for label in page.findChildren(QLabel) if label.objectName() == "chipValue"]


def _index_of(page, key: str) -> int:
    for index in range(page.roster.count()):
        if page.roster.item(index).data(Qt.ItemDataRole.UserRole) == key:
            return index
    raise AssertionError(f"{key!r} is not on the roster: {_roster_texts(page)}")


def _updated_prefix(language: str = "en") -> str:
    return i18n.t("team.updated", language).split("{time}")[0]


# -- rendering ---------------------------------------------------------------


def test_page_renders_the_roster_assignments_and_state_chips(qapp, win):
    page = _page(qapp, win, FakeBridge())

    roster = _roster_texts(page)
    assert roster[0] == i18n.t("team.all_members", "en")
    assert any("Arjun" in row and "lead" in row for row in roster)
    assert any("meera" in row and i18n.t("team.owner", "en") in row for row in roster)
    assert _chip_texts(page) == [i18n.t("team.chip.open", "en"), i18n.t("team.chip.waiting", "en")]
    titles = [label.text() for label in page.findChildren(QLabel) if label.objectName() == "agentRowTitle"]
    assert titles == ["Review the inbox", "Fix the export"]
    assert page.summary.text() == i18n.t("team.summary", "en").format(members=2, open=1, waiting=1)
    assert page.updated.text().startswith(_updated_prefix())


def test_roster_merges_the_teams_config_with_the_hub_owners(qapp, win):
    win._teams_store().create_team(
        name="Ops",
        actions=["system_status"],
        members=[
            {"id": "arjun", "name": "Arjun", "prompt": "ops lead", "role": "lead",
             "actions": ["system_status"]},
        ],
    )
    page = _page(qapp, win, FakeBridge(status={"owners": ["meera"], "assignments": []}))

    roster = _roster_texts(page)
    configured = next(row for row in roster if "Arjun" in row)
    assert "lead" in configured and "Ops" in configured and i18n.t("team.owner", "en") not in configured
    assert any("meera" in row and i18n.t("team.owner", "en") in row for row in roster)


def test_selecting_a_member_shows_only_their_assignments(qapp, win):
    page = _page(qapp, win, FakeBridge())
    assert len(_chip_texts(page)) == 2

    page.roster.setCurrentRow(_index_of(page, "arjun"))
    pump(qapp)
    assert _chip_texts(page) == [i18n.t("team.chip.open", "en")]
    assert [label.text() for label in page.findChildren(QLabel)
            if label.objectName() == "agentRowTitle"] == ["Review the inbox"]

    page.roster.setCurrentRow(_index_of(page, team_page.ALL_MEMBERS))
    pump(qapp)
    assert len(_chip_texts(page)) == 2


def test_empty_state_is_plain_language_when_nothing_is_open(qapp, win):
    page = _page(qapp, win, FakeBridge(status={"members": [], "assignments": [], "updated": UPDATED}))
    assert not page.empty.isHidden()
    assert page.empty.text() == i18n.t("team.empty", "en")
    assert not page.roster_empty.isHidden()
    assert page.error.isHidden()
    assert _chip_texts(page) == []


def test_a_bridge_error_is_shown_and_the_rest_of_the_page_stays(qapp, win):
    page = _page(qapp, win, FakeBridge(error="hub unreachable"))
    assert not page.error.isHidden()
    assert page.error.text() == i18n.t("team.error", "en").format(detail="hub unreachable")
    assert page.empty.isHidden()  # an error, not "nothing open"
    assert not page.assign_button.isHidden()
    assert page.assign_button.isEnabled()


# -- quick assign ------------------------------------------------------------


def test_assign_calls_the_bridge_once_with_the_exact_arguments(qapp, win):
    bridge = FakeBridge()
    page = _page(qapp, win, bridge)
    page.roster.setCurrentRow(_index_of(page, "arjun"))
    page.agent.setCurrentIndex(page.agent.findData("arjun"))
    page.task.setText("  review the inbox  ")

    page.assign_button.click()
    pump(qapp)

    assert bridge.assign_calls == [("arjun", "review the inbox")]
    assert page.task.text() == ""
    assert page.note.text() == i18n.t("team.assign_ok", "en").format(name="Arjun")
    assert page.note.objectName() == "statusOk"


def test_return_in_the_task_box_assigns_once_too(qapp, win):
    bridge = FakeBridge()
    page = _page(qapp, win, bridge)
    page.agent.setCurrentIndex(page.agent.findData("arjun"))
    page.task.setText("check the queue")
    page.task.returnPressed.emit()
    assert bridge.assign_calls == [("arjun", "check the queue")]


def test_an_empty_task_does_not_call_the_bridge(qapp, win):
    bridge = FakeBridge()
    page = _page(qapp, win, bridge)
    page.task.setText("   ")
    page.assign_button.click()
    assert bridge.assign_calls == []
    assert page.note.text() == i18n.t("team.assign_empty", "en")
    assert page.note.objectName() == "statusBad"


def test_a_failed_assign_is_shown_and_does_not_raise(qapp, win):
    class Broken(FakeBridge):
        def assign(self, agent, task):
            raise RuntimeError("hub said no")

    bridge = Broken()
    page = _page(qapp, win, bridge)
    page.agent.setCurrentIndex(page.agent.findData("arjun"))
    page.task.setText("do the thing")
    page.assign_button.click()
    assert page.note.text() == i18n.t("team.assign_failed", "en").format(detail="hub said no")
    assert page.note.objectName() == "statusBad"
    assert page.task.text() == "do the thing"  # nothing was sent, so nothing is cleared


def test_an_assign_that_reports_not_ok_is_shown_as_failed(qapp, win):
    class Refusing(FakeBridge):
        def assign(self, agent, task):
            super().assign(agent, task)
            return {"ok": False, "error": "meera is offline"}

    bridge = Refusing()
    page = _page(qapp, win, bridge)
    page.agent.setCurrentIndex(page.agent.findData("meera"))
    page.task.setText("send the digest")
    page.assign_button.click()
    assert bridge.assign_calls == [("meera", "send the digest")]
    assert page.note.text() == i18n.t("team.assign_failed", "en").format(detail="meera is offline")
    assert page.note.objectName() == "statusBad"


# -- refresh, availability, language -----------------------------------------


def test_refresh_reads_status_and_tasks_again_and_moves_the_stamp(qapp, win):
    bridge = FakeBridge()
    page = _page(qapp, win, bridge)
    assert (bridge.status_calls, bridge.tasks_calls) == (1, 1)
    first = page.updated.text()

    page.refresh_button.click()
    pump(qapp)

    assert (bridge.status_calls, bridge.tasks_calls) == (2, 2)
    assert page.updated.text() == first  # same fixed `updated`, still "Updated HH:MM"
    assert page.updated.text().startswith(_updated_prefix())


def test_no_bridge_shows_a_hint_and_disables_the_controls(qapp, win, monkeypatch):
    monkeypatch.setattr(win, "_team_bridge", lambda: None)
    page = _page(qapp, win, None)

    assert not page.no_bridge.isHidden()
    assert page.no_bridge.text() == i18n.t("team.no_bridge", "en")
    for widget in (page.refresh_button, page.agent, page.task, page.assign_button):
        assert not widget.isEnabled(), widget.objectName() or type(widget).__name__
    assert page.empty.isHidden()  # "nothing open" would be misleading without a bridge
    assert page.assign() is False


def test_switching_to_hindi_relabels_the_page_without_calling_the_bridge(qapp, win):
    bridge = FakeBridge()
    page = _page(qapp, win, bridge)
    calls = (bridge.status_calls, bridge.tasks_calls)

    win.language = "hi_en"
    win._apply_language_ui()
    pump(qapp)

    assert (bridge.status_calls, bridge.tasks_calls) == calls  # a language switch never re-reads
    assert win.team_header.text() == i18n.t("team.header", "hi_en").format(name=win.name)
    assert _chip_texts(page) == [i18n.t("team.chip.open", "hi_en"), i18n.t("team.chip.waiting", "hi_en")]
    assert _roster_texts(page)[0] == i18n.t("team.all_members", "hi_en")
    assert page.assign_button.text() == i18n.t("team.assign", "hi_en")


# -- wiring ------------------------------------------------------------------


def test_window_builds_the_page_and_the_nav_opens_it(qapp, win, monkeypatch):
    monkeypatch.setattr(win, "_team_bridge", lambda: None)
    assert "team" in desktop_qt.MORE_NAV
    assert "team" in win.panels
    assert win.panels["team"] is win.team_page
    win.show_panel("team")
    pump(qapp)
    assert win.stack.currentWidget() is win.panels["team"]
    assert win.nav_buttons["team"].isChecked()
    assert win.title_label.text() == i18n.t("nav.team", "en")
    assert win.subtitle_label.text() == i18n.t("panel.team", "en")
    assert win.team_roster is win.team_page.roster


def test_the_window_method_only_delegates_to_the_ui_module():
    """Same rule as test_ui_pages: the builder lives in ui/, the window delegates."""
    lines = DESKTOP_QT.read_text(encoding="utf-8").splitlines()
    starts = [index for index, line in enumerate(lines) if line.startswith("    def _build_team(")]
    assert len(starts) == 1
    body = []
    for line in lines[starts[0] + 1:]:
        if line.strip() and not line.startswith("        "):
            break
        body.append(line)
    assert [line for line in body if line.strip()] == ["        return build_team_page(self)"]


def test_every_control_on_the_page_has_an_accessible_name(qapp, win):
    page = _page(qapp, win, FakeBridge())
    assert a11y.apply_names(page) == []
    assert page.roster.accessibleName() == i18n.t("team.name.roster", "en")
    assert page.task.accessibleName() == i18n.t("team.name.task", "en")
    assert page.assign_button.accessibleName() == i18n.t("team.name.assign", "en")


def test_the_team_strings_exist_in_both_languages():
    keys = sorted(
        key for key in i18n.STRINGS["en"] if key.startswith("team.") or key in ("nav.team", "panel.team")
    )
    assert len(keys) >= 35
    for key in keys:
        assert i18n.t(key, "en") != key, key
        assert i18n.t(key, "hi_en") != key, key
        assert key in i18n.STRINGS["hi_en"], key


# -- search (row 2505) -------------------------------------------------------


def _task_titles(page) -> list[str]:
    return [
        label.text() for label in page.findChildren(QLabel)
        if label.objectName() == "agentRowTitle"
    ]


def test_search_filters_roster_and_assignments_by_member(qapp, win):
    page = _page(qapp, win, FakeBridge())
    page.search_bar.set_text("meera", notify=True)
    pump(qapp)

    roster = _roster_texts(page)
    assert len(roster) == 2  # All members + meera
    assert any("meera" in row for row in roster)
    assert not any("Arjun" in row for row in roster)
    assert _task_titles(page) == ["Fix the export"]
    assert page.search_empty.isHidden()
    assert page.search_query() == "meera"


def test_search_filters_assignments_by_task(qapp, win):
    page = _page(qapp, win, FakeBridge())
    page.search_bar.set_text("export", notify=True)
    pump(qapp)

    assert _roster_texts(page) == [i18n.t("team.all_members", "en")]
    assert _task_titles(page) == ["Fix the export"]
    assert page.empty.isHidden()  # a filtered list, not "nothing open"
    assert page.search_empty.isHidden()


def test_search_no_match_and_clear_restores(qapp, win):
    page = _page(qapp, win, FakeBridge())
    page.search_bar.set_text("zzzznotthere", notify=True)
    pump(qapp)

    assert _roster_texts(page) == [i18n.t("team.all_members", "en")]
    assert _task_titles(page) == []
    assert not page.search_empty.isHidden()
    assert page.search_empty.text() == i18n.t("hud.memory.ask.empty", "en")
    assert page.empty.isHidden()

    page.search_bar.clear()
    pump(qapp)
    assert len(_roster_texts(page)) == 3
    assert _task_titles(page) == ["Review the inbox", "Fix the export"]
    assert page.search_empty.isHidden()


def test_search_never_calls_the_bridge_again(qapp, win):
    bridge = FakeBridge()
    page = _page(qapp, win, bridge)
    calls = (bridge.status_calls, bridge.tasks_calls)

    page.search_bar.set_text("meera", notify=True)
    page.search_bar.clear()
    pump(qapp)
    assert (bridge.status_calls, bridge.tasks_calls) == calls


def test_team_search_bar_is_accessible(qapp, win):
    page = _page(qapp, win, FakeBridge())
    assert a11y.apply_names(page) == []
    assert page.search_bar.edit.accessibleName() == "Search team"
    assert "Clear" in page.search_bar.clear_button.accessibleName()
