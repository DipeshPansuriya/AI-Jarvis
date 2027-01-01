"""Projects & Team HUD page (rows 2492, 2501), offscreen, every provider a fake.

The page's own rules the tests pin:

* it renders project cards (name, owner, open/done, progress, chips), the
  roster, the live agents and the last eight activity rows from injected
  providers;
* the grouping math and the chips are the page's, not the ledger's;
* the main view is ranked and calm: blocked first, then review/in-progress by
  newest activity, then not started, then done; only the top six draw, and the
  ``More projects (N)`` / ``Show less`` controls page through the same ranking;
* an empty provider is a plain empty state, a raising provider is a plain
  "could not read" line for its own section only;
* a refresh recounts, a language switch re-renders without reading anything,
  and every control carries an accessible name in the current language;
* no colour literal lives in the module, and the default providers are empty
  when the hub and the teams file are absent - no test calls the real hub.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["JARVIS_NO_QSETTINGS"] = "1"

import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QWidget  # noqa: E402

from jarvis import desktop_qt, team_bridge  # noqa: E402
from jarvis.ui import a11y, design, hud, hud_projects_team as page_mod  # noqa: E402
from qt_support import corner_lightness  # noqa: E402
from test_desktop_qt import qapp, pump  # noqa: E402,F401

UI = Path(__file__).resolve().parents[1] / "src" / "jarvis" / "ui"
HEX = re.compile(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{8}\b|#[0-9a-fA-F]{3}\b")

ROWS = [
    {"row": 2492, "project": "AI-Jarvis", "state": "In progress", "task": "HUD page",
     "owner": "arjun", "updated": "2026-12-19 10:41"},
    {"row": 2491, "project": "AI-Jarvis", "state": "Blocked", "task": "Ledger schema",
     "owner": "neha", "updated": "2026-12-19 10:32"},
    {"row": 2490, "project": "AI-Jarvis", "state": "Done", "task": "HUD mockup",
     "owner": "arjun", "updated": "2026-12-19 10:18"},
    {"row": 2489, "project": "Embed Chatbot", "state": "Not started", "task": "Widget",
     "owner": "mira", "updated": "2026-12-19 09:58"},
    {"row": 2488, "project": "", "state": "Done", "task": "Cleanup",
     "owner": "mira", "updated": "2026-12-19 09:41"},
]

MEMBERS = [
    {"name": "Mira", "role": "lead", "state": "working", "open": 2, "task": "routing 2 lanes"},
    {"name": "Arjun", "role": "member", "state": "review", "task": "HUD page in PySide6"},
    {"name": "Karan", "role": "viewer"},
]

AGENTS = [
    {"name": "mira", "action": "orchestrate", "detail": "assign -> review -> ledger", "elapsed": "12m"},
    {"name": "arjun", "action": "build", "detail": "hud lane", "elapsed": 480},
]


def project_rows(count, *, state="In progress", owner="mira"):
    """``count`` one-row projects, each a minute newer than the one before."""
    return [
        {"row": 1000 + index, "project": f"P{index:02d}", "state": state,
         "task": f"task {index}", "owner": owner,
         "updated": f"2026-12-19 10:{index % 60:02d}"}
        for index in range(count)
    ]


@pytest.fixture(autouse=True)
def _temp_home(tmp_path, monkeypatch):
    """A temp HOME: no test ever reads the developer's teams file or ledger."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("JARVIS_TEAMS_CONFIG", str(tmp_path / "teams.yaml"))
    monkeypatch.setenv("JARVIS_TEAMS_AUDIT", str(tmp_path / "teams-audit.jsonl"))
    return home


def make_page(rows=ROWS, members=MEMBERS, agents=AGENTS, window=None):
    page = page_mod.build_page(
        window if window is not None else QWidget(),
        rows_provider=lambda: list(rows),
        members_provider=lambda: list(members),
        agents_provider=lambda: list(agents),
    )
    page.resize(1100, 760)
    return page


def show(qapp, page):
    page.show()
    pump(qapp)
    return page


# -- the page ----------------------------------------------------------------


def test_page_renders_fake_providers_offscreen(qapp):
    page = show(qapp, make_page())
    assert page.projects_count.text() == "3 projects"
    assert [card.name.text() for card in page.project_cards] == [
        "AI-Jarvis", "Embed Chatbot", "General",
    ]
    first = page.project_cards[0]
    assert first.owner.text() == "OWNER · arjun"
    assert first.sub.text() == "2 open · 1 done"
    assert first.percent.text() == "33%"
    assert abs(first.meter.fraction() - 1 / 3) < 1e-6
    assert [(chip.text(), chip.property("tone")) for chip in first.chips] == [
        ("BLOCKED 1", "warn"), ("IN PROGRESS 1", None), ("DONE 1", "ok"),
    ]
    assert page.project_cards[1].percent.text() == "0%"
    assert page.project_cards[2].name.text() == "General"  # no project cell, no guess
    assert page.project_cards[2].percent.text() == "100%"
    assert page.projects_note.isHidden()
    assert page.more_button.isHidden()  # three projects: nothing to page
    assert page.less_button.isHidden()

    assert page.team_count.text() == "3 members"
    assert [row.name.text() for row in page.roster_rows] == ["Mira", "Arjun", "Karan"]
    assert page.roster_rows[0].open.text() == "2 open"
    assert page.roster_rows[1].open.text() == "1 open"  # counted from the ledger rows
    assert page.roster_rows[1].role.text() == "MEMBER"
    assert page.roster_rows[2].role.text() == "VIEWER"
    assert page.team_note.isHidden()

    assert page.agents_count.text() == "2 running"
    assert [row.name.text() for row in page.agent_rows] == ["mira · orchestrate", "arjun · build"]
    assert page.agent_rows[0].detail.text() == "assign -> review -> ledger"
    assert page.agent_rows[0].elapsed.text() == "12m"
    assert page.agent_rows[1].elapsed.text() == "8m"  # seconds in, minutes out
    assert page.agents_note.isHidden()

    assert len(page.activity_rows) == 5
    assert page.activity_rows[0].time.text() == "10:41"
    assert page.activity_rows[0].text.text() == "arjun · HUD page"
    assert page.activity_rows[2].text.text() == "arjun · closed · HUD mockup"
    assert page.activity_note.isHidden()

    assert re.fullmatch(r"● UPDATED \d{2}:\d{2}", page.updated.text())
    assert page.snapshot().updated is not None

    image = page.grab().toImage()
    assert not image.isNull() and image.width() > 0
    assert not getattr(page, "_paint_errors", set())
    page.hide()
    page.deleteLater()


def test_grouping_math_open_done_progress_and_order():
    summaries = page_mod.group_projects(ROWS)
    assert [item.name for item in summaries] == ["AI-Jarvis", "Embed Chatbot", ""]
    jarvis = summaries[0]
    assert (jarvis.open, jarvis.done, jarvis.total) == (2, 1, 3)
    assert jarvis.fraction == pytest.approx(1 / 3)
    assert (jarvis.phase, jarvis.updated, jarvis.owner) == (
        page_mod.PHASE_BLOCKED, "2026-12-19 10:41", "arjun",
    )
    embed = summaries[1]
    assert (embed.open, embed.done, embed.fraction) == (1, 0, 0.0)
    assert (embed.phase, embed.owner) == (page_mod.PHASE_NOT_STARTED, "mira")
    general = summaries[2]
    assert (general.open, general.done, general.fraction) == (0, 1, 1.0)
    assert (general.phase, general.owner) == (page_mod.PHASE_DONE, "mira")

    # A row with no project and no state is open, unnamed, and gets no chip.
    loose = page_mod.group_projects([{"task": "something", "owner": "mira"}])
    assert len(loose) == 1 and loose[0].open == 1 and loose[0].chips == ()
    assert loose[0].owner == "mira"

    # Objects work too (team_bridge.LedgerRow is a frozen dataclass).
    ledgers = [
        team_bridge.LedgerRow(row=1, task="t", project="Ops", owner="mira",
                             state="In progress", updated="2026-12-19"),
        team_bridge.LedgerRow(row=2, task="t", project="Ops", owner="mira",
                             state="Done", updated="2026-12-19"),
    ]
    assert page_mod.group_projects(ledgers)[0].done == 1


def test_rank_projects_blocked_first_then_live_work_then_the_rest():
    rows = [
        {"project": "Later blocked", "state": "Blocked", "owner": "neha",
         "updated": "2026-12-19 09:00"},
        {"project": "Newer active", "state": "In progress", "owner": "arjun",
         "updated": "2026-12-19 12:00"},
        {"project": "Older active", "state": "In progress", "owner": "arjun",
         "updated": "2026-12-19 11:00"},
        {"project": "Reviewing", "state": "In review", "owner": "mira",
         "updated": "2026-12-19 10:30"},
        {"project": "Waiting", "state": "Not started", "owner": "karan",
         "updated": "2026-12-19 13:00"},
        {"project": "Finished", "state": "Done", "owner": "mira",
         "updated": "2026-12-19 14:00"},
    ]
    ranked = page_mod.rank_projects(page_mod.group_projects(rows))
    assert [card.name for card in ranked] == [
        "Later blocked", "Newer active", "Older active", "Reviewing", "Waiting", "Finished",
    ]
    assert [card.phase for card in ranked] == [
        page_mod.PHASE_BLOCKED,
        page_mod.PHASE_ACTIVE,
        page_mod.PHASE_ACTIVE,
        page_mod.PHASE_ACTIVE,  # a review state is live work, not "not started"
        page_mod.PHASE_NOT_STARTED,
        page_mod.PHASE_DONE,
    ]
    # The order is the ledger's own, never the row order: the reverse agrees.
    assert page_mod.rank_projects(list(reversed(ranked))) == ranked


def test_rank_projects_breaks_ties_on_newest_update_then_name():
    rows = [
        {"project": "Bravo", "state": "Blocked", "updated": "2026-12-19 10:00"},
        {"project": "Alpha", "state": "Blocked", "updated": "2026-12-19 10:00"},
        {"project": "Charlie", "state": "Blocked", "updated": "2026-12-19 09:00"},
        {"project": "Zulu", "state": "Blocked", "updated": "2026-12-19 11:00"},
    ]
    assert [card.name for card in page_mod.group_projects(rows)] == [
        "Zulu", "Alpha", "Bravo", "Charlie",
    ]
    # No update at all is the oldest: the name alone settles those.
    unreadable = [
        {"project": "Delta", "state": "Blocked"},
        {"project": "Echo", "state": "Blocked"},
    ]
    assert [card.name for card in page_mod.group_projects(unreadable)] == ["Delta", "Echo"]


def test_rank_treats_an_unknown_open_state_as_live_work():
    rows = [
        {"project": "Weird", "state": "Parked", "updated": "2026-12-19 12:00"},
        {"project": "Known", "state": "Not started", "updated": "2026-12-19 13:00"},
        {"project": "Active", "state": "In progress", "updated": "2026-12-19 09:00"},
    ]
    ranked = page_mod.group_projects(rows)
    assert [card.name for card in ranked] == ["Weird", "Active", "Known"]
    assert ranked[0].phase == ""


def test_state_chips_are_ordered_and_capped():
    rows = [
        {"project": "P", "state": "Done"},
        {"project": "P", "state": "Not started"},
        {"project": "P", "state": "In progress"},
        {"project": "P", "state": "Blocked"},
        {"project": "P", "state": "Parked"},  # unknown open state: no chip, still open
    ]
    summary = page_mod.group_projects(rows)[0]
    assert summary.open == 4 and summary.done == 1
    assert summary.chips == (
        ("blocked", 1, "warn"),
        ("in_progress", 1, ""),
        ("not_started", 1, ""),
        ("done", 1, "ok"),
    )
    assert len(summary.chips) <= page_mod.MAX_CHIPS


def test_closed_states_mirror_the_team_bridge():
    assert set(page_mod.CLOSED_STATES) == set(team_bridge.CLOSED_STATES)
    assert page_mod.group_projects([{"project": "P", "state": "Dropped"}])[0].done == 1


def test_roster_state_and_open_counts_come_from_rows():
    members = [
        {"name": "Mira"},  # no state: follows her open rows
        {"name": "Neha", "state": "idle"},
        {"name": "Aditya", "state": "review"},
        {"name": "", "role": "ghost"},  # nameless entries are skipped
    ]
    rows = [
        {"owner": "mira", "state": "In progress", "task": "a"},
        {"owner": "Mira", "state": "Blocked", "task": "b"},
        {"owner": "mira", "state": "Done", "task": "c"},
        {"owner": "neha", "state": "Done", "task": "d"},
    ]
    roster = page_mod.build_roster(members, rows)
    assert [entry.name for entry in roster] == ["Mira", "Aditya", "Neha"]
    assert (roster[0].state, roster[0].open) == ("working", 2)
    assert (roster[1].state, roster[1].open) == ("review", 0)
    assert (roster[2].state, roster[2].open) == ("idle", 0)
    # The same person in two crews is one row.
    assert len(page_mod.build_roster([{"name": "Mira"}, {"name": "mira"}], [])) == 1


def test_empty_providers_render_plain_empty_states(qapp):
    page = show(qapp, make_page(rows=[], members=[], agents=[]))
    assert page.projects_note.text() == "No ledger rows yet."
    assert not page.projects_note.isHidden()
    assert page.team_note.text() == "No team members yet."
    assert page.agents_note.text() == "No agents reported."
    assert page.activity_note.text() == "No activity yet."
    assert page.projects_count.text() == "0 projects"
    assert page.team_count.text() == "0 members"
    assert page.agents_count.text() == "0 running"
    assert page.project_cards == [] and page.roster_rows == [] and page.activity_rows == []
    assert re.fullmatch(r"● UPDATED \d{2}:\d{2}", page.updated.text())
    page.hide()
    page.deleteLater()


def test_raising_providers_render_plain_error_states(qapp):
    def boom(message):
        def fail():
            raise RuntimeError(message)

        return fail

    page = page_mod.build_page(
        QWidget(),
        rows_provider=boom("hub down"),
        members_provider=boom("bad yaml"),
        agents_provider=boom("runner gone"),
    )
    page.resize(1100, 760)
    show(qapp, page)
    assert page.projects_note.text() == "Could not read the ledger: hub down"
    assert page.team_note.text() == "Could not read the roster: bad yaml"
    assert page.agents_note.text() == "Could not read the agents: runner gone"
    for note in (page.projects_note, page.team_note, page.agents_note):
        assert "Traceback" not in note.text() and "RuntimeError" not in note.text()
    assert page.projects_count.text() == hud.DASH
    assert page.activity_note.isHidden()
    assert page.project_cards == [] and page.roster_rows == [] and page.agent_rows == []
    page.hide()
    page.deleteLater()


def test_refresh_recounts_after_the_ledger_changes(qapp):
    store = {"rows": [{"project": "AI-Jarvis", "state": "In progress", "task": "one",
                       "owner": "arjun", "updated": "2026-12-19 10:00"}]}
    page = page_mod.build_page(
        QWidget(),
        rows_provider=lambda: list(store["rows"]),
        members_provider=lambda: [],
        agents_provider=lambda: [],
    )
    page.resize(1100, 760)
    show(qapp, page)
    assert page.project_cards[0].sub.text() == "1 open · 0 done"
    assert page.project_cards[0].percent.text() == "0%"

    store["rows"] = [
        {"project": "AI-Jarvis", "state": "Done", "task": "one", "owner": "arjun",
         "updated": "2026-12-19 10:00"},
        {"project": "AI-Jarvis", "state": "Done", "task": "two", "owner": "arjun",
         "updated": "2026-12-19 10:05"},
        {"project": "AI-Jarvis", "state": "Done", "task": "three", "owner": "arjun",
         "updated": "2026-12-19 10:06"},
        {"project": "AI-Jarvis", "state": "Blocked", "task": "four", "owner": "neha",
         "updated": "2026-12-19 10:07"},
    ]
    page.refresh()
    assert page.project_cards[0].sub.text() == "1 open · 3 done"
    assert page.project_cards[0].percent.text() == "75%"
    assert page.project_cards[0].chips[0].text() == "BLOCKED 1"
    assert len(page.activity_rows) == 4
    page.hide()
    page.deleteLater()


# -- the calm main view: ranking, top six, paging (row 2501) ------------------


def test_main_view_draws_only_the_top_six_ranked_cards(qapp):
    rows = project_rows(9)
    page = show(qapp, make_page(rows=rows, members=[], agents=[]))
    ranked = page_mod.group_projects(rows)
    assert len(ranked) == 9
    assert [card.name.text() for card in page.project_cards] == [
        card.name for card in ranked[: page_mod.MAX_PROJECTS]
    ]
    assert page.projects_count.text() == "9 projects"
    assert page.more_button.text() == "More projects (3)"
    assert not page.more_button.isHidden()
    assert page.less_button.isHidden()
    assert page.projects_note.isHidden()  # the button replaces the old note
    page.hide()
    page.deleteLater()


def test_more_pages_the_next_six_and_show_less_collapses(qapp):
    reads = []
    rows = project_rows(20)
    ranked = page_mod.group_projects(rows)

    def provide():
        reads.append(1)
        return list(rows)

    page = page_mod.build_page(
        QWidget(), rows_provider=provide, members_provider=lambda: [], agents_provider=lambda: []
    )
    page.resize(1100, 760)
    show(qapp, page)
    assert len(page.project_cards) == 6
    assert page.more_button.text() == "More projects (14)"

    page.more_button.click()
    pump(qapp)
    assert len(page.project_cards) == 12
    assert [card.name.text() for card in page.project_cards] == [c.name for c in ranked[:12]]
    assert page.more_button.text() == "More projects (8)"
    assert not page.less_button.isHidden()

    page.more_button.click()
    pump(qapp)
    assert len(page.project_cards) == 18
    assert page.more_button.text() == "More projects (2)"
    assert page.less_button.text() == "Show less"

    page.more_button.click()  # the last two: nothing is left to hide
    pump(qapp)
    assert len(page.project_cards) == 20
    assert page.more_button.isHidden()
    assert page.less_button.isVisible()

    page.less_button.click()
    pump(qapp)
    assert len(page.project_cards) == 6
    assert [card.name.text() for card in page.project_cards] == [c.name for c in ranked[:6]]
    assert page.more_button.text() == "More projects (14)"
    assert page.less_button.isHidden()
    assert len(reads) == 1  # paging redraws the snapshot; it never reads a provider
    page.hide()
    page.deleteLater()


def test_more_and_show_less_are_hidden_at_six_or_fewer(qapp):
    for count in (0, 1, 6):
        page = show(qapp, make_page(rows=project_rows(count), members=[], agents=[]))
        assert len(page.project_cards) == count
        assert page.more_button.isHidden(), count
        assert page.less_button.isHidden(), count
        page.hide()
        page.deleteLater()


def test_progress_is_done_over_done_plus_open(qapp):
    rows = [
        {"project": "A", "state": "Done"},
        {"project": "A", "state": "Done"},
        {"project": "A", "state": "Done"},
        {"project": "A", "state": "In progress"},
        {"project": "B", "state": "In progress"},
        {"project": "C", "state": "Done"},
    ]
    page = show(qapp, make_page(rows=rows, members=[], agents=[]))
    cards = {card.name.text(): card for card in page.project_cards}
    a = cards["A"]
    assert (a.summary.open, a.summary.done, a.summary.total) == (1, 3, 4)
    assert a.summary.fraction == pytest.approx(0.75)
    assert a.percent.text() == "75%"
    assert a.sub.text() == "1 open · 3 done"
    assert a.meter.fraction() == pytest.approx(0.75)
    assert cards["B"].percent.text() == "0%"
    assert cards["B"].meter.fraction() == 0.0
    assert cards["C"].percent.text() == "100%"
    assert cards["C"].meter.fraction() == 1.0
    page.hide()
    page.deleteLater()


def test_expansion_survives_a_refresh_but_not_a_new_page(qapp):
    rows = project_rows(14)
    page = show(qapp, make_page(rows=rows, members=[], agents=[]))
    page.more_button.click()
    pump(qapp)
    assert len(page.project_cards) == 12

    page.refresh()  # a refresh in the session keeps the expanded board
    pump(qapp)
    assert len(page.project_cards) == 12
    assert page.more_button.text() == "More projects (2)"
    assert not page.less_button.isHidden()

    fresh = show(qapp, make_page(rows=rows, members=[], agents=[]))
    assert len(fresh.project_cards) == 6  # nothing was persisted across pages
    assert fresh.more_button.text() == "More projects (8)"
    page.hide()
    page.deleteLater()
    fresh.hide()
    fresh.deleteLater()


def test_paging_labels_follow_the_language(qapp):
    page = show(qapp, make_page(rows=project_rows(14), members=[], agents=[]))
    page.set_language("hi_en")
    assert page.more_button.text() == page_mod.translate("more_projects", "hi_en").format(count=8)
    page.more_button.click()
    pump(qapp)
    assert page.less_button.text() == page_mod.translate("show_less", "hi_en")
    assert not page.less_button.isHidden()
    assert page.more_button.text() == page_mod.translate("more_projects", "hi_en").format(count=2)
    assert page.more_button.accessibleName() == page_mod.translate("a11y_more", "hi_en")
    page.set_language("en")
    assert page.more_button.text() == "More projects (2)"
    assert page.less_button.text() == "Show less"
    page.hide()
    page.deleteLater()


def test_refresh_button_reads_again(qapp):
    reads = []

    def rows():
        reads.append(1)
        return list(ROWS)

    page = page_mod.build_page(
        QWidget(), rows_provider=rows, members_provider=lambda: [], agents_provider=lambda: []
    )
    page.resize(1100, 760)
    show(qapp, page)
    assert len(reads) == 1  # the first show reads once, after the first paint
    page.refresh_button.click()
    assert len(reads) == 2
    assert re.fullmatch(r"● UPDATED \d{2}:\d{2}", page.updated.text())
    assert page.snapshot().errors == {}
    page.hide()
    page.deleteLater()


def test_refresh_guard_blocks_a_nested_call(qapp):
    page = make_page()
    show(qapp, page)
    calls = []

    def nested():
        calls.append(1)
        page.refresh()  # we are inside refresh: this must be a no-op
        return list(ROWS)

    page.set_rows_provider(nested)
    page.refresh()
    assert len(calls) == 1
    assert page.projects_count.text() == "3 projects"
    page.hide()
    page.deleteLater()


def test_language_switch_rerenders_without_reading_providers(qapp):
    reads = {"rows": 0, "members": 0, "agents": 0}

    def counted(name, payload):
        def read():
            reads[name] += 1
            return list(payload)

        return read

    page = page_mod.build_page(
        QWidget(),
        rows_provider=counted("rows", ROWS),
        members_provider=counted("members", MEMBERS),
        agents_provider=counted("agents", AGENTS),
    )
    page.resize(1100, 760)
    show(qapp, page)
    before = dict(reads)

    page.set_language("hi_en")
    assert reads == before  # a language switch never re-reads a provider
    assert page.brand.text() == page_mod.translate("title", "hi_en")
    assert page.projects_kicker.text() == page_mod.translate("projects", "hi_en")
    assert page.refresh_button.text() == page_mod.translate("refresh", "hi_en")
    assert page.project_cards[0].name.text() == "AI-Jarvis"  # data stays data
    assert page.project_cards[0].sub.text() == page_mod.translate(
        "open_done", "hi_en"
    ).format(open=2, done=1)
    assert page.project_cards[0].chips[0].text() == page_mod.translate(
        "chip_blocked", "hi_en"
    ).format(count=1)
    assert page.roster_rows[0].state.text() == page_mod.translate("state_working", "hi_en")
    assert page.agents_kicker.text() == page_mod.translate("agents", "hi_en")

    page.set_language("en")
    assert page.brand.text() == page_mod.translate("title", "en")
    assert page.project_cards[0].chips[0].text() == "BLOCKED 1"
    page.hide()
    page.deleteLater()


def test_language_survives_a_window_switch_on_show(qapp):
    window = QWidget()
    window.language = "en"
    page = make_page(window=window)
    page.set_language("en")
    window.language = "hi_en"
    show(qapp, page)
    assert page.language == "hi_en"
    assert page.brand.text() == page_mod.translate("title", "hi_en")
    page.set_language("klingon")  # unsupported: English, never the key itself
    assert page.language == "en"
    page.hide()
    page.deleteLater()


def test_the_window_language_switch_rerenders_in_place(qapp):
    class FakeWindow(QWidget):
        def __init__(self):
            super().__init__()
            self.language = "en"
            self.binds = []

        def _bind(self, widget, key, prop="text"):
            self.binds.append((widget, key, prop))

    window = FakeWindow()
    page = make_page(window=window)
    assert len(window.binds) == 1  # the page joined the window's switch
    bound, key, _prop = window.binds[0]
    assert key == page_mod.PAGE_KEY
    show(qapp, page)
    window.language = "hi_en"
    bound.setText("ignored")  # what the window does for every bound object
    assert page.language == "hi_en"
    assert page.brand.text() == page_mod.translate("title", "hi_en")
    assert page.roster_rows[0].state.text() == page_mod.translate("state_working", "hi_en")
    page.hide()
    page.deleteLater()


def test_empty_states_follow_the_language(qapp):
    page = show(qapp, make_page(rows=[], members=[], agents=[]))
    page.set_language("hi_en")
    assert page.projects_note.text() == page_mod.translate("projects_empty", "hi_en")
    assert page.agents_note.text() == page_mod.translate("agents_empty", "hi_en")
    assert page.activity_note.text() == page_mod.translate("activity_empty", "hi_en")
    page.hide()
    page.deleteLater()


def test_accessibility_names_are_set_and_follow_the_language(qapp):
    page = show(qapp, make_page())
    assert a11y.apply_names(page) == []
    assert page.accessibleName() == page_mod.translate("a11y_page", "en")
    assert page.refresh_button.accessibleName() == page_mod.translate("a11y_refresh", "en")
    assert page.refresh_button.toolTip() == page_mod.translate("a11y_refresh_desc", "en")
    assert page.projects_card.accessibleName() == page_mod.translate("a11y_projects", "en")
    assert page.more_button.accessibleName() == page_mod.translate("a11y_more", "en")
    assert page.less_button.accessibleName() == page_mod.translate("a11y_less", "en")
    assert page.roster_card.accessibleName() == page_mod.translate("a11y_team", "en")
    assert page.agents_card.accessibleName() == page_mod.translate("a11y_agents", "en")
    assert page.activity_card.accessibleName() == page_mod.translate("a11y_activity", "en")
    assert page.updated.accessibleName() == page_mod.translate("a11y_updated", "en")

    page.set_language("hi_en")
    assert a11y.apply_names(page) == []
    assert page.refresh_button.accessibleName() == page_mod.translate("a11y_refresh", "hi_en")
    assert page.projects_card.accessibleName() == page_mod.translate("a11y_projects", "hi_en")
    page.hide()
    page.deleteLater()


def test_both_languages_define_every_page_key():
    assert set(page_mod.TEXT["en"]) == set(page_mod.TEXT["hi_en"])
    for code in ("en", "hi_en"):
        for key in page_mod.TEXT[code]:
            assert page_mod.translate(key, code) != key, (code, key)


def test_no_colour_literals_and_the_sheet_is_role_built(qapp):
    offenders = [
        f"hud_projects_team.py:{number}: {line.strip()}"
        for number, line in enumerate((UI / "hud_projects_team.py").read_text().splitlines(), 1)
        if HEX.search(line)
    ]
    assert offenders == []
    assert "page_qss" in (UI / "hud_projects_team.py").read_text()
    for mode in ("dark", "light"):
        sheet = page_mod.page_qss(mode)
        assert design.HUD_THEMES[mode]["cyan"] in sheet
        assert hud.qss_colour("line", mode) in sheet
        assert sheet.count("{") == sheet.count("}")
        assert not re.search(r"\{[A-Z_]+\}", sheet)
        assert min(int(px) for px in re.findall(r"font-size:\s*(\d+)px", sheet)) >= 12


class _Host(QWidget):
    """A window stub with the resolved theme name ``desktop_qt`` keeps."""

    def __init__(self, theme: str):
        super().__init__()
        self._theme_name = theme


def test_page_paints_and_styles_from_its_own_theme(qapp):
    previous = design.active_theme()
    try:
        design.set_active("dark")
        page = show(qapp, make_page())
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
        assert not getattr(page, "_paint_errors", set())
        page.hide()
        page.deleteLater()
    finally:
        design.set_active(previous)


def test_show_follows_the_window_theme_switch(qapp):
    previous = design.active_theme()
    host = _Host("dark")
    try:
        design.set_active("dark")
        page = page_mod.build_page(
            host,
            rows_provider=lambda: [],
            members_provider=lambda: [],
            agents_provider=lambda: [],
        )
        page.resize(1100, 760)
        show(qapp, page)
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


def test_injected_providers_never_touch_the_hub(qapp, monkeypatch):
    calls = []

    def tripwire(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("the real hub was called")

    monkeypatch.setattr(team_bridge, "TeamBridge", tripwire)
    monkeypatch.setattr(subprocess, "run", tripwire)
    monkeypatch.setattr(subprocess, "Popen", tripwire)

    page = show(qapp, make_page())
    page.refresh()
    assert calls == []
    assert page.project_cards and page.roster_rows and page.agent_rows
    page.hide()
    page.deleteLater()


def test_default_providers_are_empty_without_a_hub(qapp, monkeypatch, tmp_path):
    class FakeBridge:
        calls = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.hub_path = tmp_path

        def rows(self, include_closed=False):
            FakeBridge.calls.append((include_closed, self.kwargs))
            return list(ROWS)

    monkeypatch.setattr(team_bridge, "TeamBridge", FakeBridge)
    page = page_mod.build_page(
        QWidget(), members_provider=lambda: [], agents_provider=lambda: []
    )
    page.resize(1100, 760)
    show(qapp, page)
    assert [card.name.text() for card in page.project_cards][0] == "AI-Jarvis"
    assert FakeBridge.calls == [(True, {"timeout_s": page_mod.HUB_TIMEOUT_S})]
    page.hide()
    page.deleteLater()

    class BrokenBridge:
        def __init__(self, **kwargs):
            self.hub_path = tmp_path

        def rows(self, include_closed=False):
            raise team_bridge.TeamBridgeError("I could not find the team hub")

    monkeypatch.setattr(team_bridge, "TeamBridge", BrokenBridge)
    page = page_mod.build_page(
        QWidget(), members_provider=lambda: [], agents_provider=lambda: []
    )
    page.resize(1100, 760)
    show(qapp, page)
    assert page.projects_note.text() == "No ledger rows yet."  # no hub is not an error
    assert page.project_cards == []
    page.hide()
    page.deleteLater()

    class MissingCheckout:
        def __init__(self, **kwargs):
            self.hub_path = tmp_path / "not-a-checkout"

        def rows(self, include_closed=False):
            raise AssertionError("the CLI was spawned without a checkout")

    monkeypatch.setattr(team_bridge, "TeamBridge", MissingCheckout)
    page = page_mod.build_page(
        QWidget(), members_provider=lambda: [], agents_provider=lambda: []
    )
    page.resize(1100, 760)
    show(qapp, page)
    assert page.projects_note.text() == "No ledger rows yet."
    page.hide()
    page.deleteLater()


def test_collections_are_capped(qapp):
    many = [
        {"row": index, "project": f"P{index % 50:02d}", "state": "In progress",
         "task": f"task {index}", "owner": "mira", "updated": f"2026-12-19 10:{index % 60:02d}"}
        for index in range(5000)
    ]
    page = page_mod.build_page(
        QWidget(),
        rows_provider=lambda: many,
        members_provider=lambda: [{"name": f"M{index}"} for index in range(60)],
        agents_provider=lambda: [{"name": f"A{index}"} for index in range(40)],
    )
    page.resize(1100, 760)
    started = time.monotonic()
    show(qapp, page)
    elapsed = time.monotonic() - started
    assert elapsed < 2.0, f"a capped refresh took {elapsed:.2f}s"
    assert len(page.project_cards) == page_mod.MAX_PROJECTS
    assert len(page.snapshot().projects) == 50  # ranked in full, drawn by page
    assert page.more_button.text() == "More projects (44)"
    assert not page.more_button.isHidden()
    assert len(page.roster_rows) == page_mod.MAX_MEMBERS
    assert len(page.agent_rows) == page_mod.MAX_AGENTS
    assert len(page.activity_rows) == page_mod.ACTIVITY_LIMIT
    assert len(page.snapshot().activity) == page_mod.ACTIVITY_LIMIT
    page.hide()
    page.deleteLater()


def test_refresh_timer_never_runs_hidden(qapp):
    page = show(qapp, make_page())
    assert page._refresh_timer.interval() == page_mod.REFRESH_MS
    assert page._refresh_timer.isActive()
    page.hide()
    pump(qapp)
    assert not page._refresh_timer.isActive()
    page.deleteLater()


def test_registry_mounts_the_lane():
    assert page_mod.PAGE_KEY == "hud-projects"
    assert page_mod.NAV_LABEL == "Projects"
    assert page_mod.NAV_SUBTITLE
    found = {extension.key: extension for extension in desktop_qt.hud_extensions()}
    assert "hud-projects" in found
    extension = found["hud-projects"]
    assert (extension.label, extension.subtitle) == (
        page_mod.NAV_LABEL,
        page_mod.NAV_SUBTITLE,
    )
    built = extension.builder(QWidget())
    assert isinstance(built, page_mod.HudProjectsTeamPage)
    built.deleteLater()


# -- search (row 2504) -------------------------------------------------------


def search_for(page, text):
    """Type into the shared field and deliver the query at once (no debounce wait)."""
    page.search.set_text(text, notify=True)
    return page


def test_search_narrows_cards_by_name_owner_and_chip(qapp):
    page = show(qapp, make_page())

    search_for(page, "chatbot")
    assert [card.name.text() for card in page.project_cards] == ["Embed Chatbot"]
    assert page.search_note.isHidden()

    search_for(page, "mira")  # owner
    assert [card.name.text() for card in page.project_cards] == ["Embed Chatbot", "General"]

    search_for(page, "blocked")  # a chip on the AI-Jarvis card
    assert [card.name.text() for card in page.project_cards] == ["AI-Jarvis"]

    search_for(page, "")  # clearing restores the ranked board
    assert [card.name.text() for card in page.project_cards] == [
        "AI-Jarvis", "Embed Chatbot", "General",
    ]
    assert page.search_note.isHidden()
    page.hide()
    page.deleteLater()


def test_search_shows_every_match_and_hides_the_paging_controls(qapp):
    page = show(qapp, make_page(rows=project_rows(9), members=[], agents=[]))
    assert len(page.project_cards) == page_mod.MAX_PROJECTS
    assert page.more_button.text() == "More projects (3)"

    search_for(page, "P0")  # every project matches; the six-card cap must not
    assert len(page.project_cards) == 9
    assert [card.name.text() for card in page.project_cards] == [
        card.name for card in page_mod.group_projects(project_rows(9))
    ]
    assert page.more_button.isHidden()
    assert page.less_button.isHidden()

    search_for(page, "")
    assert len(page.project_cards) == page_mod.MAX_PROJECTS
    assert page.more_button.text() == "More projects (3)"
    assert not page.more_button.isHidden()
    page.hide()
    page.deleteLater()


def test_clearing_a_search_restores_the_expanded_board(qapp):
    page = show(qapp, make_page(rows=project_rows(14), members=[], agents=[]))
    page.more_button.click()
    pump(qapp)
    assert len(page.project_cards) == 12

    search_for(page, "P")  # every project matches; the six-card cap must not
    assert len(page.project_cards) == 14  # all matches, still ignoring the cap
    assert page.more_button.isHidden() and page.less_button.isHidden()

    search_for(page, "")
    assert len(page.project_cards) == 12  # the in-memory expansion is untouched
    assert page.more_button.text() == "More projects (2)"
    assert not page.less_button.isHidden()
    page.hide()
    page.deleteLater()


def test_no_match_shows_one_plain_line_and_clearing_restores(qapp):
    page = show(qapp, make_page())

    search_for(page, "zzzz")
    assert page.project_cards == []
    assert page.search_note.text() == "No matches for zzzz."
    assert not page.search_note.isHidden()
    assert page.projects_note.isHidden()  # not the data-empty line
    assert page.projects_count.text() == "3 projects"

    search_for(page, "")
    assert len(page.project_cards) == 3
    assert page.search_note.isHidden()
    page.hide()
    page.deleteLater()


def test_search_never_reads_a_provider(qapp):
    reads = []

    def rows():
        reads.append(1)
        return list(ROWS)

    page = page_mod.build_page(
        QWidget(), rows_provider=rows, members_provider=lambda: [], agents_provider=lambda: []
    )
    page.resize(1100, 760)
    show(qapp, page)
    assert len(reads) == 1

    search_for(page, "jarvis")
    search_for(page, "mira")
    search_for(page, "")
    assert len(reads) == 1  # filtering re-renders the last snapshot only
    page.hide()
    page.deleteLater()


def test_search_matches_hinglish_and_devanagari(qapp):
    rows = [
        {"project": "Yaar dost kahan", "state": "In progress", "owner": "arjun",
         "updated": "2026-12-19 10:00"},
        {"project": "\u0915\u0939\u093e\u0901 \u0939\u0948 \u0921\u0947\u092e\u094b",
         "state": "In progress", "owner": "mira", "updated": "2026-12-19 10:01"},
    ]
    page = show(qapp, make_page(rows=rows, members=[], agents=[]))

    search_for(page, "dost")
    assert [card.name.text() for card in page.project_cards] == ["Yaar dost kahan"]

    search_for(page, "\u0915\u0939\u093e\u0901")
    assert [card.name.text() for card in page.project_cards] == [
        "\u0915\u0939\u093e\u0901 \u0939\u0948 \u0921\u0947\u092e\u094b"
    ]
    page.hide()
    page.deleteLater()


def test_search_field_is_named_for_a_screen_reader(qapp):
    page = show(qapp, make_page())
    assert page.search.edit.placeholderText() == "Search projects\u2026"
    assert page.search.accessibleName() == "Search projects"
    assert page.search.edit.accessibleName() == "Search projects"
    assert "Clear Search projects" == page.search.clear_button.accessibleName()
    assert a11y.apply_names(page) == []
    page.hide()
    page.deleteLater()
