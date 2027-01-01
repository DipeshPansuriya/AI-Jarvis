"""HUD calendar page (row 2495): day timeline, past/upcoming, chips, i18n, a11y.

Headless checks over injected event dicts only - no EventKit, no network and no
clock reads: the page gets a fixed ``now`` and a fixed provider, and the local
zone is pinned the way ``test_calendar_timeline`` does it so every formatted
time is deterministic on any machine.
"""

import os
import re
import time as time_module
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("JARVIS_NO_QSETTINGS", "1")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QWidget  # noqa: E402

from jarvis import i18n  # noqa: E402
from jarvis.calendar import CalendarEvent  # noqa: E402
from jarvis.ui import a11y, design, hud_calendar  # noqa: E402
from qt_support import corner_lightness  # noqa: E402
from test_desktop_qt import qapp, pump  # noqa: E402,F401

UI = Path(__file__).resolve().parents[1] / "src" / "jarvis" / "ui"
HEX = re.compile(r"#[0-9a-fA-F]{3,8}\b")

KOLKATA = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 12, 16, 12, 0, tzinfo=KOLKATA)  # Wednesday noon


@pytest.fixture(autouse=True)
def _kolkata_local(monkeypatch):
    """Pin the process-local zone so local-time display assertions hold anywhere."""
    previous = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "Asia/Kolkata")
    time_module.tzset()
    yield
    if previous is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = previous
    time_module.tzset()


@pytest.fixture(autouse=True)
def _temp_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))


def iso(day: int, hour: int, minute: int = 0) -> str:
    return datetime(2026, 12, day, hour, minute, tzinfo=KOLKATA).isoformat()


def ev(event_id, title, start, end, *, all_day=False, location="", notes=""):
    return CalendarEvent(
        id=event_id,
        title=title,
        start=datetime.fromisoformat(start),
        end=datetime.fromisoformat(end),
        location=location,
        notes=notes,
        all_day=all_day,
        tz="Asia/Kolkata",
    )


#: past, two overlapping events today, one afternoon event, tomorrow's dentist
#: (with notes) and one event beyond the upcoming window.
EVENTS = [
    {"id": "kickoff", "title": "Kickoff", "start": iso(14, 9), "end": iso(14, 10)},
    {"id": "standup", "title": "Standup", "start": iso(16, 9), "end": iso(16, 10), "location": "Room 2"},
    {"id": "review", "title": "Design review", "start": iso(16, 9, 30), "end": iso(16, 10, 30)},
    {"id": "one", "title": "1:1", "start": iso(16, 14), "end": iso(16, 15)},
    {"id": "dentist", "title": "Dentist", "start": iso(17, 10), "end": iso(17, 11), "notes": "Bring card"},
    {"id": "far", "title": "Far future", "start": iso(30, 10), "end": iso(30, 11)},
]


def make_page(provider, language="en", now=NOW):
    page = hud_calendar.build_page(QWidget(), provider=provider, now=lambda: now, language=language)
    page.resize(1120, 720)
    return page


def wait_for(page, app, predicate, timeout_s=4.0):
    page.show()
    assert pump(app, predicate, timeout_s=timeout_s)
    return page


def blocks_by_title(page) -> dict:
    return {block["title"]: block for block in page.timeline.blocks}


def _lists_ready(page) -> bool:
    return page.past_list.count() == 1 and page.upcoming_list.count() == 1


# -- palette -----------------------------------------------------------------


def test_no_colour_literal_in_the_page():
    offenders = [
        f"{number}: {line.strip()}"
        for number, line in enumerate((UI / "hud_calendar.py").read_text().splitlines(), 1)
        if HEX.search(line)
    ]
    assert offenders == []


class _Host(QWidget):
    """A window stub with the resolved theme name ``desktop_qt`` keeps."""

    def __init__(self, theme: str):
        super().__init__()
        self._theme_name = theme


def test_page_paints_and_styles_from_its_own_theme(qapp):
    previous = design.active_theme()
    try:
        design.set_active("dark")
        page = make_page(lambda: [])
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


def test_show_follows_the_window_theme_switch(qapp):
    previous = design.active_theme()
    host = _Host("dark")
    try:
        design.set_active("dark")
        page = hud_calendar.build_page(host, provider=lambda: [], now=lambda: NOW)
        page.resize(1120, 720)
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


# -- parsing -----------------------------------------------------------------


def test_events_from_dicts_skips_bad_rows_and_reads_flags():
    raw = [
        {"id": "a", "title": "A", "start": "2026-12-16T09:00:00", "end": "2026-12-16T10:00:00",
         "all_day": "false"},
        {"id": "b", "title": "B", "start": "not a time"},
        {"id": "c", "title": "C", "start": "2026-12-16T11:00:00", "all_day": 1},
        "junk",
    ]
    events, skipped = hud_calendar.events_from_dicts(raw)
    assert skipped == 2
    assert [event.id for event in events] == ["a", "c"]
    assert events[0].all_day is False
    assert events[1].all_day is True
    # a missing end gets thirty minutes
    assert events[1].end - events[1].start == timedelta(minutes=30)
    # a naive start is read as local time, never left naive
    assert events[0].start.utcoffset() == timedelta(hours=5, minutes=30)


def test_day_blocks_clip_to_the_hour_window():
    events = [
        ev("early", "Early", iso(16, 7), iso(16, 8, 30)),
        ev("late", "Late", iso(16, 20, 30), iso(16, 22)),
        ev("zero", "Zero", iso(16, 12), iso(16, 12)),
        ev("all-day", "Offsite", iso(16, 0), iso(17, 0), all_day=True),
    ]
    blocks = hud_calendar.day_blocks(events, hud_calendar.day_start(NOW))
    assert [(block["title"], block["row"], block["span"]) for block in blocks] == [
        ("Early", 0, 1),
        ("Late", 12, 1),
    ]


def test_past_and_upcoming_windows_are_seven_days():
    events = [
        ev("old", "Old", iso(8, 9), iso(8, 10)),  # 8 days back - outside
        ev("past", "Past", iso(14, 9), iso(14, 10)),
        ev("today", "Today", iso(16, 9), iso(16, 10)),
        ev("tomorrow", "Tomorrow", iso(17, 9), iso(17, 10)),
        ev("edge", "Edge", iso(24, 9), iso(24, 10)),  # 8 days after tomorrow - outside
    ]
    start = hud_calendar.day_start(NOW)
    assert [event.id for event in hud_calendar.past_events(events, start)] == ["past"]
    assert [event.id for event in hud_calendar.upcoming_events(events, start)] == ["tomorrow"]


# -- the page ----------------------------------------------------------------


def test_blocks_sit_on_the_hour_grid(qapp):
    page = make_page(lambda: EVENTS)
    wait_for(page, qapp, lambda: bool(page.timeline.blocks))

    try:
        assert [label.text() for label in page.timeline.hour_labels] == [
            f"{hour:02d}:00" for hour in range(8, 21)
        ]
        blocks = blocks_by_title(page)
        assert set(blocks) == {"Standup", "Design review", "1:1"}
        assert (blocks["Standup"]["row"], blocks["Standup"]["span"]) == (1, 1)
        assert (blocks["Design review"]["row"], blocks["Design review"]["span"]) == (1, 2)
        assert (blocks["1:1"]["row"], blocks["1:1"]["span"]) == (6, 1)
        # overlapping events are side by side, not on top of each other
        assert blocks["Standup"]["lane"] != blocks["Design review"]["lane"]
        # blocks are real widgets with text and an accessible name
        widget = page.timeline.widget_for("standup")
        assert widget is not None and "Standup" in widget.accessibleName()
        labels = [child.text() for child in widget.findChildren(type(page.updated))]
        assert "Standup" in labels and "09:00–10:00 · Room 2" in labels
        assert page.empty_label.isVisible() is False
        assert page.timeline.isVisible() is True
    finally:
        page.hide()
        page.deleteLater()


def test_past_upcoming_and_prep_lists(qapp):
    page = make_page(lambda: EVENTS)
    wait_for(page, qapp, lambda: _lists_ready(page))

    try:
        assert "Kickoff" in page.past_list.item(0).text()
        assert "Dentist" in page.upcoming_list.item(0).text()
        assert "Thu 17 Dec" in page.upcoming_list.item(0).text()
        assert all("Far future" not in page.upcoming_list.item(i).text()
                   for i in range(page.upcoming_list.count()))
        assert page.past_count.text() == "1" and page.upcoming_count.text() == "1"
        assert page.prep_list.count() == 1
        assert "Dentist" in page.prep_list.item(0).text()
        assert "Bring card" in page.prep_list.item(0).toolTip()
        assert page.past_empty.isVisible() is False
    finally:
        page.hide()
        page.deleteLater()


def test_conflicts_become_chips(qapp):
    page = make_page(lambda: EVENTS)
    wait_for(page, qapp, lambda: bool(page.conflict_chips))

    try:
        assert len(page.conflict_chips) == 1
        text = page.conflict_chips[0].text()
        assert "Standup" in text and "Design review" in text and "30 min" in text
        assert page.conflict_empty.isVisible() is False
    finally:
        page.hide()
        page.deleteLater()


def test_free_blocks_become_chips(qapp):
    page = make_page(lambda: EVENTS)
    wait_for(page, qapp, lambda: page.updated.text() == i18n.t("hudcal.updated", "en"))

    try:
        texts = [chip.text() for chip in page.free_chips]
        assert texts[0] == "10:30–14:00 · 210 min free"
        assert "15:00–18:00 · 180 min free" in texts
        assert page.free_empty.isVisible() is False
    finally:
        page.hide()
        page.deleteLater()


def test_empty_day_shows_the_empty_state(qapp):
    page = make_page(lambda: [])
    page.show()
    assert pump(qapp, lambda: page.updated.text() == i18n.t("hudcal.updated", "en"), timeout_s=4.0)

    try:
        assert page.empty_label.text() == "No events today"
        assert page.timeline.isVisible() is False
        assert page.timeline.blocks == []
        assert page.past_list.isVisible() is False and page.past_empty.isVisible() is True
        assert page.upcoming_list.isVisible() is False and page.upcoming_empty.isVisible() is True
        assert page.updated.text() == i18n.t("hudcal.updated", "en")
    finally:
        page.hide()
        page.deleteLater()


def test_all_day_events_are_chips_not_blocks(qapp):
    events = [{"id": "offsite", "title": "Offsite", "start": iso(16, 0), "end": iso(17, 0),
               "all_day": True}]
    page = make_page(lambda: events)
    wait_for(page, qapp, lambda: bool(page.all_day_chips))

    try:
        assert page.all_day_row.isVisible() is True
        assert [chip.text() for chip in page.all_day_chips] == ["Offsite"]
        assert page.timeline.blocks == []
        # the day is spoken for, so there is no free block to show
        assert page.free_chips == []
        assert page.free_empty.isVisible() is True
        assert "30 min" in page.free_empty.text()
    finally:
        page.hide()
        page.deleteLater()


def test_a_raising_provider_is_a_plain_line(qapp):
    def boom():
        raise RuntimeError("calendar exploded")

    page = make_page(boom)
    page.show()
    assert pump(qapp, lambda: page.error_label.isVisible(), timeout_s=4.0)
    try:
        text = page.error_label.text()
        assert text.startswith("Calendar unavailable: RuntimeError: calendar exploded")
        assert "Traceback" not in text
        assert page.updated.text() == hud_calendar.DASH
        assert page.empty_label.isVisible() is True
    finally:
        page.hide()
        page.deleteLater()


def test_refresh_reads_the_provider_again(qapp):
    calls = []

    def provider():
        calls.append(1)
        return EVENTS

    page = make_page(provider)
    page.show()
    assert pump(qapp, lambda: bool(calls), timeout_s=4.0)
    assert pump(qapp, lambda: bool(page.timeline.blocks), timeout_s=4.0)
    page.refresh()
    assert pump(qapp, lambda: len(calls) >= 2, timeout_s=4.0)
    page.hide()
    page.deleteLater()


def test_no_provider_renders_the_empty_state(qapp):
    page = make_page(None)
    page.show()
    pump(qapp)
    try:
        assert page.provider() is None
        assert page.empty_label.isVisible() is True
        assert page.updated.text() == hud_calendar.DASH
        assert page.today_count.text() == hud_calendar.DASH
    finally:
        page.hide()
        page.deleteLater()


# -- language and accessibility ----------------------------------------------


def test_hi_en_retitles_every_heading(qapp):
    page = make_page(lambda: EVENTS, language="hi_en")
    wait_for(page, qapp, lambda: bool(page.timeline.blocks))
    try:
        assert page.brand.text() == i18n.t("hudcal.title", "hi_en")
        assert page.past_kicker.text() == i18n.t("hudcal.past", "hi_en")
        assert page.empty_label.text() == i18n.t("hudcal.empty_today", "hi_en")
        assert page.timeline.accessibleName() == i18n.t("hudcal.name.timeline", "hi_en")
        assert page.refresh_button.text() == i18n.t("hudcal.refresh", "hi_en")
        assert page.past_list.accessibleName() == i18n.t("hudcal.name.past", "hi_en")
        page.set_language("en")
        assert page.brand.text() == "CALENDAR"
        assert page.past_kicker.text() == "PAST · LAST 7 DAYS"
        assert page.empty_label.text() == "No events today"
    finally:
        page.hide()
        page.deleteLater()


def test_every_control_has_an_accessible_name(qapp):
    page = make_page(lambda: EVENTS)
    wait_for(page, qapp, lambda: bool(page.timeline.blocks))
    try:
        assert a11y.apply_names(page) == []
        assert page.accessibleName() == i18n.t("hudcal.name.page", "en")
        assert page.timeline.accessibleName() == i18n.t("hudcal.name.timeline", "en")
        assert page.refresh_button.accessibleName() == i18n.t("hudcal.name.refresh", "en")
        assert page.past_list.accessibleName() == i18n.t("hudcal.name.past", "en")
        assert page.upcoming_list.accessibleName() == i18n.t("hudcal.name.upcoming", "en")
        assert page.prep_list.accessibleName() == i18n.t("hudcal.name.prep", "en")
    finally:
        page.hide()
        page.deleteLater()


def test_the_page_has_no_timers_running_when_hidden(qapp):
    page = make_page(lambda: EVENTS)
    wait_for(page, qapp, lambda: bool(page.timeline.blocks))
    assert page._refresh_timer.isActive()
    page.hide()
    pump(qapp)
    assert not page._refresh_timer.isActive()
    page.deleteLater()


# -- search (row 2504) -------------------------------------------------------


def search_for(page, text):
    """Type into the shared field and deliver the query at once (no debounce wait)."""
    page.search.set_text(text, notify=True)
    return page


def test_search_filters_today_blocks_past_and_upcoming(qapp):
    page = make_page(lambda: EVENTS)
    wait_for(page, qapp, lambda: bool(page.timeline.blocks))

    try:
        search_for(page, "standup")
        assert [block["title"] for block in page.timeline.blocks] == ["Standup"]
        assert page.past_list.count() == 0 and page.upcoming_list.count() == 0
        assert page.search_note.isHidden()

        search_for(page, "kickoff")  # a past event
        assert page.timeline.blocks == []
        assert page.past_list.count() == 1 and "Kickoff" in page.past_list.item(0).text()
        assert page.upcoming_list.count() == 0

        search_for(page, "dentist")  # an upcoming event
        assert page.upcoming_list.count() == 1
        assert "Dentist" in page.upcoming_list.item(0).text()
        assert page.timeline.blocks == [] and page.past_list.count() == 0

        search_for(page, "")  # clearing restores the whole day and both lists
        assert len(page.timeline.blocks) == 3
        assert page.past_list.count() == 1 and page.upcoming_list.count() == 1
        assert page.search_note.isHidden()
    finally:
        page.hide()
        page.deleteLater()


def test_no_match_shows_one_plain_line_and_clearing_restores(qapp):
    page = make_page(lambda: EVENTS)
    wait_for(page, qapp, lambda: bool(page.timeline.blocks))

    try:
        search_for(page, "zzzz")
        assert page.timeline.blocks == []
        assert page.past_list.count() == 0 and page.upcoming_list.count() == 0
        assert page.search_note.text() == "No matches for zzzz."
        assert not page.search_note.isHidden()
        # The day is not empty; the "No events today" line would be a lie.
        assert page.empty_label.isHidden()
        assert page.past_empty.isHidden() and page.upcoming_empty.isHidden()

        search_for(page, "")
        assert len(page.timeline.blocks) == 3
        assert page.search_note.isHidden()
    finally:
        page.hide()
        page.deleteLater()


def test_search_never_reads_the_provider(qapp):
    calls = []

    def provider():
        calls.append(1)
        return EVENTS

    page = make_page(provider)
    wait_for(page, qapp, lambda: bool(page.timeline.blocks))
    before = len(calls)
    try:
        search_for(page, "standup")
        search_for(page, "zzzz")
        search_for(page, "")
        assert len(calls) == before  # filtering only re-renders the last snapshot
    finally:
        page.hide()
        page.deleteLater()


def test_search_matches_hinglish_and_devanagari(qapp):
    events = [
        {"id": "hinglish", "title": "Yaar dost kahan hai", "start": iso(16, 11),
         "end": iso(16, 12)},
        {"id": "devanagari", "title": "\u0915\u0939\u093e\u0901 \u0939\u0948",
         "start": iso(16, 13), "end": iso(16, 14)},
    ]
    page = make_page(lambda: events)
    wait_for(page, qapp, lambda: len(page.timeline.blocks) == 2)

    try:
        search_for(page, "dost")
        assert [block["title"] for block in page.timeline.blocks] == ["Yaar dost kahan hai"]

        search_for(page, "\u0915\u0939\u093e\u0901")
        assert [block["title"] for block in page.timeline.blocks] == ["\u0915\u0939\u093e\u0901 \u0939\u0948"]
    finally:
        page.hide()
        page.deleteLater()


def test_search_field_is_named_for_a_screen_reader(qapp):
    page = make_page(lambda: EVENTS)
    wait_for(page, qapp, lambda: bool(page.timeline.blocks))
    try:
        assert page.search.edit.placeholderText() == "Search events\u2026"
        assert page.search.accessibleName() == "Search events"
        assert page.search.edit.accessibleName() == "Search events"
        assert "Clear Search events" == page.search.clear_button.accessibleName()
        assert a11y.apply_names(page) == []
    finally:
        page.hide()
        page.deleteLater()
