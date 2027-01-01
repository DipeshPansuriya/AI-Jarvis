"""Timeline views over calendar events (row 2489).

Fixture events span several days around a fixed Wednesday noon so every
bucket, boundary, cap and gap is deterministic. No EventKit, no network: the
module only reads the dataclasses it is handed.
"""

import importlib
import os
import socket
import time as time_module
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from jarvis import calendar_timeline
from jarvis.calendar import CalendarEvent
from jarvis.calendar_timeline import (
    BUCKET_CAP,
    BUCKET_ORDER,
    PREP_CAP,
    TimelineItem,
    buckets,
    by_day,
    conflicts,
    free_blocks,
    prep,
)

KOLKATA = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 12, 16, 12, 0, tzinfo=KOLKATA)  # Wednesday, week ends Mon 21st 00:00


@pytest.fixture(autouse=True)
def _kolkata_local(monkeypatch):
    """Pin the process-local zone so "local time" assertions hold anywhere."""
    previous = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "Asia/Kolkata")
    time_module.tzset()
    yield
    if previous is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = previous
    time_module.tzset()


def ev(
    event_id, title, start, minutes=60, *, all_day=False, location="", notes="", calendar="Work"
):
    return CalendarEvent(
        id=event_id,
        title=title,
        start=start,
        end=start + timedelta(minutes=minutes),
        calendar=calendar,
        location=location,
        notes=notes,
        all_day=all_day,
        tz=getattr(start.tzinfo, "key", "local"),
    )


def at(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute, tzinfo=KOLKATA)


@pytest.fixture()
def week_events():
    """Eleven events: past, today (incl. overnight + all-day), rest of week, later."""
    return [
        ev("far-past", "Kickoff", at(1, 9)),
        ev("mon", "Standup", at(14, 9)),
        ev("today-am", "Retro", at(16, 9)),
        ev("overnight", "Release window", at(15, 22), 15 * 60),
        ev("all-day", "Offsite", at(16, 0), 24 * 60, all_day=True),
        ev("pm", "Design review", at(16, 14), location="Studio"),
        ev("tomorrow", "Dentist", at(17, 10), notes="Bring insurance card"),
        ev("fri", "Sprint demo", at(18, 11)),
        ev("sun", "Family dinner", at(20, 18)),
        ev("next-mon", "Planning", at(21, 9)),
        ev("dec28", "Quarter close", at(28, 9)),
    ]


def ids(items):
    return [item.id for item in items]


# ---------- TimelineItem ----------


def test_timeline_item_flattens_event_and_converts_zone():
    event = CalendarEvent(
        id="e1",
        title="Standup",
        start=datetime(2026, 12, 16, 10, 0, tzinfo=UTC),
        end=datetime(2026, 12, 16, 10, 30, tzinfo=UTC),
        calendar="Work",
        location="Google Meet",
        notes="keep short",
        tz="UTC",
    )
    item = TimelineItem.from_event(event, KOLKATA)
    assert (item.id, item.title, item.calendar, item.location) == (
        "e1",
        "Standup",
        "Work",
        "Google Meet",
    )
    assert item.all_day is False
    assert item.start.hour == 15 and item.start.minute == 30
    assert item.duration_minutes == 30
    assert item.to_dict()["start"] == "2026-12-16T15:30:00+05:30"
    assert "notes" not in item.to_dict()

    raw = TimelineItem.from_event(event)
    assert raw.start == event.start


# ---------- buckets ----------


def test_bucket_keys_and_order(week_events):
    out = buckets(week_events, NOW)
    assert list(out) == list(BUCKET_ORDER) == ["past", "today", "tomorrow", "this_week", "later"]
    assert sum(len(v) for v in out.values()) == len(week_events)


def test_buckets_place_events(week_events):
    out = buckets(week_events, NOW)
    assert ids(out["past"]) == ["far-past", "mon", "today-am"]
    assert ids(out["today"]) == ["overnight", "all-day", "pm"]
    assert ids(out["tomorrow"]) == ["tomorrow"]
    assert ids(out["this_week"]) == ["fri", "sun"]
    assert ids(out["later"]) == ["next-mon", "dec28"]


def test_buckets_boundaries_are_half_open():
    events = [
        ev("ends-now", "Ends at noon", at(16, 11)),
        ev("starts-now", "Starts at noon", at(16, 12), 30),
        ev("midnight-today", "Midnight today", at(16, 0), 13 * 60),
        ev("yesterday-all-day", "Yesterday offsite", at(15, 0), 24 * 60, all_day=True),
        ev("tomorrow-midnight", "Tomorrow midnight", at(17, 0)),
        ev("spans-week-end", "Sunday night deploy", at(20, 23), 120),
        ev("next-week-midnight", "Next Monday", at(21, 0)),
    ]
    out = buckets(events, NOW)
    assert ids(out["past"]) == ["yesterday-all-day", "ends-now"]
    assert ids(out["today"]) == ["midnight-today", "starts-now"]
    assert ids(out["tomorrow"]) == ["tomorrow-midnight"]
    assert ids(out["this_week"]) == ["spans-week-end"]
    assert ids(out["later"]) == ["next-week-midnight"]


def test_buckets_sort_by_start_and_cap_the_tail():
    events = [
        ev(f"cap-{i:03d}", f"Slot {i}", at(16, 0) + timedelta(minutes=i), 1) for i in range(250)
    ]
    out = buckets(list(reversed(events)), NOW.replace(hour=0, minute=0))
    today = out["today"]
    assert len(today) == BUCKET_CAP == 200
    assert ids(today)[:3] == ["cap-000", "cap-001", "cap-002"]
    assert ids(today)[-1] == "cap-199"


def test_buckets_do_not_mutate_input_order(week_events):
    before = [event.id for event in week_events]
    buckets(week_events, NOW)
    assert [event.id for event in week_events] == before


def test_buckets_use_local_timezone(monkeypatch):
    # 23:00 UTC on the 16th is 04:30 IST on the 17th: tomorrow locally, today in UTC.
    late_utc = ev("late-utc", "Late UTC", datetime(2026, 12, 16, 23, 0, tzinfo=UTC), 30)
    early_utc = ev("early-utc", "Early UTC", datetime(2026, 12, 16, 2, 0, tzinfo=UTC), 60)
    assert NOW.astimezone().utcoffset() == timedelta(hours=5, minutes=30)

    local = buckets([late_utc, early_utc], NOW)
    assert ids(local["tomorrow"]) == ["late-utc"]
    assert ids(local["past"]) == ["early-utc"]

    utc = buckets([late_utc, early_utc], NOW, tz=UTC)
    assert ids(utc["today"]) == ["late-utc"]
    assert utc["tomorrow"] == []
    assert ids(utc["past"]) == ["early-utc"]


# ---------- by_day ----------


def test_by_day_orders_days_and_keeps_empty_ones():
    events = [
        ev("d18", "Friday", at(18, 8)),
        ev("d15b", "Tuesday late", at(15, 14)),
        ev("d15a", "Tuesday early", at(15, 9)),
        ev("d17", "Thursday", at(17, 10)),
    ]
    days = by_day(events)
    assert [day for day, _ in days] == [
        date(2026, 12, 15),
        date(2026, 12, 16),
        date(2026, 12, 17),
        date(2026, 12, 18),
    ]
    assert [len(items) for _, items in days] == [2, 0, 1, 1]
    assert ids(days[0][1]) == ["d15a", "d15b"]
    assert ids(days[3][1]) == ["d18"]


def test_by_day_empty_and_multiday_events():
    assert by_day([]) == []

    overnight = ev("overnight", "Release window", at(15, 22), 15 * 60)
    expected = [(date(2026, 12, 15), [TimelineItem.from_event(overnight, KOLKATA)])]
    assert by_day([overnight]) == expected


# ---------- conflicts ----------


def test_conflicts_minutes_math():
    a = ev("a", "A", at(16, 9))
    b = ev("b", "B", at(16, 9, 30))
    assert conflicts([a, b]) == [("a", "b", 30)]

    nested = ev("nested", "Nested", at(16, 9, 30), 30)
    wide = ev("wide", "Wide", at(16, 9), 180)
    assert conflicts([nested, wide]) == [("wide", "nested", 30)]


def test_conflicts_ignore_touching_and_all_day():
    touching = [ev("a", "A", at(16, 9)), ev("b", "B", at(16, 10))]
    assert conflicts(touching) == []

    all_day = ev("off", "Offsite", at(16, 0), 24 * 60, all_day=True)
    meeting = ev("meet", "Review", at(16, 14))
    assert conflicts([all_day, meeting]) == []

    zero = CalendarEvent("zero", "Zero length", at(16, 10), at(16, 10), tz="Asia/Kolkata")
    assert conflicts([zero, ev("long", "Long", at(16, 9), 180)]) == []


def test_conflicts_chain_order_and_flooring():
    a = ev("a", "A", at(16, 9), 90)
    b = ev("b", "B", at(16, 9, 30), 90)
    c = ev("c", "C", at(16, 10, 45))
    assert conflicts([c, b, a]) == [("a", "b", 60), ("b", "c", 15)]

    # 9:45:30 to 10:00 is 14.5 minutes: report whole minutes, floored.
    partial = ev("partial", "Partial", datetime(2026, 12, 16, 9, 45, 30, tzinfo=KOLKATA))
    hour = ev("hour", "Hour", at(16, 9))
    assert conflicts([hour, partial]) == [("hour", "partial", 14)]


# ---------- free_blocks ----------


def hm(value):
    return value.strftime("%H:%M")


def blocks(events, **kwargs):
    day = date(2026, 12, 16)
    gaps = free_blocks(events, day, **kwargs)
    return [(hm(start), hm(end), minutes) for start, end, minutes in gaps]


def test_free_blocks_day_zone_sets_the_window():
    # An aware UTC day means 09:00-18:00 UTC; the 10:00 IST meeting is 04:30 UTC.
    utc_day = datetime(2026, 12, 16, 8, 0, tzinfo=UTC)
    (start, end, minutes), = free_blocks([ev("m", "Review", at(16, 10), 30)], utc_day)
    assert (hm(start), hm(end), minutes) == ("09:00", "18:00", 540)
    assert start.utcoffset() == timedelta(0)


def test_free_blocks_empty_day():
    assert blocks([]) == [("09:00", "18:00", 540)]


def test_free_blocks_packed_day():
    packed = [
        ev("a", "A", at(16, 9), 180),
        ev("b", "B", at(16, 12), 180),
        ev("c", "C", at(16, 15), 180),
    ]
    assert blocks(packed) == []


def test_free_blocks_around_one_meeting_and_clipping():
    meeting = ev("m", "Review", at(16, 10), 30)
    assert blocks([meeting]) == [("09:00", "10:00", 60), ("10:30", "18:00", 450)]

    early = ev("early", "Breakfast", at(16, 8), 120)
    assert blocks([early]) == [("10:00", "18:00", 480)]

    late = ev("late", "Supper", at(16, 17), 180)
    assert blocks([late]) == [("09:00", "17:00", 480)]


def test_free_blocks_respects_min_minutes_and_other_days():
    gap = [ev("a", "A", at(16, 9)), ev("b", "B", at(16, 10, 20), 460)]
    assert blocks(gap) == []
    assert blocks(gap, min_minutes=15) == [("10:00", "10:20", 20)]
    assert blocks(gap, min_minutes=600) == []

    elsewhere = ev("x", "Other day", at(17, 10))
    assert blocks([elsewhere]) == [("09:00", "18:00", 540)]


def test_free_blocks_all_day_and_invalid_window():
    all_day = ev("off", "Offsite", at(16, 0), 24 * 60, all_day=True)
    assert blocks([all_day]) == []
    assert blocks([], end_hour=9) == []
    assert blocks([], start_hour=18, end_hour=9) == []
    assert blocks([], start_hour=9.5, end_hour=18) == [("09:30", "18:00", 510)]


# ---------- prep ----------


def test_prep_filters_to_soon_and_contextful():
    events = [
        ev("no-context", "Quick sync", NOW + timedelta(hours=1)),
        ev("past-notes", "Yesterday prep", NOW - timedelta(hours=2), notes="slides"),
        ev("far", "Next week", NOW + timedelta(hours=30), notes="slides"),
        ev("later-notes", "Afternoon", NOW + timedelta(hours=3), notes="Bring the deck"),
        ev("soon-location", "Site visit", NOW + timedelta(hours=2), location="Andheri"),
        ev("blank-notes", "Whitespace", NOW + timedelta(hours=4), notes="   "),
    ]
    assert ids(prep(events, NOW)) == ["soon-location", "later-notes"]


def test_prep_includes_horizon_and_caps():
    at_horizon = ev("edge", "Edge", NOW + timedelta(hours=24), notes="n")
    assert ids(prep([at_horizon], NOW)) == ["edge"]
    assert prep([at_horizon], NOW, within_hours=0) == []

    many = [
        ev(f"p{i:02d}", f"Prep {i}", NOW + timedelta(minutes=30 * (i + 1)), notes="n")
        for i in range(15)
    ]
    out = prep(many, NOW)
    assert len(out) == PREP_CAP == 10
    assert ids(out)[0] == "p00" and ids(out)[-1] == "p09"


# ---------- no network ----------


def test_timeline_views_touch_no_network(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("calendar timeline opened a socket")

    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(socket, "getaddrinfo", boom)

    module = importlib.reload(calendar_timeline)
    events = [ev("a", "A", at(16, 14), notes="n"), ev("b", "B", at(17, 10), location="Room 2")]
    module.buckets(events, NOW)
    module.by_day(events)
    module.conflicts(events)
    module.free_blocks(events, date(2026, 12, 16))
    module.prep(events, NOW)
    assert module.BUCKET_ORDER == BUCKET_ORDER
