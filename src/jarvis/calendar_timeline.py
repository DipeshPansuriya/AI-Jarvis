"""Timeline views over calendar events (row 2489).

Pure, read-only shaping for a HUD week strip:

* :class:`TimelineItem` — the flat row a view renders (no notes, no backend).
* :func:`buckets` — past / today / tomorrow / this_week / later, local time.
* :func:`by_day` — ordered ``(date, items)`` days, empty days included.
* :func:`conflicts` — overlapping pairs with the overlap in minutes.
* :func:`free_blocks` — working-hour gaps between meetings.
* :func:`prep` — soon, and carrying the context (notes/location) you need first.

No EventKit, no network, no clock reads: callers pass ``now`` (and a day) so
the same inputs always produce the same output. All datetimes stay
timezone-aware; comparisons are instant-based, display grouping is local.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, tzinfo

from .calendar import CalendarEvent

#: Bucket names in the order a timeline shows them.
BUCKET_ORDER = ("past", "today", "tomorrow", "this_week", "later")

#: Never hand a view more rows than this per bucket (old events can be endless).
BUCKET_CAP = 200

#: "What do I need to do before this?" stays glanceable.
PREP_CAP = 10


@dataclass(frozen=True)
class TimelineItem:
    """One calendar event flattened for a timeline row."""

    id: str
    title: str
    start: datetime
    end: datetime
    location: str = ""
    calendar: str = ""
    all_day: bool = False

    @classmethod
    def from_event(cls, event: CalendarEvent, tz: tzinfo | None = None) -> TimelineItem:
        """Flatten ``event``; ``tz`` converts start/end for display when given."""
        start, end = event.start, event.end
        if tz is not None:
            start = start.astimezone(tz)
            end = end.astimezone(tz)
        return cls(
            id=event.id,
            title=event.title,
            start=start,
            end=end,
            location=event.location,
            calendar=event.calendar,
            all_day=event.all_day,
        )

    @property
    def duration_minutes(self) -> int:
        return max(0, int((self.end - self.start).total_seconds() // 60))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "location": self.location,
            "calendar": self.calendar,
            "all_day": self.all_day,
        }


def _item_key(item: TimelineItem) -> tuple:
    return (item.start, item.end, item.title.casefold(), item.id)


def _day_start(day: date, tz: tzinfo) -> datetime:
    return datetime.combine(day, time.min, tzinfo=tz)


def _system_tz() -> tzinfo:
    """The OS's current local zone, never ``None``."""
    return datetime.now().astimezone().tzinfo or UTC


def _overlaps(event: CalendarEvent, start: datetime, end: datetime) -> bool:
    """Half-open overlap: an event ending exactly at ``start`` is outside."""
    return event.start < end and event.end > start


def buckets(
    events: Iterable[CalendarEvent],
    now: datetime,
    *,
    tz: tzinfo | None = None,
) -> dict[str, list[TimelineItem]]:
    """Group events into the timeline's five buckets.

    ``past`` is anything already ended (``end <= now``). Everything else lands
    in the first window it overlaps: today, tomorrow, the rest of the current
    ISO week (Monday-based), else ``later``. A meeting that started yesterday
    and is still running is therefore ``today``; an all-day event lands in the
    first window it overlaps. Each bucket is sorted by start and capped at
    :data:`BUCKET_CAP` after sorting, so the earliest rows survive.

    Grouping uses local time (the zone of ``now``) unless ``tz`` is given; a
    naive ``now`` is read as system local time.
    """
    now_local = now.astimezone(tz) if tz is not None else now.astimezone()
    zone = now_local.tzinfo or _system_tz()
    today = now_local.date()

    today_start = _day_start(today, zone)
    tomorrow_start = _day_start(today + timedelta(days=1), zone)
    day_after_start = _day_start(today + timedelta(days=2), zone)
    week_end = _day_start(today - timedelta(days=today.weekday()) + timedelta(days=7), zone)

    out: dict[str, list[TimelineItem]] = {name: [] for name in BUCKET_ORDER}
    for event in events:
        if event.end <= now_local:
            name = "past"
        elif _overlaps(event, today_start, tomorrow_start):
            name = "today"
        elif _overlaps(event, tomorrow_start, day_after_start):
            name = "tomorrow"
        elif day_after_start < week_end and _overlaps(event, day_after_start, week_end):
            name = "this_week"
        else:
            name = "later"
        out[name].append(TimelineItem.from_event(event, zone))

    for name in BUCKET_ORDER:
        out[name].sort(key=_item_key)
        del out[name][BUCKET_CAP:]
    return out


def by_day(events: Iterable[CalendarEvent]) -> list[tuple[date, list[TimelineItem]]]:
    """Events grouped by local start date, one entry per day in between.

    Days without events are kept with an empty list so a week strip keeps its
    shape. A multi-day event is filed under the day it starts. Ordered oldest
    to newest, items sorted by start.
    """
    grouped: dict[date, list[TimelineItem]] = {}
    for event in events:
        local = event.start.astimezone()
        zone = local.tzinfo
        grouped.setdefault(local.date(), []).append(TimelineItem.from_event(event, zone))

    if not grouped:
        return []

    days = sorted(grouped)
    out: list[tuple[date, list[TimelineItem]]] = []
    cursor, last = days[0], days[-1]
    while cursor <= last:
        items = grouped.get(cursor, [])
        items.sort(key=_item_key)
        out.append((cursor, items))
        cursor += timedelta(days=1)
    return out


def conflicts(events: Iterable[CalendarEvent]) -> list[tuple[str, str, int]]:
    """Overlapping non-all-day pairs as ``(earlier_id, later_id, minutes)``.

    All-day events never conflict (they are background, not booked time) and
    events that merely touch (one ends when the next starts) do not either.
    Pairs are ordered by the earlier event's start, then by the later one's;
    ``minutes`` is the whole-minute overlap, floored.
    """
    ordered = sorted(
        (event for event in events if not event.all_day),
        key=lambda event: (event.start, event.end, event.id),
    )
    out: list[tuple[str, str, int]] = []
    for index, first in enumerate(ordered):
        for second in ordered[index + 1:]:
            if second.start >= first.end:
                break  # sorted by start: nothing further can overlap `first`
            delta = min(first.end, second.end) - max(first.start, second.start)
            overlap_s = delta.total_seconds()
            if overlap_s > 0:
                out.append((first.id, second.id, int(overlap_s // 60)))
    return out


def _blocks_tz(events: list[CalendarEvent], day: date) -> tzinfo:
    """Zone for the working-hours window: the day's events' zone, else local."""
    fallback: tzinfo | None = None
    for event in events:
        zone = event.start.tzinfo
        if zone is None:
            continue
        fallback = fallback or zone
        if event.start.date() <= day < event.end.date() or event.start.date() == day:
            return zone
    return fallback or _system_tz()


def free_blocks(
    events: Iterable[CalendarEvent],
    day: date | datetime,
    start_hour: float = 9,
    end_hour: float = 18,
    min_minutes: int = 30,
) -> list[tuple[datetime, datetime, int]]:
    """Gaps inside working hours on ``day``, as ``(start, end, minutes)``.

    Busy time is the union of the day's non-all-day events clipped to the
    window; an all-day event covering the day blocks it entirely (no gaps).
    Only gaps of at least ``min_minutes`` are returned, so a packed day is
    ``[]``. ``start_hour``/``end_hour`` may be fractional; ``end_hour <=
    start_hour`` yields no window. The zone is taken from an aware ``day``,
    else from the day's events, else the system's local zone.
    """
    day_tz: tzinfo | None = None
    if isinstance(day, datetime):
        day_tz = day.tzinfo
        day = day.date()
    if end_hour <= start_hour:
        return []

    ordered = list(events)
    zone = day_tz or _blocks_tz(ordered, day)
    window_start = _day_start(day, zone) + timedelta(hours=start_hour)
    window_end = _day_start(day, zone) + timedelta(hours=end_hour)

    busy: list[tuple[datetime, datetime]] = []
    for event in ordered:
        if event.all_day:
            if _overlaps(event, window_start, window_end):
                return []  # the whole day is spoken for
            continue
        start = max(event.start, window_start)
        end = min(event.end, window_end)
        if end > start:
            busy.append((start, end))

    busy.sort()
    merged: list[tuple[datetime, datetime]] = []
    for start, end in busy:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    floor_minutes = max(0, int(min_minutes))
    out: list[tuple[datetime, datetime, int]] = []
    cursor = window_start
    for start, end in merged + [(window_end, window_end)]:
        gap_end = min(start, window_end)
        minutes = int((gap_end - cursor).total_seconds() // 60)
        if gap_end > cursor and minutes >= floor_minutes:
            out.append((cursor, gap_end, minutes))
        cursor = max(cursor, end)
    return out


def prep(
    events: Iterable[CalendarEvent], now: datetime, within_hours: float = 24
) -> list[TimelineItem]:
    """Upcoming items that need a look beforehand, earliest first.

    "Need prep" means the source event carries notes or a location. Only
    events starting after ``now`` and no more than ``within_hours`` later
    count; the result is capped at :data:`PREP_CAP`.
    """
    if within_hours <= 0:
        return []
    now_local = now.astimezone()
    horizon = now_local + timedelta(hours=within_hours)
    zone = now_local.tzinfo
    out: list[TimelineItem] = []
    for event in events:
        if not (now_local < event.start <= horizon):
            continue
        if not (event.notes.strip() or event.location.strip()):
            continue
        out.append(TimelineItem.from_event(event, zone))
    out.sort(key=_item_key)
    return out[:PREP_CAP]
