"""HUD calendar page (row 2495): a day/week timeline over injected events.

The page is a read-only window on whatever the caller's provider returns - a
list of plain dicts (``id``, ``title``, ``start``, ``end``, ``location``,
``notes``, ``all_day``). It never touches EventKit, the network or the
calendar store itself: the provider is the only source of events and it runs on
a worker thread, so a slow calendar cannot freeze the window.

Layout, as the HUD mockup's calendar lane:

* left - today's column: hour rows 08:00-20:00, one block per event (spanning
  the hours it covers and split into lanes when events overlap), all-day
  events as chips above the grid, and "No events today" when the day is empty;
* right - Past (events that ended in the last seven days) and Upcoming (the
  next seven days), plus the preparation list from ``calendar_timeline.prep``;
* bottom - conflict chips and free-block chips between working hours.

Every colour is a role from :mod:`jarvis.ui.design` (via :mod:`jarvis.ui.hud`);
this module holds no colour literal. Text follows the app language (en /
hi_en) and every control carries an accessible name.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta

from PySide6.QtCore import QObject, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .. import i18n
from ..calendar import CalendarEvent
from ..calendar_timeline import conflicts, free_blocks, prep
from . import a11y, details
from .hud import (
    DASH,
    HudCard,
    hide_placeholder_labels,
    hud_colour,
    hud_qss,
    page_theme,
    paint_backdrop,
    paint_theme_of,
)
from .hud_search import SearchBar, rank

log = logging.getLogger(__name__)

PAGE_KEY = "hud-calendar"
NAV_LABEL = "Calendar"
NAV_SUBTITLE = "Day and week timeline"

SEARCH_PLACEHOLDER = "Search events\u2026"
SEARCH_NAME = "Search events"
SEARCH_DESCRIPTION = "Filter today's blocks, past events and upcoming events."
SEARCH_NO_MATCH = "No matches for {query}."

REFRESH_MS = 60_000
START_HOUR = 8
END_HOUR = 20
ROWS = END_HOUR - START_HOUR + 1
PAST_DAYS = 7
UPCOMING_DAYS = 7
#: Free blocks are working-hour gaps (the same 9-18 window calendar_timeline uses).
FREE_START_HOUR = 9
FREE_END_HOUR = 18
MIN_FREE_MINUTES = 30
CHIP_CAP = 8
CALENDAR_OFF = "the calendar is off. Turn it on in Settings > Calendar"
PREP_CAP = 10  # the same cap calendar_timeline.prep applies


# ---------------------------------------------------------------------------
# events: plain dicts in, CalendarEvent out (deterministic, no clock reads)
# ---------------------------------------------------------------------------


def _moment(value) -> datetime | None:
    """A timezone-aware datetime from an ISO string / datetime, else None.

    A naive value is read as the system's local time, the same rule the rest of
    the calendar layer uses for display.
    """
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, str) and value.strip():
        try:
            moment = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    return moment.astimezone() if moment.tzinfo is None else moment


def _flag(value) -> bool:
    """An all-day flag that survives ``"false"`` and ``0``."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value or "").strip().lower() in {"1", "true", "yes", "on", "all-day", "all_day"}


def events_from_dicts(raw: Iterable) -> tuple[list[CalendarEvent], int]:
    """Parse provider dicts; returns ``(events, skipped)`` and never raises.

    A row without a readable start is skipped and counted. A row without an end
    is given thirty minutes; a row whose end precedes its start is invalid and
    skipped. Missing titles render as an em dash, never an invented name.
    """
    events: list[CalendarEvent] = []
    skipped = 0
    for index, item in enumerate(raw or ()):
        if isinstance(item, CalendarEvent):
            events.append(item)
            continue
        if not isinstance(item, dict):
            skipped += 1
            continue
        start = _moment(item.get("start"))
        if start is None:
            skipped += 1
            continue
        end = _moment(item.get("end"))
        if end is None:
            end = start + timedelta(minutes=30)
        if end < start:
            skipped += 1
            continue
        event_id = str(item.get("id") or "").strip() or f"event-{index + 1}"
        title = str(item.get("title") or "").strip()
        events.append(
            CalendarEvent(
                id=event_id,
                title=title,
                start=start,
                end=end,
                calendar=str(item.get("calendar") or ""),
                location=str(item.get("location") or ""),
                notes=str(item.get("notes") or ""),
                all_day=_flag(item.get("all_day")),
                tz=str(getattr(start.tzinfo, "key", "") or "local"),
            )
        )
    events.sort(key=lambda event: (event.start, event.end, event.title.casefold(), event.id))
    return events, skipped


def day_start(now: datetime) -> datetime:
    """Local midnight of ``now``'s day, timezone-aware."""
    local = now.astimezone()
    return datetime.combine(local.date(), datetime.min.time(), tzinfo=local.tzinfo)


def today_events(events: Iterable[CalendarEvent], start: datetime) -> list[CalendarEvent]:
    """Everything overlapping today (an overnight meeting counts as today)."""
    end = start + timedelta(days=1)
    out = [event for event in events if event.start < end and event.end > start]
    out.sort(key=lambda event: (event.start, event.end, event.id))
    return out


def past_events(events: Iterable[CalendarEvent], start: datetime, days: int = PAST_DAYS) -> list[CalendarEvent]:
    """Events that ended in the ``days`` before today's midnight, newest first."""
    floor = start - timedelta(days=max(1, int(days)))
    out = [event for event in events if floor <= event.end <= start]
    out.sort(key=lambda event: (event.end, event.start, event.id), reverse=True)
    return out


def upcoming_events(
    events: Iterable[CalendarEvent], start: datetime, days: int = UPCOMING_DAYS
) -> list[CalendarEvent]:
    """Events starting tomorrow through the following ``days`` - 1, soonest first."""
    floor = start + timedelta(days=1)
    ceiling = floor + timedelta(days=max(1, int(days)))
    out = [event for event in events if floor <= event.start < ceiling]
    out.sort(key=lambda event: (event.start, event.end, event.id))
    return out


def day_blocks(
    events: Iterable[CalendarEvent],
    start: datetime,
    start_hour: int = START_HOUR,
    end_hour: int = END_HOUR,
) -> list[dict]:
    """Position today's timed events on the hour grid.

    Each block is ``{id,title,start,end,row,span,lane,location}``: ``row`` counts
    from ``start_hour``, ``span`` is the number of hour rows it covers and
    ``lane`` separates overlapping blocks into side-by-side columns. Events
    outside the window are clipped to it (and dropped when nothing is left);
    all-day events have no hour position and are not blocks.
    """
    window_start = start + timedelta(hours=start_hour)
    window_end = start + timedelta(hours=end_hour + 1)
    rows = end_hour - start_hour + 1
    if rows <= 0:
        return []

    candidates: list[dict] = []
    for event in events:
        if event.all_day:
            continue
        begin = max(event.start, window_start)
        finish = min(event.end, window_end)
        if finish <= begin:
            continue
        first = int((begin - window_start).total_seconds() // 3600)
        last = int(math.ceil((finish - window_start).total_seconds() / 3600))
        first = max(0, min(rows - 1, first))
        last = max(first + 1, min(rows, last))
        candidates.append(
            {
                "id": event.id,
                "title": event.title or DASH,
                "start": event.start,
                "end": event.end,
                "location": event.location,
                "row": first,
                "span": last - first,
                "lane": 0,
            }
        )

    candidates.sort(key=lambda block: (block["start"], block["end"], block["id"]))
    lanes: list[list[tuple[int, int]]] = []
    max_lanes = DayTimeline.MAX_LANES
    for block in candidates:
        placed = False
        for lane, occupied in enumerate(lanes):
            if all(block["row"] >= end or block["row"] + block["span"] <= begin for begin, end in occupied):
                occupied.append((block["row"], block["row"] + block["span"]))
                block["lane"] = lane
                placed = True
                break
        if not placed:
            if len(lanes) < max_lanes:
                lanes.append([(block["row"], block["row"] + block["span"])])
                block["lane"] = len(lanes) - 1
            else:
                block["lane"] = max_lanes - 1  # more simultaneous events than lanes
    candidates.sort(key=lambda block: (block["start"], block["end"], block["id"]))
    return candidates


def _hm(moment: datetime) -> str:
    return moment.astimezone().strftime("%H:%M")


def _day_text(moment: datetime) -> str:
    return moment.astimezone().strftime("%a %d %b")


# ---------------------------------------------------------------------------
# the hour grid
# ---------------------------------------------------------------------------


class DayTimeline(QWidget):
    """Hour rows 08:00-20:00 with today's events drawn as blocks.

    Blocks are real child widgets (a ``QFrame`` per event) so a screen reader
    can read them and a test can find them; ``blocks`` keeps the geometry the
    layout used. The painted part is only the hour rules.
    """

    MAX_LANES = 4
    ROW_MIN = 34

    opened = Signal(str)  # an event id: the user clicked or pressed Return on its block

    def __init__(self, parent=None, *, language: str = "en"):
        super().__init__(parent)
        self._language = i18n.normalize(language)
        self._events: list[CalendarEvent] = []
        self._start: datetime | None = None
        self.hour_labels: list[QLabel] = []
        self.blocks: list[dict] = []
        self.block_widgets: list[QFrame] = []
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(4)
        self.grid.setVerticalSpacing(2)
        self.grid.setColumnStretch(0, 0)
        for lane in range(self.MAX_LANES):
            self.grid.setColumnStretch(1 + lane, 1)
        self.setMinimumHeight(ROWS * self.ROW_MIN)
        self.setAccessibleName(i18n.t("hudcal.name.timeline", self._language))
        self.setAccessibleDescription(i18n.t("hudcal.desc.timeline", self._language))

    # -- data --------------------------------------------------------------

    def set_day(self, events: Iterable[CalendarEvent], start: datetime, *, language: str | None = None) -> None:
        """Render ``events`` for the day that starts at local midnight ``start``."""
        self._events = list(events)
        self._start = start
        if language is not None:
            self._language = i18n.normalize(language)
        self._rebuild()

    def set_language(self, language: str) -> None:
        self._language = i18n.normalize(language)
        self.setAccessibleName(i18n.t("hudcal.name.timeline", self._language))
        self.setAccessibleDescription(i18n.t("hudcal.desc.timeline", self._language))
        if self._start is not None:
            self._rebuild()

    def clear(self) -> None:
        self._events = []
        self._start = None
        self._rebuild()

    def widget_for(self, event_id: str) -> QFrame | None:
        for block, widget in zip(self.blocks, self.block_widgets):
            if block["id"] == event_id:
                return widget
        return None

    # -- build -------------------------------------------------------------

    def _clear_grid(self) -> None:
        while self.grid.count():
            item = self.grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self.hour_labels = []
        self.blocks = []
        self.block_widgets = []

    def _rebuild(self) -> None:
        self._clear_grid()
        for index in range(ROWS):
            label = QLabel(f"{START_HOUR + index:02d}:00")
            label.setObjectName("hudDetail")
            label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
            label.setFixedWidth(46)
            label.setContentsMargins(0, 2, 4, 0)
            self.grid.addWidget(label, index, 0)
            self.grid.setRowMinimumHeight(index, self.ROW_MIN)
            self.hour_labels.append(label)

        if self._start is None:
            self.update()
            return

        self.blocks = day_blocks(self._events, self._start)
        for block in self.blocks:
            frame = QFrame()
            frame.setObjectName("hudCell")
            # A one-hour row has room for one line, not two.
            short = int(block["span"]) <= 1
            body = QHBoxLayout(frame) if short else QVBoxLayout(frame)
            body.setContentsMargins(8, 0 if short else 3, 8, 0 if short else 3)
            body.setSpacing(10 if short else 0)
            title = QLabel(block["title"])
            title.setObjectName("hudRowValue")
            title.setWordWrap(not short)
            detail = QLabel(self._detail_text(block))
            detail.setObjectName("hudDetail")
            body.addWidget(title)
            body.addWidget(detail)
            if short:
                body.addStretch(1)
            frame.setToolTip(self._tooltip(block))
            details.clickable(
                frame, lambda chosen=str(block["id"]): self.opened.emit(chosen), self._block_name(block)
            )
            self.grid.addWidget(
                frame, block["row"], 1 + int(block["lane"]), int(block["span"]), 1
            )
            self.block_widgets.append(frame)
        # Only lanes in use share the width; a lone event gets the whole day.
        lanes = 1 + max((int(block["lane"]) for block in self.blocks), default=0)
        for lane in range(self.MAX_LANES):
            self.grid.setColumnStretch(1 + lane, 1 if lane < lanes else 0)
        self.update()

    def _detail_text(self, block: dict) -> str:
        hours = f"{_hm(block['start'])}–{_hm(block['end'])}"
        if block["location"]:
            return i18n.t(
                "hudcal.event_detail",
                self._language,
            ).format(start=_hm(block["start"]), end=_hm(block["end"]), where=block["location"])
        return hours

    def _block_name(self, block: dict) -> str:
        name = f"{_hm(block['start'])}–{_hm(block['end'])} {block['title']}"
        return f"{name}, {block['location']}" if block["location"] else name

    def _tooltip(self, block: dict) -> str:
        lines = [block["title"], f"{_hm(block['start'])}–{_hm(block['end'])}"]
        if block["location"]:
            lines.append(block["location"])
        return "\n".join(lines)

    # -- paint -------------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        """Hour rules only; the blocks are real widgets above this painting."""
        try:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(QPen(hud_colour("line_soft", theme=paint_theme_of(self)), 1.0))
            for label in self.hour_labels:
                top = label.geometry().top()
                if top > 0:
                    painter.drawLine(48, top, self.width(), top)
            painter.end()
        except Exception as exc:  # noqa: BLE001 - a HUD must not crash the app
            log.warning("hud calendar paint error: %s: %s", type(exc).__name__, exc)


# ---------------------------------------------------------------------------
# provider contract (same small rules as hud_command)
# ---------------------------------------------------------------------------


def _mapping(value) -> dict:
    return value if isinstance(value, dict) else {}


def _show_value(label: QLabel, text: str) -> None:
    """Set a header value; a missing one is not drawn (no lone dash)."""
    label.setText(text)
    label.setVisible(text not in ("", DASH))


def _window_calendar(window) -> Callable[[], object] | None:
    """The real window's calendar as a provider, or None for a bare host.

    A calendar switched off in Settings is never read; the page says where to
    turn it on instead of showing a free day it knows nothing about.
    """
    if not callable(getattr(getattr(window, "data", None), "calendar", None)):
        return None

    def read() -> dict:
        data = window.data  # replaced on every settings save
        if not data.cfg().calendar_cfg().get("enabled"):
            return {"events": [], "error": CALENDAR_OFF}
        return data.calendar(days=8, past_days=7)

    return read


class _Signals(QObject):
    ready = Signal(object)
    failed = Signal(str)


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------


class HudCalendarPage(QWidget):
    """Today's timeline, past/upcoming lists and the derived chips."""

    def __init__(
        self,
        window=None,
        provider: Callable[[], object] | None = None,
        now: Callable[[], datetime] | None = None,
        *,
        language: str | None = None,
    ):
        super().__init__()
        self.setObjectName("hudPage")
        self.window_ref = window
        self._theme = page_theme(window)
        self._provider = provider or getattr(window, "calendar_provider", None)
        self._now = now or (lambda: datetime.now().astimezone())
        self._language = i18n.normalize(language or getattr(window, "language", None))
        self._busy = False
        self._raw: list = []
        self._loaded = False  # True once the provider has answered
        self._error_detail = ""
        self._query = ""  # the search field's current query ("" = show everything)
        self.events: list[CalendarEvent] = []
        self.skipped = 0
        self._signals = _Signals(self)
        self._signals.ready.connect(self.apply_events)
        self._signals.failed.connect(self._on_provider_failed)
        self._make_timer()
        self._build()
        self._name_controls()
        self.apply_theme()
        self._render_events([])
        if window is not None:
            try:
                window.hud_calendar_page = self
            except AttributeError:  # a frozen/foreign host: the page still works
                pass

    # -- layout ------------------------------------------------------------

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 2, 4, 2)
        root.setSpacing(10)
        root.addLayout(self._build_top())
        self.search_note = QLabel("")
        self.search_note.setObjectName("hudDetail")
        self.search_note.setWordWrap(True)
        self.search_note.setVisible(False)
        root.addWidget(self.search_note)
        self.error_label = QLabel("")
        self.error_label.setObjectName("hudDetail")
        self.error_label.setWordWrap(True)
        self.error_label.setVisible(False)
        root.addWidget(self.error_label)
        self.off_box = self._build_off_box()
        root.addWidget(self.off_box, 1)
        self.body_holder = QWidget()
        body = self._build_body()
        body.setContentsMargins(0, 0, 0, 0)
        self.body_holder.setLayout(body)
        root.addWidget(self.body_holder, 1)
        root.addLayout(self._build_bottom())
        root.addStretch(0)  # keeps the error line at the top when nothing else shows
        self._root = root

    def _build_off_box(self) -> QWidget:
        """The one thing shown while the calendar is off."""
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setSpacing(10)
        layout.addStretch(1)
        self.off_label = QLabel(i18n.t("hudcal.off", self._language))
        self.off_label.setObjectName("hudDetail")
        self.off_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.off_label)
        self.turn_on_button = QPushButton(i18n.t("hudcal.turn_on", self._language))
        self.turn_on_button.setObjectName("ghost")
        self.turn_on_button.clicked.connect(lambda *_: self._turn_on())
        layout.addWidget(self.turn_on_button, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(1)
        box.setVisible(False)
        return box

    def _turn_on(self) -> None:
        """The user's click: read the calendar from now on. Adding events stays as it was."""
        result = self.window_ref.store.save({"calendar.enabled": True})
        if not result.get("ok"):
            log.warning("hud could not turn the calendar on: %s", result.get("error"))
            self.off_label.setText("I couldn't turn that on. Please try it in Settings.")
            return
        self.window_ref.reload_settings()
        self.window_ref._set_settings_status("Saved.", ok=True)
        self.refresh()

    def _set_off(self, off: bool) -> None:
        self.off_box.setVisible(off)
        for widget in (self.search, self.refresh_button, self.add_event_button):
            widget.setVisible(not off)
        if off:
            for widget in (self.error_label, self.body_holder, self.conflict_card,
                           self.free_card, self.updated, self.skipped_label):
                widget.setVisible(False)

    def _build_top(self) -> QHBoxLayout:
        strip = QHBoxLayout()
        strip.setSpacing(12)
        brand_box = QVBoxLayout()
        brand_box.setSpacing(1)
        self.brand = QLabel(i18n.t("hudcal.title", self._language))
        self.brand.setObjectName("hudBrand")
        self.brand_sub = QLabel(i18n.t("hudcal.subtitle", self._language))
        self.brand_sub.setObjectName("hudBrandSub")
        brand_box.addWidget(self.brand)
        brand_box.addWidget(self.brand_sub)
        strip.addLayout(brand_box)
        # The window's page title already says Calendar.
        self.brand.setVisible(False)
        self.brand_sub.setVisible(False)
        strip.addStretch(1)
        self.search = SearchBar(
            self,
            placeholder=SEARCH_PLACEHOLDER,
            on_change=self._on_search,
            accessible_name=SEARCH_NAME,
            accessible_description=SEARCH_DESCRIPTION,
        )
        self.search.setMaximumWidth(240)
        self.search_bar = self.search  # a plain alias for hosts and tests
        strip.addWidget(self.search, 0)
        self.refresh_button = QPushButton(i18n.t("hudcal.refresh", self._language))
        self.refresh_button.setObjectName("ghost")
        self.refresh_button.setToolTip(i18n.t("hudcal.refresh_hint", self._language))
        self.refresh_button.clicked.connect(self.refresh)
        strip.addWidget(self.refresh_button)
        self.add_event_button = QPushButton("Add event")
        self.add_event_button.setObjectName("ghost")
        self.add_event_button.clicked.connect(
            lambda *_: getattr(self.window_ref, "quick_action", lambda _k: None)("event")
        )
        strip.addWidget(self.add_event_button)
        updated_box = QVBoxLayout()
        updated_box.setSpacing(1)
        self.updated = QLabel(DASH)
        self.updated.setObjectName("hudUpdated")
        self.updated.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.updated.setVisible(False)
        self.skipped_label = QLabel("")
        self.skipped_label.setObjectName("hudDetail")
        self.skipped_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.skipped_label.setVisible(False)
        updated_box.addWidget(self.updated)
        updated_box.addWidget(self.skipped_label)
        strip.addLayout(updated_box)
        return strip

    def _build_body(self) -> QHBoxLayout:
        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self._build_today_card(), 3)
        right = QVBoxLayout()
        right.setSpacing(10)
        right.addWidget(self._build_past_card(), 1)
        right.addWidget(self._build_upcoming_card(), 1)
        right.addWidget(self._build_prep_card(), 1)
        holder = QWidget()
        holder.setFixedWidth(340)
        holder.setLayout(right)
        body.addWidget(holder, 0)
        return body

    def _build_today_card(self) -> HudCard:
        card = HudCard()
        header = QHBoxLayout()
        header.setSpacing(8)
        self.today_kicker = QLabel(i18n.t("hudcal.today", self._language))
        self.today_kicker.setObjectName("hudSectionKicker")
        self.today_date = QLabel(DASH)
        self.today_date.setObjectName("hudDetail")
        self.today_count = QLabel(DASH)
        self.today_count.setObjectName("hudDetail")
        header.addWidget(self.today_kicker)
        header.addWidget(self.today_date)
        header.addStretch(1)
        header.addWidget(self.today_count)
        card.body.addLayout(header)

        self.all_day_row = QWidget()
        all_day = QHBoxLayout(self.all_day_row)
        all_day.setContentsMargins(0, 0, 0, 0)
        all_day.setSpacing(6)
        self.all_day_kicker = QLabel(i18n.t("hudcal.all_day", self._language))
        self.all_day_kicker.setObjectName("hudKicker")
        all_day.addWidget(self.all_day_kicker)
        self.all_day_chips_layout = QHBoxLayout()
        self.all_day_chips_layout.setSpacing(6)
        all_day.addLayout(self.all_day_chips_layout, 1)
        self.all_day_chips: list[QLabel] = []
        self.all_day_row.setVisible(False)
        card.body.addWidget(self.all_day_row)

        self.timeline = DayTimeline(language=self._language)
        self.today_timeline = self.timeline
        self.timeline.opened.connect(self.open_event)
        card.body.addWidget(self.timeline, 1)
        self.empty_label = QLabel(i18n.t("hudcal.empty_today", self._language))
        self.empty_label.setObjectName("hudDetail")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setWordWrap(True)
        self.empty_label.setVisible(False)
        card.body.addWidget(self.empty_label, 1)
        return card

    def _list_card(self, kicker_key: str):
        card = HudCard()
        header = QHBoxLayout()
        header.setSpacing(8)
        kicker = QLabel(i18n.t(kicker_key, self._language))
        kicker.setObjectName("hudSectionKicker")
        count = QLabel(DASH)
        count.setObjectName("hudDetail")
        header.addWidget(kicker)
        header.addStretch(1)
        header.addWidget(count)
        card.body.addLayout(header)
        listing = QListWidget()
        listing.setAlternatingRowColors(False)
        listing.setMinimumHeight(86)
        listing.setWordWrap(True)  # a narrow column wraps; no sideways scrolling
        listing.setResizeMode(QListWidget.ResizeMode.Adjust)
        listing.setTextElideMode(Qt.TextElideMode.ElideNone)
        listing.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        listing.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        details.activatable(
            listing, lambda row, view=listing: self.open_event(view.item(row).data(Qt.ItemDataRole.UserRole))
        )
        listing.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        empty = QLabel("")
        empty.setObjectName("hudDetail")
        empty.setWordWrap(True)
        empty.setVisible(False)
        card.body.addWidget(listing, 1)
        card.body.addWidget(empty, 1)
        return card, kicker, count, listing, empty

    def _build_past_card(self) -> HudCard:
        card, self.past_kicker, self.past_count, self.past_list, self.past_empty = self._list_card("hudcal.past")
        return card

    def _build_upcoming_card(self) -> HudCard:
        card, self.upcoming_kicker, self.upcoming_count, self.upcoming_list, self.upcoming_empty = self._list_card(
            "hudcal.upcoming"
        )
        return card

    def _build_prep_card(self) -> HudCard:
        card, self.prep_kicker, self.prep_count, self.prep_list, self.prep_empty = self._list_card("hudcal.prep")
        return card

    def _build_bottom(self) -> QVBoxLayout:
        strip = QVBoxLayout()  # full width each, so a chip's text is never cut
        strip.setSpacing(10)
        self.conflict_card = self._build_conflict_card()
        self.free_card = self._build_free_card()
        strip.addWidget(self.conflict_card, 1)
        strip.addWidget(self.free_card, 1)
        return strip

    def _chip_area(self, card: HudCard, kicker_key: str):
        header = QHBoxLayout()
        header.setSpacing(8)
        kicker = QLabel(i18n.t(kicker_key, self._language))
        kicker.setObjectName("hudSectionKicker")
        header.addWidget(kicker)
        header.addStretch(1)
        card.body.addLayout(header)
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        row.addStretch(1)
        empty = QLabel("")
        empty.setObjectName("hudDetail")
        empty.setWordWrap(True)
        empty.setVisible(False)
        card.body.addWidget(holder)
        card.body.addWidget(empty)
        return kicker, row, empty

    def _build_conflict_card(self) -> HudCard:
        card = HudCard()
        self.conflict_kicker, self.conflict_chips_layout, self.conflict_empty = self._chip_area(
            card, "hudcal.conflicts"
        )
        self.conflict_chips: list[QLabel] = []
        return card

    def _build_free_card(self) -> HudCard:
        card = HudCard()
        self.free_kicker, self.free_chips_layout, self.free_empty = self._chip_area(card, "hudcal.free")
        self.free_chips: list[QLabel] = []
        return card

    # -- data --------------------------------------------------------------

    def provider(self):
        return self._provider

    def set_provider(self, provider: Callable[[], object] | None) -> None:
        self._provider = provider

    def refresh(self) -> None:
        """Start one background read; a second call while busy is a no-op."""
        provider = self._provider
        if provider is None or self._busy:
            return
        self._busy = True
        _show_value(self.updated, i18n.t("hudcal.loading", self._language))
        self.error_label.setVisible(False)
        threading.Thread(
            target=self._collect, args=(provider,), name="jarvis-hud-calendar", daemon=True
        ).start()

    def _collect(self, provider: Callable[[], object]) -> None:
        try:
            payload = provider()
        except Exception as exc:  # noqa: BLE001 - one bad provider is a plain line, not a crash
            self._emit(self._signals.failed, f"{type(exc).__name__}: {exc}")
            return
        if not isinstance(payload, (list, tuple, dict)):
            self._emit(self._signals.failed, "provider returned no event list")
            return
        self._emit(self._signals.ready, payload)

    @staticmethod
    def _emit(signal, value) -> None:
        try:
            signal.emit(value)
        except RuntimeError:  # the page was deleted while the provider ran
            pass

    def _on_provider_failed(self, message: str) -> None:
        self._busy = False
        self._error_detail = str(message)
        log.warning("hud calendar provider failed: %s", message)
        self.error_label.setText(i18n.t("hudcal.error", self._language).format(detail=message))
        self.error_label.setVisible(True)
        _show_value(self.updated, DASH)
        self._loaded = False
        self.free_card.setVisible(False)

    def apply_events(self, payload) -> None:
        """Render one provider payload (also the test entry point)."""
        self._busy = False
        events_error = ""
        if isinstance(payload, dict):
            data = _mapping(payload)
            events_error = str(data.get("error") or "").strip()
            payload = data.get("events") or []
        if not isinstance(payload, (list, tuple)):
            self._on_provider_failed("provider returned no event list")
            return
        if events_error:
            self._error_detail = events_error
            self.error_label.setText(i18n.t("hudcal.error", self._language).format(detail=events_error))
            self.error_label.setVisible(True)
        else:
            self._error_detail = ""
            self.error_label.setVisible(False)
        self._raw = list(payload)
        self._loaded = True
        _show_value(self.updated, i18n.t("hudcal.updated", self._language))
        self._render_events(self._raw)
        hide_placeholder_labels(self)
        self._set_off(events_error == CALENDAR_OFF and not self._raw)

    def apply_payload(self, payload) -> None:
        """``hud_command``-style name for :meth:`apply_events`."""
        self.apply_events(payload)

    def _render_events(self, raw) -> None:
        events, skipped = events_from_dicts(raw)
        self.events = events
        self.skipped = skipped
        now = self._now().astimezone()
        start = day_start(now)
        visible = self._matching_events(events)
        today = today_events(visible, start)
        today_all = today_events(events, start)
        past = past_events(visible, start)
        upcoming = upcoming_events(visible, start)
        self.timeline.set_day(today, start, language=self._language)
        self.timeline.setVisible(bool(today))
        self.empty_label.setText(i18n.t("hudcal.empty_today", self._language))
        self.empty_label.setVisible(not today and not (self._query and events))
        self.today_date.setText(now.strftime("%a %d %b"))
        _show_value(
            self.today_count,
            i18n.t("hudcal.count_today", self._language).format(count=len(today)) if today else DASH,
        )
        # A calendar that could not be read has no days and no free time to show.
        unreadable = bool(self._error_detail) and not events
        self.body_holder.setVisible(not unreadable)
        if unreadable:
            self.updated.setVisible(False)
        self.free_card.setVisible(self._loaded and not unreadable)
        self._root.setStretch(self._root.count() - 1, 1 if unreadable else 0)
        self.skipped_label.setText(
            i18n.t("hudcal.skipped", self._language).format(count=skipped) if skipped else ""
        )
        self.skipped_label.setVisible(bool(skipped))

        self._render_all_day(today)
        self._render_past(visible, start, past)
        self._render_upcoming(visible, start, upcoming)
        self._render_prep(events, now)
        self._render_conflicts(events, today_all, start)
        self._render_free(today_all, start)
        self._update_search_note(bool(today or past or upcoming))

    def _matching_events(self, events: list[CalendarEvent]) -> list[CalendarEvent]:
        """The events a query matches, best first; every event when it is empty."""
        if not self._query:
            return list(events)
        return rank(events, self._query, key=self._event_key)

    @staticmethod
    def _event_key(event: CalendarEvent) -> tuple[str, ...]:
        return (event.title, event.location, event.notes, event.calendar)

    def _on_search(self, text: str) -> None:
        """Filter the timeline and the two week lists from the last snapshot."""
        query = " ".join(str(text or "").split())
        if query == self._query:
            return
        self._query = query
        self._render_events(self._raw)

    def _update_search_note(self, matched: bool) -> None:
        """One plain line when the query matches nothing the page filters."""
        show = bool(self._query) and bool(self.events) and not matched and not self._error_detail
        self.search_note.setText(
            SEARCH_NO_MATCH.format(query=self._query) if show else ""
        )
        self.search_note.setVisible(show)

    def _render_all_day(self, today: list[CalendarEvent]) -> None:
        all_day = [event for event in today if event.all_day]
        chips = [event.title or DASH for event in all_day[:CHIP_CAP]]
        self.all_day_row.setVisible(bool(chips))
        self.all_day_chips = self._set_chips(self.all_day_chips_layout, chips, tone="ok")

    def _fill_list(
        self,
        listing: QListWidget,
        rows: list[tuple[str, str, str]],
        empty: QLabel,
        empty_key: str,
        *,
        filtered: bool = True,
    ) -> None:
        listing.clear()
        for text, tip, event_id in rows:
            item = QListWidgetItem(text)
            item.setToolTip(tip)
            item.setData(Qt.ItemDataRole.UserRole, event_id)
            listing.addItem(item)
        listing.setVisible(bool(rows))
        empty.setText(i18n.t(empty_key, self._language))
        # A search that matched nothing in this pane is already reported by the
        # one search line; "No events in the last 7 days" would be a lie.
        empty.setVisible(not rows and not (filtered and self._query and self.events))

    def _render_past(self, events: list[CalendarEvent], start: datetime, entries=None) -> None:
        rows = []
        for event in past_events(events, start) if entries is None else entries:
            when = event.start.astimezone()
            text = f"{_day_text(when)} · {_hm(when)}\n{event.title or DASH}"
            tip = self._event_tip(event)
            rows.append((text, tip, event.id))
        _show_value(self.past_count, str(len(rows)) if rows else DASH)
        self._fill_list(self.past_list, rows, self.past_empty, "hudcal.empty_past")

    def _render_upcoming(self, events: list[CalendarEvent], start: datetime, entries=None) -> None:
        rows = []
        for event in upcoming_events(events, start) if entries is None else entries:
            when = event.start.astimezone()
            if event.all_day:
                text = f"{_day_text(when)} · {i18n.t('hudcal.all_day', self._language)}\n{event.title or DASH}"
            else:
                text = f"{_day_text(when)} · {_hm(when)}–{_hm(event.end)}\n{event.title or DASH}"
            rows.append((text, self._event_tip(event), event.id))
        _show_value(self.upcoming_count, str(len(rows)) if rows else DASH)
        self._fill_list(self.upcoming_list, rows, self.upcoming_empty, "hudcal.empty_upcoming")

    def _render_prep(self, events: list[CalendarEvent], now: datetime) -> None:
        by_id = {event.id: event for event in events}
        items = prep(events, now)[:PREP_CAP]
        rows = []
        for item in items:
            source = by_id.get(item.id)
            text = i18n.t("hudcal.prep_item", self._language).format(
                time=_hm(item.start), title=item.title or DASH
            )
            if source is not None and source.location:
                text = f"{text} · {source.location}"
            rows.append((text, self._event_tip(source, item), item.id))
        _show_value(self.prep_count, str(len(rows)) if rows else DASH)
        self._fill_list(
            self.prep_list, rows, self.prep_empty, "hudcal.empty_prep", filtered=False
        )

    def open_event(self, event_id: str):
        """The plain details popup for one event. Read only: nothing to change here."""
        event = next((e for e in self.events if str(e.id) == str(event_id)), None)
        if event is None:
            return None
        language = self._language

        def t(key: str) -> str:
            return i18n.t(key, language)

        when = event.start.astimezone()
        hours = t("hudcal.all_day_word") if event.all_day else f"{_hm(when)}–{_hm(event.end)}"
        rows = [
            (t("hudcal.detail.when"), f"{_day_text(when)} · {hours}"),
            (t("hudcal.detail.where"), event.location),
            (t("hudcal.detail.calendar"), event.calendar),
            (t("hudcal.detail.notes"), " ".join(str(event.notes or "").split())[:600]),
        ]
        return details.open_details(
            self, event.title or t("hudcal.detail.untitled"), rows, language=language,
            fallback=lambda: self.upcoming_list,
        )

    def _event_tip(self, event: CalendarEvent | None, item=None) -> str:
        if event is None:
            if item is None:
                return ""
            return f"{item.title}\n{_hm(item.start)}–{_hm(item.end)}"
        lines = [event.title or DASH, f"{_hm(event.start)}–{_hm(event.end)}"]
        if event.location:
            lines.append(event.location)
        if event.notes:
            lines.append(" ".join(event.notes.split())[:300])
        return "\n".join(lines)

    def _render_conflicts(self, events: list[CalendarEvent], today: list[CalendarEvent], start: datetime) -> None:
        upcoming = upcoming_events(events, start)
        by_id = {event.id: event for event in [*today, *upcoming]}
        chips: list[str] = []
        tips: list[str] = []
        for first_id, second_id, minutes in conflicts([*today, *upcoming]):
            first, second = by_id.get(first_id), by_id.get(second_id)
            if first is None or second is None:
                continue
            day = _day_text(first.start)
            if first.start.astimezone().date() == start.date():
                text = i18n.t("hudcal.conflict", self._language).format(
                    first=first.title or DASH, second=second.title or DASH, minutes=minutes
                )
            else:
                text = i18n.t("hudcal.conflict_day", self._language).format(
                    day=day, first=first.title or DASH, second=second.title or DASH, minutes=minutes
                )
            chips.append(text)
            tips.append(f"{first.title or DASH}\n{second.title or DASH}")
            if len(chips) >= CHIP_CAP:
                break
        self.conflict_chips = self._set_chips(self.conflict_chips_layout, chips, tone="warn", tips=tips)
        self.conflict_empty.setText(i18n.t("hudcal.empty_conflicts", self._language))
        self.conflict_empty.setVisible(not chips)
        self.conflict_card.setVisible(bool(chips))  # no overlaps: nothing to show

    def _render_free(self, today: list[CalendarEvent], start: datetime) -> None:
        gaps = free_blocks(today, start, FREE_START_HOUR, FREE_END_HOUR, MIN_FREE_MINUTES)[:CHIP_CAP]
        chips = [
            i18n.t("hudcal.free_chip", self._language).format(
                start=_hm(begin), end=_hm(finish), minutes=minutes
            )
            for begin, finish, minutes in gaps
        ]
        self.free_chips = self._set_chips(self.free_chips_layout, chips, tone="ok")
        self.free_empty.setText(
            i18n.t("hudcal.empty_free", self._language).format(minutes=MIN_FREE_MINUTES)
        )
        self.free_empty.setVisible(not chips)

    def _set_chips(self, layout: QHBoxLayout, texts: list[str], *, tone: str, tips=None) -> list[QLabel]:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        chips: list[QLabel] = []
        for index, text in enumerate(texts):
            chip = QLabel(text)
            chip.setObjectName("hudPill")
            chip.setProperty("online", "false" if tone == "warn" else "true")
            chip.setContentsMargins(2, 0, 2, 0)
            if tips and index < len(tips):
                chip.setToolTip(tips[index])
            layout.addWidget(chip)
            chips.append(chip)
        layout.addStretch(1)
        return chips

    # -- language, theme, timers ------------------------------------------

    def _name_controls(self) -> None:
        """Every interactive control gets a name and a description, in the app language."""
        a11y.describe(
            self.refresh_button,
            i18n.t("hudcal.name.refresh", self._language),
            i18n.t("hudcal.desc.refresh", self._language),
        )
        for listing, name_key, desc_key in (
            (self.past_list, "hudcal.name.past", "hudcal.desc.past"),
            (self.upcoming_list, "hudcal.name.upcoming", "hudcal.desc.upcoming"),
            (self.prep_list, "hudcal.name.prep", "hudcal.desc.prep"),
        ):
            a11y.describe(
                listing,
                i18n.t(name_key, self._language),
                i18n.t(desc_key, self._language),
                focus=False,
            )
        self.setAccessibleName(i18n.t("hudcal.name.page", self._language))
        self.setAccessibleDescription(i18n.t("hudcal.desc.timeline", self._language))

    def set_language(self, language: str) -> None:
        """Retitle every static label and re-render the cached events."""
        self._language = i18n.normalize(language)
        self.brand.setText(i18n.t("hudcal.title", self._language))
        self.brand_sub.setText(i18n.t("hudcal.subtitle", self._language))
        self.refresh_button.setText(i18n.t("hudcal.refresh", self._language))
        self.refresh_button.setToolTip(i18n.t("hudcal.refresh_hint", self._language))
        self.today_kicker.setText(i18n.t("hudcal.today", self._language))
        self.past_kicker.setText(i18n.t("hudcal.past", self._language))
        self.upcoming_kicker.setText(i18n.t("hudcal.upcoming", self._language))
        self.prep_kicker.setText(i18n.t("hudcal.prep", self._language))
        self.conflict_kicker.setText(i18n.t("hudcal.conflicts", self._language))
        self.free_kicker.setText(i18n.t("hudcal.free", self._language))
        self.all_day_kicker.setText(i18n.t("hudcal.all_day", self._language))
        self.timeline.set_language(self._language)
        self._name_controls()
        if not self.error_label.isHidden():
            self.error_label.setText(
                i18n.t("hudcal.error", self._language).format(detail=self._error_detail)
            )
        if self._raw:
            self._render_events(self._raw)
        elif not self.events:
            self.empty_label.setText(i18n.t("hudcal.empty_today", self._language))

    def _sync_theme(self) -> None:
        """Follow a live theme switch (the host updates its name first)."""
        active = page_theme(self.window_ref)
        if active != self._theme:
            self.apply_theme(active)

    def apply_theme(self, theme: str | None = None) -> None:
        """Rebuild the HUD label sheet for a theme (painted widgets follow live)."""
        self._theme = page_theme(self.window_ref, theme)
        self.setStyleSheet(hud_qss(self._theme))
        search = getattr(self, "search", None)
        if search is not None:
            search.apply_theme(self._theme)
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        """The HUD canvas, in the page's theme (the blocks sit above it)."""
        painter = QPainter(self)
        try:
            paint_backdrop(painter, QRectF(self.rect()), paint_theme_of(self))
        except Exception as exc:  # noqa: BLE001 - a HUD must not crash the app
            log.warning("hud calendar backdrop error: %s: %s", type(exc).__name__, exc)
        finally:
            painter.end()

    def set_reduced_motion(self, on: bool) -> None:
        """The page has no animation; the method exists for the host's switch."""

    # -- timers ------------------------------------------------------------

    def _make_timer(self) -> None:
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(REFRESH_MS)
        self._refresh_timer.timeout.connect(self.refresh)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._sync_theme()
        if not self._refresh_timer.isActive():
            self._refresh_timer.start()
        self.refresh()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._refresh_timer.stop()
        super().hideEvent(event)


def build_page(
    window,
    provider: Callable[[], object] | None = None,
    now: Callable[[], datetime] | None = None,
    *,
    language: str | None = None,
) -> HudCalendarPage:
    """Build the calendar page for ``window`` (a HUD lane builder)."""
    if provider is None and getattr(window, "calendar_provider", None) is None:
        provider = _window_calendar(window)
    return HudCalendarPage(window, provider=provider, now=now, language=language)
