"""The Command Center page (row 2483): the HUD mockup, wired to real data.

Layout, left to right, as in ``docs/ui/hud-mockup.html``:

* top strip - brand, "AI CORE ONLINE" pill, local clock;
* left column - System health, Memory, CPU sparkline;
* centre - the user's own last words, painted orb, listening bars, LISTENING;
* right column - AI core, network, next up;
* bottom - Today's briefing (meetings/emails/tasks/reminders) and Live
  intelligence (CPU/MEM/NET/TEMP tiles).

The brand and the wake subtitle come from the configured assistant name
(``window.cfg`` -> ``app.name``, or a name the host injects), never from a
literal in this module (row 2511): rename the assistant and every HUD page
follows. The strip is :class:`~jarvis.ui.hud.HudHeader`, which places fixed
columns (brand | search | status | clock) and elides long status text, so no
column can overlap another at any window width.

The centre quote is the user talking, not the assistant (row 2499): it renders
``user_text`` from the payload - which a dashboard provider may carry, or which
the page fills from an injected ``last_user_message`` callable (see
:func:`_window_last_user_message`) - whitespace-collapsed, trimmed and capped at
:data:`USER_TEXT_LIMIT` characters. With no user text the row is blank and
hidden; the page never writes a line the user did not say.

Data arrives through an injected provider: a plain callable returning a dict
(the contract is :func:`payload_from_overview`'s output shape). The page never
calls it on the UI thread - every refresh runs on a daemon thread and comes
back through a Qt signal - so a slow calendar or a locked SQLite file can never
freeze the window. A missing provider, a raising provider, or a missing key all
render one em dash, never an invented number. Emails, tasks, network load and
temperature are read when ``overview()``/``system_snapshot()`` already carry
them (row 2496); a branch that reports neither keeps the dash, because this page
never starts a probe of its own.

The host window's HUD page is attached as ``window.hud_page`` so the app can
forward theme and Reduce-motion changes to it.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from typing import Any

from PySide6.QtCore import QEvent, QObject, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QComboBox,
    QDateTimeEdit,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .hud import (
    DASH,
    ElidedLabel,
    HudCard,
    HudHeader,
    HudMeter,
    hide_placeholder_labels,
    HudOrb,
    HudSparkline,
    HudStat,
    HudWave,
    agent_name,
    hud_qss,
    page_theme,
    paint_backdrop,
    paint_theme_of,
    qss_colour,
    wake_label,
)
from .hud_search import SearchBar, matches
from .memory_store import fact_count
from .voice_activity import STATE_TEXT, activity

log = logging.getLogger(__name__)

REFRESH_MS = 20_000  # data refresh while the page is visible
CLOCK_MS = 1_000
HISTORY = 40  # sparkline samples kept by the built-in provider
USER_TEXT_LIMIT = 160  # the quote row shows the user's words, never longer

BRIEFING_KEYS: tuple[str, ...] = ("meetings", "emails", "tasks", "reminders")
TELEMETRY_KEYS: tuple[str, ...] = ("cpu", "memory", "network", "temperature")

#: A briefing cell keeps room for a full caption ("REMINDERS", the longest,
#: needs ~91 px plus the cell's own padding); the caption elides only when a
#: cell is forced below this (row 2511).
BRIEFING_CELL_MIN = 108

#: The telemetry tiles are the narrow, secondary ones: "NETWORK" may elide
#: before a briefing caption ever does.
TELEMETRY_TILE_MIN = 64

#: The page width below which the top strip folds the brand to one line and
#: the telemetry freshness note steps out (row 2514). 835 px is the Command
#: Center inside a 1440-wide window with the rail and the 340 px chat dock
#: open - the width the evidence screenshot was taken at.
NARROW_WIDTH = 900

#: A host may expose a palette opener under one of these names; the first
#: callable wins. ``palette_controller`` (the desktop window's Cmd+K handle) is
#: the last resort, opened and then given the typed text.
PALETTE_OPENERS: tuple[str, ...] = (
    "open_command_palette",
    "show_command_palette",
    "open_palette",
)


# ---------------------------------------------------------------------------
# provider contract
# ---------------------------------------------------------------------------


def _number(value) -> float | None:
    """A finite float, or None (bools are not numbers here)."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _clean_dashes(value: Any) -> Any:
    """Replace em-dash placeholders with None so nothing renders as a fake value."""
    if isinstance(value, dict):
        return {key: _clean_dashes(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_dashes(item) for item in value]
    if isinstance(value, str) and value == DASH:
        return None
    return value


def _text(value) -> str:
    if value is None:
        return DASH
    text = str(value).strip()
    return text or DASH


def _user_text(value) -> str:
    """The user's own words: whitespace collapsed, trimmed, capped.

    Capped at :data:`USER_TEXT_LIMIT`. Only a string counts. A number, a
    mapping or ``None`` is not something the user said, so it renders as an
    empty row (hidden) - never as text the page made up (row 2499).
    """
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())[:USER_TEXT_LIMIT]


def _percent(value, digits: int = 0) -> str:
    number = _number(value)
    if number is None:
        return DASH
    return f"{number:.{digits}f}%"


def _count(value) -> str:
    number = _number(value)
    return DASH if number is None else f"{int(round(number)):,}"


def _pick_count(source, *keys: str) -> float | None:
    """A count from a bare number or from a collector mapping.

    ``dashboard_data`` may report a count as a number or as ``{"unread": 3}``
    depending on the lane that added it; both shapes are read here so this page
    never has to force one collector's shape on another. ``None`` when neither
    holds a finite number - the page then renders a dash, never a made-up zero.
    """
    number = _number(source)
    if number is not None:
        return number
    mapping = _mapping(source)
    for key in keys:
        number = _number(mapping.get(key))
        if number is not None:
            return number
    return None


def _size_gb(value) -> str:
    number = _number(value)
    return DASH if number is None else f"{number:g} GB"


def _seconds(value) -> str:
    number = _number(value)
    return DASH if number is None else f"{number:g} s"


def _degrees(value) -> str:
    number = _number(value)
    return DASH if number is None else f"{round(number)}\u00b0"


def payload_from_overview(
    overview: dict | None,
    system: dict | None = None,
    history: list[float] | None = None,
    user_text: str | None = None,
) -> dict:
    """Map ``DashboardData.overview()`` + ``system_snapshot()`` to the HUD shape.

    Deterministic and side-effect free except for the rolling CPU history the
    caller owns (the built-in provider keeps one list so the sparkline has a
    real shape). Anything the collectors do not know stays None -> the page
    renders a dash.

    ``user_text`` is the last thing the user said. An explicit argument wins;
    otherwise an ``overview["user_text"]`` a richer dashboard lane may carry is
    used. Neither means the quote row stays blank and hidden (row 2499).
    """
    overview = _mapping(overview)
    system = _mapping(system)
    status = _mapping(overview.get("status"))
    memory = _mapping(overview.get("memory"))
    reminders = _mapping(overview.get("reminders"))
    calendar = _mapping(overview.get("calendar"))
    media = _mapping(overview.get("media"))
    browser = _mapping(overview.get("browser"))

    collectors = (memory, reminders, calendar, media, browser)
    healthy = sum(1 for item in collectors if not item.get("error"))
    health = round(100.0 * healthy / len(collectors))
    health_state = "OPTIMAL" if health == 100 else ("DEGRADED" if health >= 60 else "ATTENTION")

    cpu_fraction = _number(system.get("cpu"))
    mem_fraction = _number(system.get("mem"))
    cpu_pct = None if cpu_fraction is None else max(0.0, min(1.0, cpu_fraction)) * 100.0
    mem_pct = None if mem_fraction is None else max(0.0, min(1.0, mem_fraction)) * 100.0
    samples = history if history is not None else []
    if cpu_pct is not None:
        samples.append(round(cpu_pct, 1))
        del samples[:-HISTORY]

    llm = _mapping(status.get("llm"))
    online = bool(llm) or None
    model = DASH
    if llm:
        model = " · ".join(
            part for part in (_text(llm.get("profile")), _text(llm.get("model"))) if part != DASH
        ) or DASH

    events = calendar.get("events") or []
    first = events[0] if events and isinstance(events[0], dict) else {}
    when = str(first.get("start") or "")
    next_time = when[11:16] if len(when) >= 16 else DASH
    next_title = _text(first.get("title"))

    pending = _number(reminders.get("pending"))
    meetings_today = _number(calendar.get("today_count"))

    # Counts a richer dashboard_data lane may add (row 2496). A branch without
    # them keeps the dash: the page never invents a zero it did not read.
    emails = _pick_count(overview.get("emails"), "unread", "count", "total")
    tasks = _pick_count(overview.get("tasks"), "pending", "open", "count", "total")

    # Live telemetry beyond CPU/RAM, only when the injected system dict carries
    # it. ``system_snapshot`` probes neither temperature nor the network, and
    # this provider starts no new collection to fill a tile (row 2496).
    network_load = _pick_count(system.get("network"), "requests", "percent", "load")
    if network_load is None:
        network_load = _number(system.get("network_requests"))
    temperature = None
    for key in ("temperature_c", "temp_c", "temperature"):
        temperature = _number(system.get(key))
        if temperature is not None:
            break
    if temperature is None:
        temperature = _number(_mapping(system.get("thermal")).get("temperature_c"))

    # The quote row is the user's own words, never a canned line (row 2499).
    # An injected last_user_message callable fills it when both are absent.
    said = _user_text(user_text) or _user_text(overview.get("user_text"))

    return {
        "health": health,
        "health_state": health_state,
        "memory": {"used_pct": mem_pct, "vector_gb": None, "facts": memory.get("facts")},
        "cpu": {"now_pct": cpu_pct, "history": list(samples)},
        "core": {"online": online, "model": model, "latency_s": None},
        "network": {"egress": _mapping(overview.get("network")).get("egress"), "requests": network_load, "temperature_c": temperature},
        "next_up": {"time": next_time, "title": next_title, "inbox": DASH if emails is None else emails},
        "briefing": {
            "meetings": meetings_today,
            "emails": emails,
            "tasks": tasks,
            "reminders": pending,
            "meetings_note": "No upcoming" if meetings_today in (0, None) else DASH,
            "emails_note": "Inbox clear" if emails == 0 else ("Unread" if emails else DASH),
            "tasks_note": "Nothing open" if tasks == 0 else ("Open" if tasks else DASH),
            "reminders_note": "Upcoming" if pending else DASH,
        },
        "telemetry": {
            "cpu": cpu_pct,
            "memory": mem_pct,
            "network": network_load,
            "temperature": temperature,
            "cpu_history": list(samples),
            "memory_history": [],
            "network_history": [],
            "temperature_history": [],
        },
        "user_text": said,
    }


def _window_last_user_message(window) -> Callable[[], str] | None:
    """The host's reader for the last thing the user said, or None.

    A host may expose ``hud_last_user_message()``. The desktop window already
    keeps the last question in ``_last_user_text``, so that attribute is read
    through a callable - read lazily, because it changes every turn and must
    never be bound at build time (row 2499).
    """
    if window is None:
        return None
    read = getattr(window, "hud_last_user_message", None)
    if callable(read):
        return read
    if hasattr(window, "_last_user_text"):
        return lambda: getattr(window, "_last_user_text", "")
    return None


def _palette_opener(window) -> Callable[[str], object] | None:
    """The host's way to open its command palette with typed text, or None.

    Three plain names are accepted first (``open_command_palette`` and
    friends), so a host can wire the field without importing this module. The
    desktop window instead exposes its Cmd+K handle through
    ``palette_controller()``; that path opens the palette and writes the query
    into its search field. Everything is duck-typed and lazy: a window without
    a palette simply returns None and the page filters its own tiles instead.
    """
    if window is None:
        return None
    for name in PALETTE_OPENERS:
        opener = getattr(window, name, None)
        if callable(opener):
            return opener
    controller_of = getattr(window, "palette_controller", None)
    if not callable(controller_of):
        return None
    controller = controller_of()
    if controller is None:
        return None  # the window has the seam but no palette installed

    def open_existing(text: str) -> bool:
        current = controller_of() or controller
        current.open()
        palette = getattr(current, "palette", None)
        search = getattr(palette, "search", None)
        if search is not None:
            search.setText(str(text))
        return True

    return open_existing


def _default_provider(window) -> Callable[[], dict] | None:
    """The real provider: ``hud_providers.command_overview`` when the host has data."""
    data = getattr(window, "data", None)
    if data is None or not callable(getattr(data, "overview", None)):
        return None
    from .. import hud_providers

    return lambda: hud_providers.command_overview(window)


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------


class _HudSignals(QObject):
    """Cross-thread hop: provider results land on the UI thread here."""

    ready = Signal(object)
    failed = Signal(str)
    quick_ok = Signal(str, str)
    quick_error = Signal(str, str)


class _FittingCaption(ElidedLabel):
    """A tile caption: the full word when it fits, its short form when it does not.

    Row 2514: ``MEMORY`` and ``NETWORK`` painted as chopped ``MEM…``/``NET…``
    in the narrow telemetry tiles. The caption now measures itself against the
    tile: it keeps the full word whenever the tile is wide enough, falls back
    to the explicit ``MEM``/``NET`` abbreviation when it is not, and always
    keeps the full word in the tooltip and the accessible name, so hovering
    or a screen reader still gets the whole label. When even the short form
    does not fit, the full word is elided with ``…`` - never cut silently.
    """

    def __init__(self, full: str, short: str, parent=None):
        super().__init__(full, parent)
        self._full_word = full
        self._short_word = short
        self.setToolTip(full)
        self.setAccessibleName(full)

    def full_text(self) -> str:
        """The whole label, regardless of the form currently painted."""
        return self._full_word

    def fit_text(self) -> None:
        available = max(0, self.contentsRect().width())
        if available <= 0:
            return
        metrics = self.fontMetrics()
        if metrics.horizontalAdvance(self._full_word) <= available:
            target = self._full_word
        elif metrics.horizontalAdvance(self._short_word) <= available:
            target = self._short_word
        else:  # neither word fits: elide the full one, with an ellipsis
            target = self._full_word
        if self.text() != target:
            ElidedLabel.setText(self, target)
        self.setToolTip(self._full_word)
        self.setAccessibleName(self._full_word)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self.fit_text()

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self.fit_text()


class ClickableLabel(QLabel):
    """A label that reports a click, for the health state and similar rows."""

    clicked = Signal()

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(18)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.clicked.emit()
        super().mouseDoubleClickEvent(event)


class QuickActionDialog(QDialog):
    """One quick action with an explicit confirmation button.

    The dialog *is* the confirmation the tool layer asks for (row 2600): the
    user types the values and presses a named button ("Assign task", "Create
    reminder", "Add event"). Cancelling or closing never calls the tool.
    """

    KINDS = ("assign", "reminder", "event")

    def __init__(
        self,
        kind: str,
        owners: Sequence[str] = (),
        calendars: Sequence[str] = (),
        parent=None,
    ):
        super().__init__(parent)
        if kind not in self.KINDS:
            raise ValueError(f"unknown quick action: {kind!r}")
        self.kind = kind
        self.setWindowTitle({"assign": "Assign task", "reminder": "New reminder", "event": "Add calendar event"}[kind])
        self.setMinimumWidth(440)
        self.setModal(True)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 16, 16, 12)
        outer.setSpacing(10)

        hint = QLabel(
            {
                "assign": "Pick a person and say what they should do.",
                "reminder": "What should I remind you about, and when?",
                "event": "Add an event to your calendar.",
            }[kind]
        )
        hint.setWordWrap(True)
        outer.addWidget(hint)

        self._error = QLabel("")
        self._error.setObjectName("hudDetail")
        self._error.setWordWrap(True)
        self._error.setStyleSheet(f"color: {qss_colour('amber')}; font-weight: 600;")
        self._error.setVisible(False)
        outer.addWidget(self._error)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        outer.addLayout(form)

        def row(label: str, widget: QWidget) -> QWidget:
            form.addRow(label, widget)  # QFormLayout makes the label the field's buddy
            widget.setAccessibleName(label)
            return widget

        def moment(hours: int = 0) -> QDateTimeEdit:
            edit = QDateTimeEdit(datetime.now().astimezone() + timedelta(days=1, hours=hours))
            edit.setDisplayFormat("dd MMM yyyy HH:mm")
            edit.setCalendarPopup(True)
            return edit

        if kind == "assign":
            self._task = row("Task", QLineEdit())
            self._owner = row("Person", QComboBox())
            self._owner.addItems([str(owner) for owner in owners] or ["(no roster)"])
            self._project = row("Project", QLineEdit())
            self._project.setPlaceholderText("Optional")
        elif kind == "reminder":
            self._text = row("Remind me to", QLineEdit())
            self._when = row("When", moment())
        else:
            self._title = row("Title", QLineEdit())
            self._start = row("Starts", moment())
            self._end = row("Ends", moment(hours=1))
            self._calendar = row("Calendar", QComboBox())
            self._calendar.addItems([str(name) for name in calendars] or ["(primary)"])

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        confirm = QPushButton(
            {"assign": "Assign task", "reminder": "Create reminder", "event": "Add event"}[kind]
        )
        confirm.setDefault(True)
        confirm.clicked.connect(self._on_accept)
        buttons.addWidget(cancel)
        buttons.addWidget(confirm)
        outer.addLayout(buttons)

    def _on_accept(self) -> None:
        values = self.values()
        if values.get("error"):
            self._error.setText(values["error"])
            self._error.setVisible(True)
            return
        self._result = values
        self.accept()

    def values(self) -> dict:
        """The typed values, or an ``{"error": ...}`` dict when invalid."""
        if self.kind == "assign":
            task = self._task.text().strip()
            if not task:
                return {"error": "Type the task you want assigned."}
            return {
                "task": task,
                "owner": self._owner.currentText(),
                "project": self._project.text().strip() or None,
            }
        if self.kind == "reminder":
            text = self._text.text().strip()
            if not text:
                return {"error": "Type what the reminder should say."}
            return {"text": text, "fire_at": self._when.dateTime().toPython()}
        title = self._title.text().strip()
        start = self._start.dateTime().toPython()
        end = self._end.dateTime().toPython()
        if not title:
            return {"error": "Type an event title."}
        if end <= start:
            return {"error": "The event must end after it starts."}
        return {
            "title": title,
            "start": start,
            "end": end,
            "calendar": self._calendar.currentText(),
        }


class EventsOffDialog(QDialog):
    """Said before the event form: adding events is off, offer to turn it on."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add calendar event")
        self.setMinimumWidth(360)
        self.setModal(True)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 16, 16, 12)
        outer.setSpacing(10)
        message = QLabel("Adding events is turned off.")
        message.setWordWrap(True)
        outer.addWidget(message)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        turn_on = QPushButton("Turn on")
        turn_on.setDefault(True)
        turn_on.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(turn_on)
        outer.addLayout(buttons)


class _TelemetryStat:
    """The two text labels of a telemetry tile (row 2514).

    The tile layout adds the labels directly (the sparkline is a sibling), so
    this is a small value holder rather than a widget. The caption fits the
    full word or its short form; the value elides with ``…`` instead of being
    clipped by a narrow tile.
    """

    def __init__(self, caption: str, short: str):
        self.caption_label = _FittingCaption(caption, short)
        self.value_label = ElidedLabel(DASH)
        self.value_label.setObjectName("hudTileValue")

    def set_value(self, text: str) -> None:
        self.value_label.setText(str(text))

    def value_text(self) -> str:
        return self.value_label.text()

    def caption_text(self) -> str:
        return self.caption_label.text()

    def caption_full_text(self) -> str:
        return self.caption_label.full_text()


class _CommandHeader(HudHeader):
    """The Command Center top strip with a brand block that always fits.

    Row 2514: in the 835 px page the two-line brand (6 px tracking, then the
    ``OS / COMMAND CENTER`` subtitle) ran out of its 160 px column and cut the
    subtitle. Below :data:`NARROW_WIDTH` the brand folds to one line,
    ``NAME · OS / COMMAND CENTER``; above it both stacked lines are measured
    and the brand column grows into the status column to hold them, so the
    block is never cut with a bare edge. The status pill keeps its own floor,
    and anything that still does not fit elides with ``…``.
    """

    BRAND_CAP = 300

    def __init__(self, search: QWidget, parent=None):
        super().__init__(search, parent)
        self._compact = False
        self.brand_line = ElidedLabel("", self.brand_box)
        self.brand_line.setObjectName("hudBrandLine")
        self.brand_line.hide()
        # brand | brand_sub | the compact one-liner, all centred in the column
        self.brand_box.layout().insertWidget(3, self.brand_line)

    # -- text --------------------------------------------------------------

    def set_brand_name(self, name: str) -> None:
        """Point the brand (and its one-line form) at the configured name."""
        upper = str(name).upper()
        self.brand.setText(upper)
        self.brand_line.setText(f"{upper} · OS / COMMAND CENTER")
        self._apply_compact(self._compact)
        if self.isVisible():
            self.layout_columns()

    def _apply_compact(self, compact: bool) -> None:
        compact = bool(compact)
        if compact == self._compact and self.brand_line.isVisible() == compact:
            return
        self._compact = compact
        self.brand.setVisible(not compact)
        self.brand_sub.setVisible(not compact)
        self.brand_line.setVisible(compact)

    # -- widths ------------------------------------------------------------

    def _brand_need(self) -> int:
        """The natural width of the brand block in its current form."""
        if self._compact:
            return self.brand_line.sizeHint().width()
        return max(self.brand.sizeHint().width(), self.brand_sub.sizeHint().width())

    def columns(self, width: int | None = None) -> dict[str, int]:
        """Column widths, with the brand column sized to its own text.

        The base strip is fixed-width arithmetic (brand | search | status |
        clock); this only lends the brand enough of the elastic status column
        to show both stacked lines, or the one-liner, without cutting them.
        """
        strip = self.width() if width is None else int(width)
        self._apply_compact(0 < strip < NARROW_WIDTH)
        widths = super().columns(width)
        cap = min(self.BRAND_CAP, max(self.BRAND_MIN, strip // 3))
        want = min(self._brand_need(), cap)
        if want > widths["brand"]:
            take = min(want - widths["brand"], max(0, widths["pill"] - self.PILL_MIN))
            widths["brand"] += take
            widths["pill"] -= take
        return widths


def _command_qss(theme: str | None = None) -> str:
    """The Command Center's own extra label rule, built from the palette.

    ``hud_qss`` is shared by every HUD page, so the one rule this page needs
    in the narrow layout lives here instead: the one-line brand shown below
    :data:`NARROW_WIDTH` (row 2514). Every colour comes from the shared HUD
    palette; no literal is spelled here.
    """
    c = lambda role: qss_colour(role, theme)  # noqa: E731 - terse by design
    return f"""
    QLabel#hudBrandLine {{
        color: {c('cyan')}; font-size: 12px; font-weight: 700; letter-spacing: 2px;
    }}
    """


class HudCommandPage(QWidget):
    """The Command Center: mockup layout, injected data, no blocking call."""

    def __init__(
        self,
        window=None,
        provider: Callable[[], dict] | None = None,
        last_user_message: Callable[[], str] | None = None,
    ):
        super().__init__()
        self.setObjectName("hudPage")
        self.window_ref = window
        self.agent_name = agent_name(window)
        self._theme = page_theme(window)
        self._provider = (
            provider
            or getattr(window, "hud_provider", None)
            or _default_provider(window)
        )
        self._last_user_message = last_user_message or _window_last_user_message(window)
        self._busy = False
        self._health_checks: list[dict] = []
        self._updated_at: datetime | None = None
        self._stale = False
        self._handlers = {
            "assign": getattr(window, "hud_assign_task", None) or self._default_assign,
            "reminder": getattr(window, "hud_add_reminder", None) or self._default_reminder,
            "event": getattr(window, "hud_add_event", None) or self._default_event,
        }
        self._signals = _HudSignals(self)
        self._signals.ready.connect(self.apply_payload)
        self._signals.failed.connect(self._on_provider_failed)
        self._signals.quick_ok.connect(self._on_quick_ok)
        self._signals.quick_error.connect(self._on_quick_error)
        self._make_timers()
        self._build()
        self._apply_identity()
        self.apply_theme()
        self._render({})
        self._tick_clock()

    # -- layout ------------------------------------------------------------

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(10)
        layout.addWidget(self._build_top_strip())
        layout.addLayout(self._build_main(), 1)
        layout.addLayout(self._build_bottom())

    def _build_top_strip(self) -> _CommandHeader:
        """Fixed columns (brand | search | pill | spacer | clock), row 2511.

        The strip owns the widths: brand, search, status and clock are placed
        by :class:`~jarvis.ui.hud.HudHeader`, never negotiated by a box layout,
        so two columns cannot land on top of each other at any window width.
        :class:`_CommandHeader` adds the narrow-window brand fold (row 2514).
        """
        self.search_bar = SearchBar(
            self,
            placeholder="Search tiles or commands…",
            on_change=self._on_search_change,
            on_submit=self._on_search_submit,
            accessible_name="Search Command Center",
            accessible_description=(
                "Filters the briefing and telemetry tiles by label; Enter opens "
                "the command palette with the typed text when the window has one."
            ),
        )
        self.header = _CommandHeader(self.search_bar, self)
        self.brand = self.header.brand
        self.brand_sub = self.header.brand_sub
        self.brand_line = self.header.brand_line
        self.pill = self.header.pill
        self.clock = self.header.clock
        self.clock_date = self.header.clock_date
        self.brand.setText(self.agent_name.upper())
        self.brand_sub.setText("OS / COMMAND CENTER")
        self.pill.setText(f"● AI CORE {DASH}")
        return self.header

    # -- identity ----------------------------------------------------------

    def _apply_identity(self) -> None:
        """The brand and the wake line come from the configured name (row 2511).

        ``window.cfg`` (or the host's injected name) is the only source: a HUD
        page never spells a product name itself, so renaming the assistant in
        Settings changes every page, the wake subtitle included. The header
        also folds the brand to one line when the page is narrow (row 2514).
        """
        name = self.agent_name
        self.header.set_brand_name(name)
        self.listening_sub.setText(wake_label(self.window_ref, name))

    def set_agent_name(self, name: str | None) -> None:
        """Point the page at another name (a host that renames without a reload)."""
        self.agent_name = agent_name(self.window_ref, name)
        self._apply_identity()

    def _column(self) -> tuple[QWidget, QVBoxLayout]:
        column = QWidget()
        column.setFixedWidth(250)
        body = QVBoxLayout(column)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(10)
        return column, body

    def _build_main(self) -> QHBoxLayout:
        main = QHBoxLayout()
        main.setSpacing(18)

        left_col, left = self._column()
        left.addWidget(self._build_health_card())
        left.addWidget(self._build_memory_card())
        left.addWidget(self._build_cpu_card())
        left.addStretch(1)
        main.addWidget(left_col, 0)

        main.addLayout(self._build_centre(), 1)

        right_col, right = self._column()
        right.addWidget(self._build_core_card())
        right.addWidget(self._build_network_card())
        right.addWidget(self._build_next_card())
        right.addStretch(1)
        main.addWidget(right_col, 0)
        return main

    def _row(self, caption: str) -> HudStat:
        return HudStat(
            caption,
            DASH,
            inline=True,
            caption_name="hudRowCaption",
            value_name="hudRowValue",
        )

    def _build_health_card(self) -> HudCard:
        card = HudCard()
        self.health_stat = HudStat("SYSTEM HEALTH", DASH)
        self.health_state = ClickableLabel(f"● {DASH}")
        self.health_state.setObjectName("hudOk")
        self.health_state.setToolTip("Click for every check and a plain fix hint")
        self.health_state.clicked.connect(self._show_health_details)
        self.health_meter = HudMeter()
        card.body.addWidget(self.health_stat)
        card.body.addWidget(self.health_state)
        card.body.addWidget(self.health_meter)
        card.body.addStretch(1)
        return card

    def _health_text(self) -> str:
        """The popover body: each failing/unknown check with its plain fix."""
        checks = list(self._health_checks or [])
        if not checks:
            return "No health checks have been read yet. Press Refresh to check this Mac."
        failing = [check for check in checks if check.get("ok") is False]
        unknown = [check for check in checks if check.get("ok") is None]
        passing = [check for check in checks if check.get("ok") is True]
        lines = [f"{len(passing)} of {len(checks)} checks passing."]
        if not failing and not unknown:
            return "\n".join(lines + ["", "Every check passed."])
        if failing:
            lines.append("")
            lines.append("Needs attention:")
            for check in failing:
                lines.append(f"• {check.get('label', 'Check')}: {check.get('detail') or 'not verified'}")
                hint = (check.get("hint") or "").strip()
                if hint:
                    lines.append(f"  Fix: {hint}")
        if unknown:
            lines.append("")
            lines.append("Not checked:")
            for check in unknown:
                lines.append(f"• {check.get('label', 'Check')}: {check.get('detail') or 'unknown'}")
                hint = (check.get("hint") or "").strip()
                if hint:
                    lines.append(f"  Fix: {hint}")
        return "\n".join(lines)

    def _show_health_details(self) -> None:
        from PySide6.QtWidgets import QPlainTextEdit

        dialog = QDialog(self)
        dialog.setWindowTitle("System health")
        dialog.setMinimumWidth(460)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(16, 16, 16, 12)
        layout.setSpacing(10)
        view = QPlainTextEdit(self._health_text())
        view.setReadOnly(True)
        view.setMaximumHeight(360)
        layout.addWidget(view, 1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(dialog.accept)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        dialog.exec()

    def _owner_names(self) -> list[str]:
        """Roster names for the owner picker, from the window's roster hook."""
        getter = getattr(self.window_ref, "hud_roster", None)
        if not callable(getter):
            return []
        try:
            rows = getter() or []
        except Exception as exc:  # noqa: BLE001 - an empty picker is still honest
            log.warning("hud roster failed: %s: %s", type(exc).__name__, exc)
            return []
        names: list[str] = []
        for row in rows:
            if isinstance(row, dict):
                name = row.get("name") or row.get("agent") or row.get("owner")
            else:
                name = (
                    getattr(row, "name", None)
                    or getattr(row, "agent", None)
                    or getattr(row, "owner", None)
                )
            if name:
                names.append(str(name))
        # stable order, no duplicates
        seen: set[str] = set()
        unique = []
        for name in names:
            if name not in seen:
                seen.add(name)
                unique.append(name)
        return unique

    def _calendar_names(self) -> list[str]:
        getter = getattr(self.window_ref, "hud_calendars", None)
        if not callable(getter):
            return []
        try:
            names = getter() or []
        except Exception as exc:  # noqa: BLE001
            log.warning("hud calendars failed: %s: %s", type(exc).__name__, exc)
            return []
        return [str(name) for name in names if name]

    def _events_allowed(self) -> bool:
        """True unless the config plainly says adding events is off."""
        store = getattr(self.window_ref, "store", None)
        if store is None:
            return True  # a host without settings: the tool's own refusal still applies
        try:
            calendar = store.merged().get("calendar") or {}
        except Exception as exc:  # noqa: BLE001 - the add itself reports a broken config
            log.warning("hud calendar settings unreadable: %s: %s", type(exc).__name__, exc)
            return True
        return bool(calendar.get("enabled")) and bool(calendar.get("add_event"))

    def _offer_events_on(self) -> bool:
        """Ask to turn event adding on; True once it is saved."""
        if EventsOffDialog(self).exec() != QDialog.DialogCode.Accepted:
            return False
        result = self.window_ref.store.save({"calendar.enabled": True, "calendar.add_event": True})
        if not result.get("ok"):
            log.warning("hud could not turn events on: %s", result.get("error"))
            self.quick_error.setText("I couldn't turn that on. Please try it in Settings.")
            self.quick_error.setVisible(True)
            return False
        reload_settings = getattr(self.window_ref, "reload_settings", None)
        if callable(reload_settings):
            reload_settings()
        return True

    def _run_quick_action(self, kind: str) -> None:
        if kind == "event" and not self._events_allowed() and not self._offer_events_on():
            return
        owners = self._owner_names() if kind == "assign" else []
        calendars = self._calendar_names() if kind == "event" else []
        dialog = QuickActionDialog(kind, owners, calendars, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        if values.get("error"):
            self.quick_error.setText(values["error"])
            self.quick_error.setVisible(True)
            self._tell_window(values["error"], bad=True)
            return
        handler = self._handlers.get(kind)
        if handler is None:
            self.quick_error.setText("That action is not wired in this build.")
            self.quick_error.setVisible(True)
            return

        def work() -> None:
            try:
                message = handler(values)
            except Exception as exc:  # noqa: BLE001 - a failed action is a toast, not a crash
                self._emit_quick(kind, False, f"{type(exc).__name__}: {exc}")
                return
            self._emit_quick(kind, True, str(message))

        self._busy = True
        threading.Thread(target=work, name=f"jarvis-hud-quick-{kind}", daemon=True).start()

    def _emit_quick(self, kind: str, ok: bool, detail: str) -> None:
        try:
            if ok:
                self._signals.quick_ok.emit(kind, detail)
            else:
                self._signals.quick_error.emit(kind, detail)
        except RuntimeError:  # the page was deleted while the tool ran
            pass

    def _on_quick_ok(self, kind: str, message: str) -> None:
        self._busy = False
        self.quick_error.setVisible(False)
        try:
            self._toast.show_message("Done", message)
        except RuntimeError:
            pass  # the toast widget was already deleted
        self._tell_window(message, bad=False)
        refresh = getattr(getattr(self.window_ref, "panels", {}).get("hud-calendar"), "refresh", None)
        if kind == "event" and callable(refresh):
            refresh()

    def _on_quick_error(self, kind: str, detail: str) -> None:
        self._busy = False
        label = {
            "assign": "Assign task failed",
            "reminder": "New reminder failed",
            "event": "Add calendar event failed",
        }.get(kind, "Action failed")
        self.quick_error.setText(f"{label}: {detail}")
        self.quick_error.setVisible(True)
        self._tell_window(f"{label}. Please try again.", bad=True, raw=detail)

    def _tell_window(self, text: str, *, bad: bool, raw: str = "") -> None:
        """The dialog was opened from another page: say the result there."""
        banner = getattr(self.window_ref, "show_banner", None)
        if self.isVisible() or not callable(banner):
            return
        if raw:
            log.warning("hud quick action failed: %s", raw)
        banner(text, bad)
        QTimer.singleShot(6000, self.window_ref.hide_banner)

    def _default_assign(self, values: dict) -> str:
        from ..team_bridge import TeamBridge

        bridge = TeamBridge(timeout_s=10)
        assignment = bridge.assign(values["owner"], values["task"], values.get("project"))
        owner = (
            getattr(assignment, "owner", None)
            or getattr(assignment, "agent", None)
            or values["owner"]
        )
        return f"Assigned “{values['task']}” to {owner}"

    def _config(self):
        """The app config for write actions, from the host (never a default path)."""
        from ..config import JarvisConfig

        path = getattr(self.window_ref, "config_path", None)
        if not path:
            raise RuntimeError("No config path is available for this action.")
        return JarvisConfig.load(path)

    def _default_reminder(self, values: dict) -> str:
        from ..reminders import ReminderStore

        cfg = self._config()
        db_path = (cfg.raw.get("tools") or {}).get("reminders_db")
        store = ReminderStore(db_path or "~/.jarvis/reminders.db")
        store.add(values["text"], values["fire_at"])
        return f"Reminder set for {values['fire_at']:%a %d %b %Y %H:%M}"

    def _default_event(self, values: dict) -> str:
        from ..calendar import (
            CalendarCreateRequest,
            CalendarManager,
            build_calendar_backend,
        )

        cfg = self._config()
        calendar_cfg = cfg.raw.get("calendar") or {}
        backend = build_calendar_backend(calendar_cfg)
        if backend is None:
            raise RuntimeError("calendar is disabled in config (set calendar.enabled: true)")
        manager = CalendarManager(
            backend, add_event_enabled=bool(calendar_cfg.get("add_event"))
        )
        calendar = "" if values["calendar"] in ("(primary)", "") else values["calendar"]
        event = manager.add_event(
            CalendarCreateRequest(
                title=values["title"],
                # The dialog returns naive local times; the request needs an offset.
                start=values["start"].astimezone(),
                end=values["end"].astimezone(),
                calendar=calendar,
            )
        )
        return f"Created “{event.title}” on {event.calendar or 'the default calendar'}"

    def _set_updated(self, text: str, *, stale: bool = False) -> None:
        self.updated.setText(text)
        self._updated_at = datetime.now().astimezone()
        self._stale = stale

    def _tick_freshness(self) -> None:
        if self._updated_at is None:
            return
        seconds = int((datetime.now().astimezone() - self._updated_at).total_seconds())
        if seconds < 60:
            ago = "just now"
        elif seconds < 3600:
            ago = f"{seconds // 60} m ago"
        else:
            ago = f"{seconds // 3600} h ago"
        if self._stale:
            self.updated.setText(f"● UNAVAILABLE · updated {ago}")
        else:
            self.updated.setText(f"● UPDATED {ago}")

    def _build_memory_card(self) -> HudCard:
        card = HudCard()
        kicker = QLabel("MEMORY")
        kicker.setObjectName("hudKicker")
        self.memory_used = self._row("Used")
        self.memory_meter = HudMeter()
        self.memory_index = self._row("Vector index")
        self.memory_facts = self._row("Facts")
        card.body.addWidget(kicker)
        card.body.addWidget(self.memory_used)
        card.body.addWidget(self.memory_meter)
        card.body.addSpacing(4)
        card.body.addWidget(self.memory_index)
        card.body.addWidget(self.memory_facts)
        card.body.addStretch(1)
        return card

    def _build_cpu_card(self) -> HudCard:
        card = HudCard()
        kicker = QLabel("CPU USAGE")
        kicker.setObjectName("hudKicker")
        self.cpu_now = self._row("Now")
        self.cpu_spark = HudSparkline()
        card.body.addWidget(kicker)
        card.body.addWidget(self.cpu_now)
        card.body.addWidget(self.cpu_spark, 1)
        return card

    def _build_centre(self) -> QVBoxLayout:
        centre = QVBoxLayout()
        centre.setSpacing(8)
        self.quote = QLabel("")
        self.quote.setObjectName("hudQuote")
        self.quote.setWordWrap(True)
        self.quote.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Nothing said yet: an empty row, hidden. Never a placeholder line.
        self.quote.setVisible(False)
        centre.addWidget(self.quote)

        self.orb = HudOrb(300)
        self.orb.set_reduced_motion(bool(getattr(self.window_ref, "_reduce_motion", False)))
        centre.addWidget(self.orb, 1, Qt.AlignmentFlag.AlignHCenter)

        self.wave = HudWave(12)
        self.listening_label = QLabel(STATE_TEXT["idle"][0].upper())
        self.listening_label.setObjectName("hudListen")
        self.listening_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.listening_sub = QLabel(wake_label(self.window_ref, self.agent_name))
        self.listening_sub.setObjectName("hudListenSub")
        self.listening_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        centre.addWidget(self.wave, 0, Qt.AlignmentFlag.AlignHCenter)
        centre.addWidget(self.listening_label)
        centre.addWidget(self.listening_sub)
        return centre

    def _build_core_card(self) -> HudCard:
        card = HudCard()
        self.core_stat = HudStat("AI CORE STATUS", DASH, value_name="hudBigOn")
        self.core_wave = HudWave(10, colour="teal")
        self.core_model = self._row("Model")
        self.core_latency = self._row("Latency")
        card.body.addWidget(self.core_stat)
        card.body.addWidget(self.core_wave)
        card.body.addSpacing(2)
        card.body.addWidget(self.core_model)
        card.body.addWidget(self.core_latency)
        card.body.addStretch(1)
        return card

    def _build_network_card(self) -> HudCard:
        card = HudCard()
        kicker = QLabel("NETWORK")
        kicker.setObjectName("hudKicker")
        self.net_egress = self._row("Egress")
        self.net_requests = self._row("Requests")
        self.net_temp = self._row("Temperature")
        card.body.addWidget(kicker)
        card.body.addWidget(self.net_egress)
        card.body.addWidget(self.net_requests)
        card.body.addWidget(self.net_temp)
        card.body.addStretch(1)
        return card

    def _build_next_card(self) -> HudCard:
        card = HudCard()
        kicker = QLabel("NEXT UP")
        kicker.setObjectName("hudKicker")
        self.next_time = self._row("Next")
        self.next_title = self._row("Event")
        self.next_inbox = self._row("Inbox")
        card.body.addWidget(kicker)
        card.body.addWidget(self.next_time)
        card.body.addWidget(self.next_title)
        card.body.addWidget(self.next_inbox)
        card.body.addStretch(1)
        return card

    def _build_bottom(self) -> QVBoxLayout:
        from .toast import Toast

        wrapper = QVBoxLayout()
        wrapper.setSpacing(6)
        self.quick_error = QLabel("")
        self.quick_error.setObjectName("hudDetail")
        self.quick_error.setWordWrap(True)
        self.quick_error.setVisible(False)
        wrapper.addWidget(self.quick_error)
        self._toast = Toast(self)
        actions = QHBoxLayout()
        actions.setSpacing(8)
        for label, kind in (
            ("Assign task", "assign"),
            ("New reminder", "reminder"),
            ("Add calendar event", "event"),
        ):
            button = QPushButton(label)
            button.setObjectName("ghost")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _checked=False, k=kind: self._run_quick_action(k))
            actions.addWidget(button)
            setattr(self, f"quick_{kind}", button)
        actions.addStretch(1)
        self.retry_button = QPushButton("Retry")
        self.retry_button.setObjectName("ghost")
        self.retry_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.retry_button.setVisible(False)
        self.retry_button.clicked.connect(self.refresh)
        actions.addWidget(self.retry_button)
        wrapper.addLayout(actions)
        self.search_empty = QLabel("")
        self.search_empty.setObjectName("hudDetail")
        self.search_empty.setVisible(False)
        wrapper.addWidget(self.search_empty)
        strip = QHBoxLayout()
        strip.setSpacing(14)

        briefing_card = HudCard()
        header = QHBoxLayout()
        header.setSpacing(8)
        # The title is the elastic one: "TODAY'S BRIEFING" elides with '…'
        # before "VIEW ALL ›" gives up a single glyph (row 2514).
        self.briefing_kicker = ElidedLabel("TODAY’S BRIEFING")
        self.briefing_kicker.setObjectName("hudSectionKicker")
        self.briefing_link = QLabel("VIEW ALL ›")
        self.briefing_link.setObjectName("hudLink")
        self.briefing_link.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        header.addWidget(self.briefing_kicker, 1)
        header.addWidget(self.briefing_link, 0)
        briefing_card.body.addLayout(header)

        cells = QHBoxLayout()
        cells.setSpacing(10)
        self.briefing: dict[str, HudStat] = {}
        self.briefing_cells: dict[str, QFrame] = {}
        for key, caption in (
            ("meetings", "MEETINGS"),
            ("emails", "EMAILS"),
            ("tasks", "TASKS"),
            ("reminders", "REMINDERS"),
        ):
            cell = QFrame()
            cell.setObjectName("hudCell")
            cell.setMinimumWidth(BRIEFING_CELL_MIN)
            body = QVBoxLayout(cell)
            body.setContentsMargins(8, 8, 8, 8)
            body.setSpacing(2)
            stat = HudStat(
                caption,
                DASH,
                caption_name="hudCellCaption",
                value_name="hudCellValue",
                detail_name="hudCellDetail",
                stretch=False,
                elide=True,
            )
            stat.caption_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            stat.value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            stat.detail_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            body.addWidget(stat)
            cells.addWidget(cell, 1)
            self.briefing[key] = stat
            self.briefing_cells[key] = cell
        briefing_card.body.addLayout(cells)
        strip.addWidget(briefing_card, 3)

        telemetry_card = HudCard()
        tele_header = QHBoxLayout()
        tele_header.setSpacing(8)
        self.telemetry_kicker = ElidedLabel("LIVE INTELLIGENCE")
        self.telemetry_kicker.setObjectName("hudSectionKicker")
        self.telemetry_kicker.setMinimumWidth(120)
        self.updated = ElidedLabel(f"● {DASH}")
        self.updated.setObjectName("hudUpdated")
        self.updated.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        # The freshness line is the secondary one: it takes the slack and, on
        # a page narrower than NARROW_WIDTH, steps out entirely so the
        # section title always keeps its words (row 2514).
        tele_header.addWidget(self.telemetry_kicker, 0)
        tele_header.addWidget(self.updated, 1)
        telemetry_card.body.addLayout(tele_header)

        tiles = QHBoxLayout()
        tiles.setSpacing(10)
        self.telemetry: dict[str, _TelemetryStat] = {}
        self.telemetry_cells: dict[str, QFrame] = {}
        self.telemetry_sparks: dict[str, HudSparkline] = {}
        for key, caption, short, colour in (
            ("cpu", "CPU", "CPU", "teal"),
            ("memory", "MEMORY", "MEM", "teal"),
            ("network", "NETWORK", "NET", "teal"),
            ("temperature", "TEMP", "TEMP", "teal"),
        ):
            tile = QFrame()
            tile.setObjectName("hudTile")
            tile.setMinimumWidth(TELEMETRY_TILE_MIN)
            body = QVBoxLayout(tile)
            body.setContentsMargins(8, 8, 8, 8)
            body.setSpacing(2)
            stat = _TelemetryStat(caption, short)
            spark = HudSparkline(colour=colour)
            spark.setFixedHeight(26)
            body.addWidget(stat.caption_label)
            body.addWidget(stat.value_label)
            body.addWidget(spark)
            tiles.addWidget(tile, 1)
            self.telemetry[key] = stat
            self.telemetry_cells[key] = tile
            self.telemetry_sparks[key] = spark
        telemetry_card.body.addLayout(tiles)
        strip.addWidget(telemetry_card, 2)
        wrapper.addLayout(strip)
        return wrapper

    # -- data --------------------------------------------------------------

    def provider(self):
        return self._provider

    def set_provider(self, provider: Callable[[], dict] | None) -> None:
        self._provider = provider

    def set_last_user_message(self, read: Callable[[], str] | None) -> None:
        """Point the quote row at another reader (None: show nothing)."""
        self._last_user_message = read

    def refresh(self) -> None:
        """Start one background read; a second call while busy is a no-op."""
        provider = self._provider
        if provider is None or self._busy:
            return
        self._busy = True
        thread = threading.Thread(
            target=self._collect, args=(provider,), name="jarvis-hud-refresh", daemon=True
        )
        thread.start()

    def _collect(self, provider: Callable[[], dict]) -> None:
        try:
            payload = provider()
        except Exception as exc:  # noqa: BLE001 - one bad collector is a dash, not a crash
            self._emit(self._signals.failed, f"{type(exc).__name__}: {exc}")
            return
        if not isinstance(payload, dict):
            self._emit(self._signals.failed, "provider returned no dict")
            return
        # One fact count everywhere: the same list the Memory page shows.
        facts = fact_count(self.window_ref)
        if facts is not None:
            payload = {**payload, "memory": {**_mapping(payload.get("memory")), "facts": facts}}
        self._emit(self._signals.ready, self._with_user_text(payload))

    def _read_last_user_message(self) -> str:
        """The user's last words from the injected reader (this thread, not the UI)."""
        read = self._last_user_message
        if read is None:
            return ""
        try:
            return _user_text(read())
        except Exception as exc:  # noqa: BLE001 - a missing quote is a hidden row
            log.warning("hud last_user_message failed: %s: %s", type(exc).__name__, exc)
            return ""

    def _with_user_text(self, payload: dict) -> dict:
        """Fill the quote row from the reader when the payload carries no words.

        Runs on the refresh thread, so a reader that touches a conversation
        store or a file never blocks the window.
        """
        if _user_text(payload.get("user_text")):
            return payload
        said = self._read_last_user_message()
        if not said:
            return payload
        payload = dict(payload)
        payload["user_text"] = said
        return payload

    @staticmethod
    def _emit(signal, value) -> None:
        try:
            signal.emit(value)
        except RuntimeError:  # the page was deleted while the provider ran
            pass

    def _on_provider_failed(self, message: str) -> None:
        self._busy = False
        log.warning("hud provider failed: %s", message)
        self._stale = True
        self._updated_at = datetime.now().astimezone()
        self.quick_error.setText(f"Data unavailable: {message} — press Retry to try again.")
        self.quick_error.setVisible(True)
        self.retry_button.setVisible(True)
        self.updated.setText("● UNAVAILABLE")

    def apply_payload(self, payload: dict | None) -> None:
        """Render one provider payload (also the test entry point)."""
        self._busy = False
        self._stale = False
        checks = payload.get("health_checks") if isinstance(payload, dict) else None
        self._health_checks = list(checks) if isinstance(checks, list) else []
        self._render(_mapping(payload))
        self._set_updated("● UPDATED JUST NOW")
        self.retry_button.setVisible(False)
        self.quick_error.setVisible(False)

    # -- search ------------------------------------------------------------

    def search_query(self) -> str:
        """The text the field currently holds (trimmed; ``""`` means no filter)."""
        return self._search_query

    def _palette_opener(self) -> Callable[[str], object] | None:
        return _palette_opener(self.window_ref)

    def _on_search_change(self, text: str) -> None:
        self.apply_search(text)

    def apply_search(self, text: object) -> None:
        """Live behaviour: filter the tiles unless a palette opener takes over.

        A window with a command palette owns the query (the field is the way
        in); a window without one gets the local label filter. Both paths are
        view-only - no provider is read, so typing never refreshes the page.
        """
        self._search_query = " ".join(str(text or "").split())
        if self._palette_opener() is not None:
            self._show_all_tiles()
            return
        self._filter_tiles(self._search_query)

    def _on_search_submit(self, text: str) -> None:
        query = " ".join(str(text or "").split())
        opener = self._palette_opener()
        if opener is not None and query:
            try:
                handled = opener(query)
            except Exception as exc:  # noqa: BLE001 - a broken palette is not a page crash
                log.warning("hud command palette opener failed: %s: %s", type(exc).__name__, exc)
                handled = False
            if handled is not False:
                self._show_all_tiles()
                return
        self._filter_tiles(query)

    def _tile_widgets(self) -> list[tuple[QFrame, str]]:
        rows = [
            (self.briefing_cells[key], self.briefing[key].caption_text())
            for key in BRIEFING_KEYS
        ]
        rows.extend(
            (self.telemetry_cells[key], self.telemetry[key].caption_full_text())
            for key in TELEMETRY_KEYS
        )
        return rows

    def _show_all_tiles(self) -> None:
        for frame, _label in self._tile_widgets():
            frame.setVisible(True)
        self.search_empty.setText("")
        self.search_empty.setVisible(False)

    def _filter_tiles(self, text: str) -> None:
        query = " ".join(str(text or "").split())
        shown = 0
        for frame, label in self._tile_widgets():
            visible = not query or matches(query, label)
            frame.setVisible(visible)
            shown += 1 if visible else 0
        empty = bool(query) and not shown
        self.search_empty.setText("No tiles match." if empty else "")
        self.search_empty.setVisible(empty)

    def _set_tone(self, label: QLabel, tone: str | None) -> None:
        if tone:
            label.setProperty("tone", tone)
        else:
            label.setProperty("tone", "")
        style = label.style()
        style.unpolish(label)
        style.polish(label)

    def _render(self, data: dict) -> None:
        # Legacy payloads used dashes for "no source"; treat them as missing so
        # no page ever shows an em dash in place of a value.
        data = _clean_dashes(data)
        health = _number(data.get("health"))
        if health is None:
            self.health_stat.set_value("")
            self.health_stat.setVisible(False)
        else:
            self.health_stat.set_value(_percent(health))
            self.health_stat.setVisible(True)
        state = _text(data.get("health_state"))
        if not state or state == DASH:
            self.health_state.setText("● NO DATA")
        else:
            self.health_state.setText(f"● {state}")
        self._set_tone(self.health_state, None if state == "OPTIMAL" else "warn")
        self.health_meter.set_fraction(None if health is None else health / 100.0)

        checks = data.get("health_checks")
        if isinstance(checks, list):
            self._health_checks = list(checks)

        memory = _mapping(data.get("memory"))
        used = _number(memory.get("used_pct"))
        self.memory_used.set_value(_percent(used) if used is not None else "")
        self.memory_used.setVisible(used is not None)
        self.memory_meter.set_fraction(None if used is None else used / 100.0)
        index_gb = _number(memory.get("vector_gb"))
        self.memory_index.set_value(_size_gb(index_gb) if index_gb is not None else "")
        self.memory_index.setVisible(index_gb is not None)
        if index_gb is None:
            self.memory_index.set_value("")
        facts = _number(memory.get("facts"))
        self.memory_facts.set_value(_count(facts) if facts is not None else "")
        self.memory_facts.setVisible(facts is not None)
        if facts is None:
            self.memory_facts.set_value("")

        cpu = _mapping(data.get("cpu"))
        now = _number(cpu.get("now_pct"))
        self.cpu_now.set_value(_percent(now) if now is not None else "")
        self.cpu_now.setVisible(now is not None)
        self.cpu_spark.set_values(cpu.get("history") or [])

        core = _mapping(data.get("core"))
        online = core.get("online")
        if online is True:
            self.core_stat.set_value("ONLINE")
            self.pill.setText("● AI CORE ONLINE · ALL SYSTEMS NOMINAL")
            self.pill.setProperty("online", "true")
        elif online is False:
            self.core_stat.set_value("OFFLINE")
            self.pill.setText("● AI CORE OFFLINE")
            self.pill.setProperty("online", "false")
        else:
            self.core_stat.set_value("")
            self.core_stat.setVisible(False)
            self.pill.setText("● AI CORE NO DATA")
            self.pill.setProperty("online", "false")
        self._set_tone(self.core_stat.value_label, "warn" if online is False else None)
        style = self.pill.style()
        style.unpolish(self.pill)
        style.polish(self.pill)
        self.core_wave.set_active(online is True)
        model = _text(core.get("model"))
        self.core_model.set_value(model)
        self.core_model.setVisible(bool(model))
        if not model:
            self.core_model.set_value("")
        latency = _number(core.get("latency_s"))
        self.core_latency.set_value(_seconds(latency) if latency is not None else "")
        self.core_latency.setVisible(latency is not None)
        if latency is None:
            self.core_latency.set_value("")

        network = _mapping(data.get("network"))
        egress = network.get("egress")
        egress = "" if egress is None else _text(egress)
        self.net_egress.set_value(egress)
        self.net_egress.setVisible(bool(egress))
        if not egress:
            self.net_egress.set_value("")
        self._set_tone(
            self.net_egress.value_label, "ok" if egress.lower() == "local only" else None
        )
        requests = _number(network.get("requests"))
        self.net_requests.set_value(_count(requests) if requests is not None else "")
        self.net_requests.setVisible(requests is not None)
        if requests is None:
            self.net_requests.set_value("")
        temperature = _number(network.get("temperature_c"))
        self.net_temp.set_value(_degrees(temperature) if temperature is not None else "")
        self.net_temp.setVisible(temperature is not None)

        nxt = _mapping(data.get("next_up"))
        next_time = _text(nxt.get("time"))
        next_title = _text(nxt.get("title"))
        next_inbox = _number(nxt.get("inbox"))
        self.next_time.set_value(next_time)
        self.next_time.setVisible(bool(next_time))
        self.next_title.set_value(next_title)
        self.next_title.setVisible(bool(next_title))
        if not next_title:
            self.next_title.set_value("")
        self.next_inbox.set_value(_count(next_inbox) if next_inbox is not None else "")
        self.next_inbox.setVisible(next_inbox is not None)
        if next_inbox is None:
            self.next_inbox.set_value("")

        said = _user_text(data.get("user_text"))
        self.quote.setText(f"“{said}”" if said else "")
        self.quote.setVisible(bool(said))

        briefing = _mapping(data.get("briefing"))
        any_briefing = False
        for key, stat in self.briefing.items():
            value = _number(briefing.get(key))
            note = _text(briefing.get(f"{key}_note"))
            if value is None:
                self.briefing_cells[key].setVisible(False)
                stat.set_value("")
                stat.set_detail("")
                continue
            any_briefing = True
            self.briefing_cells[key].setVisible(True)
            stat.set_value(_count(value))
            stat.set_detail(note)
        self.briefing_kicker.setText(
            "TODAY’S BRIEFING" if any_briefing else "TODAY’S BRIEFING · NO SOURCES ON THIS MAC"
        )

        telemetry = _mapping(data.get("telemetry"))
        any_telemetry = False
        for key in TELEMETRY_KEYS:
            if key == "network":
                raw = _number(telemetry.get("network"))
                if raw is None:
                    raw = _number(telemetry.get("requests"))
                value: float | None = raw
                text = _count(value) if value is not None else ""
            elif key == "temperature":
                value = _number(telemetry.get("temperature"))
                text = _degrees(value) if value is not None else ""
            else:
                value = _number(telemetry.get(key))
                text = _percent(value) if value is not None else ""
            if value is None:
                self.telemetry_cells[key].setVisible(False)
                self.telemetry_sparks[key].setVisible(False)
                self.telemetry[key].set_value("")
                continue
            any_telemetry = True
            self.telemetry_cells[key].setVisible(True)
            self.telemetry_sparks[key].setVisible(True)
            self.telemetry[key].set_value(text)
            self.telemetry_sparks[key].set_values(telemetry.get(f"{key}_history") or [])
        self.telemetry_kicker.setText(
            "LIVE INTELLIGENCE" if any_telemetry else "LIVE INTELLIGENCE · NO SOURCES ON THIS MAC"
        )
        # Any row still holding the placeholder disappears (QA sweep D3).
        hide_placeholder_labels(self)

    # -- clock + timers ----------------------------------------------------

    def _tick_clock(self) -> None:
        self.listening_label.setText(STATE_TEXT[activity(self.window_ref)][0].upper())
        now = datetime.now().astimezone()
        self.clock.setText(now.strftime("%H:%M"))
        self.clock_date.setText(now.strftime("%a %d %b · %Z"))

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._sync_freshness()

    def _sync_freshness(self) -> None:
        """The freshness note is the first thing a narrow page gives up (row 2514).

        Hiding it below :data:`NARROW_WIDTH` hands the whole telemetry header
        back to "LIVE INTELLIGENCE", so the title is never cut; at 835 px -
        the docked window's page - the two could not share the card.
        """
        self.updated.setVisible(self.width() >= NARROW_WIDTH)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._sync_theme()
        self._sync_freshness()
        self._tick_clock()
        if not self._clock_timer.isActive():
            self._clock_timer.start()
        if not self._refresh_timer.isActive():
            self._refresh_timer.start()
        self.refresh()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._clock_timer.stop()
        self._refresh_timer.stop()
        super().hideEvent(event)

    def _make_timers(self) -> None:
        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(CLOCK_MS)
        self._clock_timer.timeout.connect(self._tick_clock)
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(REFRESH_MS)
        self._refresh_timer.timeout.connect(self.refresh)
        self._fresh_timer = QTimer(self)
        self._fresh_timer.setInterval(30_000)
        self._fresh_timer.timeout.connect(self._tick_freshness)

    # -- backdrop + theme --------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        """The mockup canvas: base, radial glow, faint 48 px grid.

        Painted by the page (not left transparent) so the semi-transparent
        cards and the orb's halo composite against a known backdrop, in either
        theme, wherever the page is mounted. The theme is the page's own
        resolved name, so a light window never paints the navy canvas.
        """
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        paint_backdrop(painter, QRectF(self.rect()), paint_theme_of(self))
        painter.end()

    def _sync_theme(self) -> None:
        """Follow a live theme switch (the host updates its name first)."""
        active = page_theme(self.window_ref)
        if active != self._theme:
            self.apply_theme(active)

    def apply_theme(self, theme: str | None = None) -> None:
        """Rebuild the HUD label sheet for a theme (painted widgets follow live)."""
        self._theme = page_theme(self.window_ref, theme)
        self.setStyleSheet(hud_qss(self._theme) + _command_qss(self._theme))
        search = getattr(self, "search_bar", None)
        if search is not None:
            search.apply_theme(self._theme)
        self.update()

    def set_reduced_motion(self, on: bool) -> None:
        self.orb.set_reduced_motion(on)
        self.wave.set_reduced_motion(on)
        self.core_wave.set_reduced_motion(on)


def build_page(window, provider: Callable[[], dict] | None = None) -> QWidget:
    """Build Home for ``window`` (``desktop_qt._build_hud``): the orb screen."""
    from .home_page import HomePage

    return HomePage(window, provider)


def build_dashboard_page(
    window,
    provider: Callable[[], dict] | None = None,
    last_user_message: Callable[[], str] | None = None,
) -> HudCommandPage:
    """Build the system dashboard (the former Command Center, for Advanced users).

    It never takes over ``window.hud_page``: that name stays with Home.

    With no injected provider the page reads :mod:`jarvis.hud_providers`, so
    the telemetry rows come from real collectors (system_info, the memory index,
    the inbox count, the audit log) and the health popover lists real checks.
    """
    if provider is None and window is not None:
        if getattr(window, "hud_provider", None) is None and getattr(window, "data", None) is not None:
            from .. import hud_providers

            provider = lambda: hud_providers.command_overview(window)  # noqa: E731
    return HudCommandPage(window, provider=provider, last_user_message=last_user_message)
