"""HUD scheduler page (row 2495): the job dashboard as a read-only screen.

Data is one :func:`jarvis.job_dashboard.snapshot` of the scheduler database -
read through a ``mode=ro`` connection by the model, never by this page. The
page only renders the snapshot: summary tiles, the jobs table (name, what,
schedule, enabled chip, next/last run, last status, last error as a tooltip),
the newest runs and a failing panel. A missing database is not an error: the
snapshot carries a ``reason`` and the page shows a plain hint instead.

The provider (``job_dashboard.snapshot`` by default) runs on a worker thread
and comes back through a Qt signal, so a locked SQLite file cannot freeze the
window. Every colour is a role from :mod:`jarvis.ui.design` (through
:mod:`jarvis.ui.hud`); this module holds no colour literal. Text follows the
app language (en / hi_en) and the table, lists, tiles and button are named for
a screen reader.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import datetime, timezone

from PySide6.QtCore import QObject, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import i18n, job_dashboard
from ..scheduler import DEFAULT_DB
from . import a11y, details
from .hud import (
    DASH,
    HudCard,
    HudStat,
    hide_placeholder_labels,
    hud_colour,
    hud_qss,
    page_theme,
    paint_backdrop,
    paint_theme_of,
)
from .hud_search import SearchBar, matches
from .schedule_words import schedule_words

log = logging.getLogger(__name__)

PAGE_KEY = "hud-jobs"
NAV_LABEL = "Scheduler"
NAV_SUBTITLE = "Jobs, runs and failures"

SEARCH_PLACEHOLDER = "Search jobs\u2026"
SEARCH_NAME = "Search jobs"
SEARCH_DESCRIPTION = "Filter job rows and recent runs."
SEARCH_NO_MATCH = "No matches for {query}."

REFRESH_MS = 30_000
TABLE_CAP = 50
RECENT_CAP = 20
FAILING_CAP = 10
ERROR_CHARS = 120

FAILED_STATUSES = frozenset({"failed", "error"})
SUCCESS_STATUSES = frozenset({"ok", "success"})
SKIPPED_STATUSES = frozenset({"skipped", "missed"})

TILE_KEYS: tuple[tuple[str, str], ...] = (
    ("jobs", "hudjobs.tile.jobs"),
    ("enabled", "hudjobs.tile.enabled"),
    ("success", "hudjobs.tile.success"),
    ("failure", "hudjobs.tile.failure"),
    ("skipped", "hudjobs.tile.skipped"),
    ("failing", "hudjobs.tile.failing"),
)

COLUMN_KEYS: tuple[str, ...] = (
    "hudjobs.col.name",
    "hudjobs.col.what",
    "hudjobs.col.schedule",
    "hudjobs.col.enabled",
    "hudjobs.col.next",
    "hudjobs.col.last",
    "hudjobs.col.status",
    "hudjobs.col.error",
)

COL_NAME, COL_WHAT, COL_SCHEDULE, COL_ENABLED, COL_NEXT, COL_LAST, COL_STATUS, COL_ERROR = range(8)


# ---------------------------------------------------------------------------
# formatting (pure, deterministic on the host's local zone)
# ---------------------------------------------------------------------------


def _moment(value) -> datetime | None:
    """A stored timestamp as an aware datetime, or None when it is missing or bad."""
    text = str(value or "").strip()
    if not text:
        return None
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment


def time_text(value, *, with_day: bool = False) -> str:
    """A stored timestamp in the local zone, or one em dash."""
    moment = _moment(value)
    if moment is None:
        return DASH
    pattern = "%a %d %b · %H:%M" if with_day else "%H:%M"
    return moment.astimezone().strftime(pattern)


def duration_text(value) -> str:
    """Milliseconds as a short duration (``450 ms``, ``1.2 s``), or one em dash."""
    try:
        milliseconds = int(value)
    except (TypeError, ValueError):
        return DASH
    if milliseconds < 0:
        return DASH
    if milliseconds < 1000:
        return f"{milliseconds} ms"
    return f"{milliseconds / 1000:.1f} s"


def status_text(status, language: str | None = None) -> str:
    """A stored status, translated when the catalog knows it."""
    raw = str(status or "").strip()
    if not raw:
        return DASH
    key = f"hudjobs.status.{raw.lower()}"
    text = i18n.t(key, language)
    return raw if text == key else text


def status_role(status) -> str:
    """The HUD colour role for a status (never a literal)."""
    lowered = str(status or "").strip().lower()
    if lowered in SUCCESS_STATUSES:
        return "teal"
    if lowered in FAILED_STATUSES:
        return "amber"
    if lowered in SKIPPED_STATUSES:
        return "dim"
    return "text"


def _card_value(card, name: str, default=""):
    """One field from a ``JobCard`` or a plain dict (injected fakes may use either)."""
    if isinstance(card, dict):
        return card.get(name, default)
    return getattr(card, name, default)


def _count_text(value) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return DASH


def _summary_value(summary: dict, key: str) -> str:
    if not isinstance(summary, dict) or key not in summary:
        return DASH
    return _count_text(summary.get(key))


def _brief(value, limit: int = ERROR_CHARS) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


class _Signals(QObject):
    ready = Signal(object)
    failed = Signal(str)
    ran = Signal(str, object)


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------


class HudJobsPage(QWidget):
    """The scheduler dashboard: summary tiles, jobs table, recent runs, failing panel."""

    def __init__(
        self,
        window=None,
        provider: Callable[[], object] | None = None,
        db_path=DEFAULT_DB,
        *,
        language: str | None = None,
    ):
        super().__init__()
        self.setObjectName("hudPage")
        self.window_ref = window
        self._theme = page_theme(window)
        self.db_path = db_path
        self._provider = provider or getattr(window, "jobs_provider", None) or self._default_provider(db_path)
        self._language = i18n.normalize(language or getattr(window, "language", None))
        self._busy = False
        self._data: dict | None = None
        self._error_detail = ""
        self._reason_detail = ""
        self._query = ""  # the search field's current query ("" = show everything)
        self._job_matches = 0
        self._recent_matches = 0
        self._shown: list = []  # the table rows, in order (for the details popup)
        self.backend = None  # None = the window's Schedules backend
        self.threaded = True
        self._signals = _Signals(self)
        self._signals.ready.connect(self.apply_snapshot)
        self._signals.failed.connect(self._on_provider_failed)
        self._signals.ran.connect(self._on_ran)
        self._make_timer()
        self._build()
        self._name_controls()
        self.apply_theme()
        self._render(None)
        if window is not None:
            try:
                window.hud_jobs_page = self
            except AttributeError:  # a frozen/foreign host: the page still works
                pass

    # -- provider ----------------------------------------------------------

    @staticmethod
    def _default_provider(db_path) -> Callable[[], dict]:
        """The real provider: one read-only snapshot of ``db_path``."""

        def collect() -> dict:
            return job_dashboard.snapshot(db_path)

        return collect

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
        self._set_updated(i18n.t("hudjobs.loading", self._language))
        self.error_label.setVisible(False)
        threading.Thread(
            target=self._collect, args=(provider,), name="jarvis-hud-jobs", daemon=True
        ).start()

    def _collect(self, provider: Callable[[], object]) -> None:
        try:
            payload = provider()
        except Exception as exc:  # noqa: BLE001 - one bad provider is a plain line, not a crash
            self._emit(self._signals.failed, f"{type(exc).__name__}: {exc}")
            return
        if not isinstance(payload, dict):
            self._emit(self._signals.failed, "provider returned no snapshot")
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
        log.warning("hud jobs provider failed: %s", message)
        self.error_label.setText(i18n.t("hudjobs.error", self._language).format(detail=message))
        self.error_label.setVisible(True)
        self._set_updated(DASH)
        self._update_search_note(self._data or {})

    def apply_snapshot(self, payload) -> None:
        """Render one ``job_dashboard.snapshot`` payload (also the test entry point)."""
        self._busy = False
        if not isinstance(payload, dict):
            self._on_provider_failed("provider returned no snapshot")
            return
        self._data = payload
        self._error_detail = ""
        self.error_label.setVisible(False)
        self._render(payload)
        # A tile without data disappears instead of showing a bare dash or a
        # fabricated zero (QA sweep D3).
        hide_placeholder_labels(self)
        self._set_updated(i18n.t("hudjobs.updated", self._language))

    def apply_payload(self, payload) -> None:
        """``hud_command``-style name for :meth:`apply_snapshot`."""
        self.apply_snapshot(payload)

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
        self.hint = QLabel(i18n.t("hudjobs.missing", self._language))
        self.hint.setObjectName("hudDetail")
        self.hint.setWordWrap(True)
        self.hint.setVisible(False)
        root.addWidget(self.hint)
        self.reason_label = QLabel("")
        self.reason_label.setObjectName("hudDetail")
        self.reason_label.setWordWrap(True)
        self.reason_label.setVisible(False)
        root.addWidget(self.reason_label)
        self.error_label = QLabel("")
        self.error_label.setObjectName("hudDetail")
        self.error_label.setWordWrap(True)
        self.error_label.setVisible(False)
        root.addWidget(self.error_label)
        self.action_label = QLabel("")
        self.action_label.setObjectName("hudDetail")
        self.action_label.setWordWrap(True)
        self.action_label.setVisible(False)
        root.addWidget(self.action_label)
        self.summary_box = QWidget()
        summary = self._build_summary()
        summary.setContentsMargins(0, 0, 0, 0)
        self.summary_box.setLayout(summary)
        root.addWidget(self.summary_box)
        root.addLayout(self._build_body(), 1)

    def _build_top(self) -> QHBoxLayout:
        strip = QHBoxLayout()
        strip.setSpacing(12)
        brand_box = QVBoxLayout()
        brand_box.setSpacing(1)
        self.brand = QLabel(i18n.t("hudjobs.title", self._language))
        self.brand.setObjectName("hudBrand")
        self.brand_sub = QLabel(i18n.t("hudjobs.subtitle", self._language))
        self.brand_sub.setObjectName("hudBrandSub")
        brand_box.addWidget(self.brand)
        brand_box.addWidget(self.brand_sub)
        self.brand.setVisible(False)  # the window header already names the page
        self.brand_sub.setVisible(False)
        strip.addLayout(brand_box)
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
        self.refresh_button = QPushButton(i18n.t("hudjobs.refresh", self._language))
        self.refresh_button.setObjectName("ghost")
        self.refresh_button.setToolTip(i18n.t("hudjobs.refresh_hint", self._language))
        self.refresh_button.clicked.connect(self.refresh)
        strip.addWidget(self.refresh_button)
        self.updated = QLabel(DASH)
        self.updated.setObjectName("hudUpdated")
        self.updated.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.updated.setVisible(False)
        strip.addWidget(self.updated)
        return strip

    def _build_summary(self) -> QHBoxLayout:
        strip = QHBoxLayout()
        strip.setSpacing(10)
        self.summary_kicker = QLabel(i18n.t("hudjobs.summary", self._language))
        self.summary_kicker.setObjectName("hudSectionKicker")
        strip.addWidget(self.summary_kicker)
        self.tiles: dict[str, HudStat] = {}
        for key, caption_key in TILE_KEYS:
            tile = QFrame()
            tile.setObjectName("hudTile")
            body = QVBoxLayout(tile)
            body.setContentsMargins(10, 8, 10, 8)
            body.setSpacing(2)
            stat = HudStat(
                i18n.t(caption_key, self._language),
                DASH,
                caption_name="hudTileKicker",
                value_name="hudTileValue",
                stretch=False,
            )
            body.addWidget(stat.caption_label)
            body.addWidget(stat.value_label)
            strip.addWidget(tile, 1)
            self.tiles[key] = stat
        return strip

    def _build_body(self) -> QVBoxLayout:
        body = QVBoxLayout()
        body.setSpacing(10)
        body.addWidget(self._build_jobs_card(), 1)
        strip = QHBoxLayout()
        strip.setSpacing(12)
        self.recent_card = self._build_recent_card()
        self.failing_card = self._build_failing_card()
        strip.addWidget(self.recent_card, 1)
        strip.addWidget(self.failing_card, 1)
        body.addLayout(strip)
        body.addStretch(0)  # takes the room when there is no table to show
        self._body = body
        return body

    def _build_jobs_card(self) -> HudCard:
        card = HudCard()
        header = QHBoxLayout()
        header.setSpacing(8)
        self.jobs_kicker = QLabel(i18n.t("hudjobs.jobs", self._language))
        self.jobs_kicker.setObjectName("hudSectionKicker")
        self.jobs_count = QLabel(DASH)
        self.jobs_count.setObjectName("hudDetail")
        header.addWidget(self.jobs_kicker)
        header.addStretch(1)
        header.addWidget(self.jobs_count)
        card.body.addLayout(header)

        self.table = QTableWidget(0, len(COLUMN_KEYS))
        self.jobs_table = self.table
        self.table.setHorizontalHeaderLabels([i18n.t(key, self._language) for key in COLUMN_KEYS])
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        self.table.setAlternatingRowColors(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setMinimumHeight(190)
        self.table.setHorizontalScrollMode(QTableWidget.ScrollMode.ScrollPerPixel)
        self.table.verticalHeader().setDefaultSectionSize(38)
        header_view = self.table.horizontalHeader()
        header_view.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        for column in (COL_NAME, COL_SCHEDULE):
            header_view.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        for column, width in (
            (COL_ENABLED, 86),
            (COL_NEXT, 146),
            (COL_LAST, 110),
            (COL_STATUS, 92),
            (COL_ERROR, 160),
        ):
            self.table.setColumnWidth(column, width)
        header_view.setMinimumSectionSize(50)
        # The full instruction, the last run and the error text are in the details
        # popup (the error also in the Failing panel).
        for column in (COL_WHAT, COL_LAST, COL_ERROR):
            self.table.setColumnHidden(column, True)
        details.activatable(self.table, self.open_job)
        card.body.addWidget(self.table, 1)
        self.jobs_empty = QLabel(i18n.t("hudjobs.empty_jobs", self._language))
        self.jobs_empty.setObjectName("hudDetail")
        self.jobs_empty.setWordWrap(True)
        self.jobs_empty.setVisible(False)
        card.body.addWidget(self.jobs_empty)
        self.cap_note = QLabel("")
        self.cap_note.setObjectName("hudDetail")
        self.cap_note.setVisible(False)
        card.body.addWidget(self.cap_note)
        return card

    def _build_recent_card(self) -> HudCard:
        card = HudCard()
        header = QHBoxLayout()
        header.setSpacing(8)
        self.recent_kicker = QLabel(i18n.t("hudjobs.recent", self._language))
        self.recent_kicker.setObjectName("hudSectionKicker")
        self.recent_count = QLabel(DASH)
        self.recent_count.setObjectName("hudDetail")
        header.addWidget(self.recent_kicker)
        header.addStretch(1)
        header.addWidget(self.recent_count)
        card.body.addLayout(header)
        self.recent_list = QListWidget()
        self.recent_runs = self.recent_list
        self.recent_list.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        self.recent_list.setWordWrap(True)
        self.recent_list.setResizeMode(QListView.ResizeMode.Adjust)
        self.recent_list.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.recent_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.recent_list.setMinimumHeight(120)
        card.body.addWidget(self.recent_list, 1)
        self.recent_empty = QLabel(i18n.t("hudjobs.empty_recent", self._language))
        self.recent_empty.setObjectName("hudDetail")
        self.recent_empty.setWordWrap(True)
        self.recent_empty.setVisible(False)
        card.body.addWidget(self.recent_empty)
        return card

    def _build_failing_card(self) -> HudCard:
        card = HudCard()
        header = QHBoxLayout()
        header.setSpacing(8)
        self.failing_kicker = QLabel(i18n.t("hudjobs.failing", self._language))
        self.failing_kicker.setObjectName("hudSectionKicker")
        self.failing_count = QLabel(DASH)
        self.failing_count.setObjectName("hudDetail")
        header.addWidget(self.failing_kicker)
        header.addStretch(1)
        header.addWidget(self.failing_count)
        card.body.addLayout(header)
        self.failing_list = QListWidget()
        self.failing_jobs = self.failing_list
        self.failing_list.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        self.failing_list.setWordWrap(True)
        self.failing_list.setResizeMode(QListView.ResizeMode.Adjust)
        self.failing_list.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.failing_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.failing_list.setMinimumHeight(72)
        card.body.addWidget(self.failing_list, 1)
        self.failing_empty = QLabel(i18n.t("hudjobs.empty_failing", self._language))
        self.failing_empty.setObjectName("hudDetail")
        self.failing_empty.setWordWrap(True)
        self.failing_empty.setVisible(False)
        card.body.addWidget(self.failing_empty)
        return card

    # -- rendering ---------------------------------------------------------

    def _render(self, data: dict | None) -> None:
        data = data if isinstance(data, dict) else {}
        if not data:
            self._job_matches = 0
            self._recent_matches = 0
            for stat in self.tiles.values():
                stat.set_value(DASH)
            self.jobs_count.setText(DASH)
            self.table.setRowCount(0)
            self.jobs_empty.setVisible(False)
            self.cap_note.setVisible(False)
            self.recent_list.clear()
            self.recent_list.setVisible(False)
            self.recent_empty.setVisible(False)
            self.recent_count.setText(DASH)
            self.failing_list.clear()
            self.failing_list.setVisible(False)
            self.failing_empty.setVisible(False)
            self.failing_count.setText(DASH)
            self.hint.setVisible(False)
            self.reason_label.setVisible(False)
            self._quieten(data)
            self._update_search_note(data)
            return
        cards = list(data.get("jobs") or [])
        recent = list(data.get("recent") or [])
        summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
        shown_cards = self._matching_jobs(cards)
        shown_recent = self._matching_runs(recent)
        self._job_matches = len(shown_cards)
        self._recent_matches = len(shown_recent)
        for key, stat in self.tiles.items():
            stat.set_value(_summary_value(summary, key))
        self.jobs_count.setText(_count_text(len(cards)))
        self._render_table(shown_cards)
        self._render_recent(shown_recent)
        self._render_failing(cards)  # the failing panel is its own view, unfiltered
        self._render_notes(data, cards)
        self._quieten(data)
        self._update_search_note(data)

    def _quieten(self, data: dict) -> None:
        """Draw only what has a value: no zero tiles or empty table before a
        first job, no dash counts, and unknown run counts are not shown as 0."""
        has_data = bool(data.get("jobs") or data.get("recent"))
        for widget in (self.summary_box, self.table, self.recent_card, self.failing_card):
            widget.setVisible(has_data)
        self._body.setStretch(0, 1 if has_data else 0)
        self._body.setStretch(self._body.count() - 1, 0 if has_data else 1)
        history = "history is unavailable" not in str(data.get("reason") or "")
        for key in ("success", "failure", "skipped"):
            self.tiles[key].value_label.parentWidget().setVisible(history)
        for label in (self.jobs_count, self.recent_count, self.failing_count):
            label.setVisible(has_data and label.text() != DASH)

    def _set_updated(self, text: str) -> None:
        self.updated.setText(text)
        self.updated.setVisible(text != DASH)

    def _matching_jobs(self, cards: list) -> list:
        """The job rows a query matches; every row when the field is empty."""
        if not self._query:
            return list(cards)
        return [card for card in cards if matches(self._query, *self._job_fields(card))]

    def _job_fields(self, card) -> tuple[str, ...]:
        error = str(_card_value(card, "last_error", "") or "").strip()
        enabled = _card_value(card, "enabled", False)
        return (
            str(_card_value(card, "name", "") or ""),
            str(_card_value(card, "what", "") or ""),
            self._schedule_text(card),
            status_text(_card_value(card, "last_status", ""), self._language),
            error,
            i18n.t("hudjobs.on" if enabled else "hudjobs.off", self._language),
        )

    def _matching_runs(self, recent: list) -> list:
        """The recent runs a query matches; every run when the field is empty."""
        if not self._query:
            return list(recent)
        return [entry for entry in recent if matches(self._query, *self._run_fields(entry))]

    def _run_fields(self, entry) -> tuple[str, ...]:
        when, name, status, detail, duration = self._recent_parts(entry)
        return (
            str(name or ""),
            status_text(status, self._language),
            str(detail or ""),
            time_text(when, with_day=True),
            duration_text(duration),
        )

    def _on_search(self, text: str) -> None:
        """Filter the table and the recent runs from the last snapshot."""
        query = " ".join(str(text or "").split())
        if query == self._query:
            return
        self._query = query
        self._render(self._data)

    def _update_search_note(self, data: dict) -> None:
        """One plain line when the query matches no job row and no recent run."""
        rows = list(data.get("jobs") or []) if isinstance(data, dict) else []
        recent = list(data.get("recent") or []) if isinstance(data, dict) else []
        show = (
            bool(self._query)
            and bool(rows or recent)
            and not self._job_matches
            and not self._recent_matches
            and not self._error_detail
        )
        self.search_note.setText(SEARCH_NO_MATCH.format(query=self._query) if show else "")
        self.search_note.setVisible(show)

    def _render_table(self, cards: list) -> None:
        shown = cards[:TABLE_CAP]
        self._shown = shown
        self.table.setRowCount(len(shown))
        for row, card in enumerate(shown):
            name = str(_card_value(card, "name", "") or "").strip() or DASH
            error = str(_card_value(card, "last_error", "") or "").strip()
            values = (
                name,
                str(_card_value(card, "what", "") or "").strip() or DASH,
                self._schedule_text(card) or DASH,
                "",
                time_text(_card_value(card, "next_run_at", ""), with_day=True),
                time_text(_card_value(card, "last_run_at", ""), with_day=True),
                status_text(_card_value(card, "last_status", ""), self._language),
                _brief(error) or DASH,
            )
            for column, text in enumerate(values):
                if column in (COL_NEXT, COL_LAST, COL_STATUS) and text == DASH:
                    text = ""  # not run yet: nothing to show
                if column == COL_ENABLED:
                    continue
                item = QTableWidgetItem(text)
                what = str(_card_value(card, "what", "") or "")
                if column == COL_NAME:
                    item.setToolTip("\n".join(part for part in (name, what, error) if part))
                else:
                    item.setToolTip(what if column == COL_WHAT else error)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                if column == COL_STATUS:
                    item.setForeground(hud_colour(status_role(_card_value(card, "last_status", "")), theme=self._theme))
                self.table.setItem(row, column, item)
            enabled = bool(_card_value(card, "enabled", False))
            chip = QLabel(i18n.t("hudjobs.on" if enabled else "hudjobs.off", self._language))
            chip.setObjectName("hudPill")
            chip.setProperty("online", "true" if enabled else "false")
            chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
            chip.setContentsMargins(2, 0, 2, 0)
            chip.setMinimumHeight(24)
            chip.setToolTip(self._schedule_text(card) or DASH)
            self.table.setCellWidget(row, COL_ENABLED, self._chip_holder(chip))
        total = len(cards)
        if total > len(shown):
            self.cap_note.setText(
                i18n.t("hudjobs.capped", self._language).format(shown=len(shown), total=total)
            )
            self.cap_note.setVisible(True)
        else:
            self.cap_note.setVisible(False)

    def _schedule_text(self, card) -> str:
        return schedule_words(
            _card_value(card, "schedule", ""), _card_value(card, "tz", ""), self._language
        )

    # -- details and actions ----------------------------------------------

    def open_job(self, row: int):
        """The plain details popup for one table row, with the real actions."""
        if not 0 <= row < len(self._shown):
            return None
        card = self._shown[row]
        language = self._language

        def t(key: str) -> str:
            return i18n.t(key, language)

        def value(name: str) -> str:
            return str(_card_value(card, name, "") or "").strip()

        def when(name: str) -> str:
            text = time_text(value(name), with_day=True)
            return "" if text == DASH else text

        enabled = bool(_card_value(card, "enabled", False))
        status = value("last_status")
        rows = [
            (t("hudjobs.col.what"), value("what")),
            (t("hudjobs.col.schedule"), self._schedule_text(card)),
            (t("hudjobs.col.enabled"), t("hudjobs.on_word" if enabled else "hudjobs.paused_word")),
            (t("hudjobs.col.next"), when("next_run_at") if enabled else ""),
            (t("hudjobs.col.last"), when("last_run_at")),
            (t("hudjobs.col.status"), status_text(status, language) if status else ""),
            (t("hudjobs.col.error"), _brief(value("last_error"), 300)),
        ]
        name = value("name")
        return details.open_details(
            self, name, rows, self._job_actions(value("job_id") or value("id"), name, enabled),
            language=language, fallback=lambda: self.table,
        )

    def _backend(self):
        panel = getattr(self.window_ref, "schedules_panel", None)
        return self.backend or getattr(panel, "backend", None)

    def _job_actions(self, job_id: str, name: str, enabled: bool) -> list:
        backend = self._backend()
        try:
            known = job_id and any(job.id == job_id for job in backend.list_jobs())
        except Exception as exc:  # noqa: BLE001 - no scheduler means no buttons
            log.warning("hud jobs: no scheduler for actions: %s", type(exc).__name__)
            return []
        if not known:
            return []

        def t(key: str) -> str:
            return i18n.t(key, self._language)

        def confirm(key: str) -> str:
            return t(key).format(name=name)

        return [
            details.Action(t("schedules.run_now"), lambda: self._run_job(job_id, name), confirm("hudjobs.confirm.run")),
            details.Action(
                t("schedules.pause" if enabled else "schedules.resume"),
                lambda: self._set_job_enabled(job_id, name, not enabled),
                confirm("hudjobs.confirm.pause" if enabled else "hudjobs.confirm.resume"),
            ),
        ]

    def _say(self, key: str, **values) -> None:
        self.action_label.setText(i18n.t(key, self._language).format(**values))
        self.action_label.setVisible(True)

    def _set_job_enabled(self, job_id: str, name: str, enabled: bool) -> None:
        try:
            self._backend().set_enabled(job_id, enabled)
        except Exception as exc:  # noqa: BLE001
            log.warning("hud jobs: pause/resume failed: %s", type(exc).__name__)
            self._say("hudjobs.change_failed", name=name)
            return
        self._say("schedules.resumed" if enabled else "schedules.paused", name=name)
        self.refresh()

    def _run_job(self, job_id: str, name: str) -> None:
        backend = self._backend()
        self._say("schedules.running", name=name)

        def work() -> None:
            try:
                result = backend.run_now(job_id)
            except Exception as exc:  # noqa: BLE001 - the thread must never raise into Qt
                log.warning("hud jobs: run failed: %s", type(exc).__name__)
                result = exc
            self._emit_ran(name, result)

        if self.threaded:
            threading.Thread(target=work, name="jarvis-hud-job-run", daemon=True).start()
        else:
            work()

    def _emit_ran(self, name: str, result: object) -> None:
        try:
            self._signals.ran.emit(name, result)
        except RuntimeError:  # the page was deleted while the job ran
            pass

    def _on_ran(self, name: str, result: object) -> None:
        status = getattr(result, "status", "")
        if status == "ok":
            self._say("schedules.run_ok", name=name)
        elif status == "skipped":
            self._say("schedules.run_skipped", name=name, reason=getattr(result, "skipped_reason", ""))
        else:
            error = type(result).__name__ if isinstance(result, Exception) else str(getattr(result, "error", ""))[:120]
            self._say("schedules.run_failed", name=name, error=error)
        self.refresh()

    @staticmethod
    def _chip_holder(chip: QLabel) -> QWidget:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(4, 2, 4, 2)
        row.setSpacing(0)
        row.addWidget(chip)
        return holder

    def _render_recent(self, recent: list) -> None:
        self.recent_list.clear()
        rows = recent[:RECENT_CAP]
        for entry in rows:
            when, name, status, detail, duration = self._recent_parts(entry)
            first_line = f"{time_text(when, with_day=True)} · {name or DASH}"
            second_line = f"{status_text(status, self._language)} · {duration_text(duration)}"
            if detail:
                second_line = f"{second_line} — {detail}"
            item = QListWidgetItem(f"{first_line}\n{second_line}")
            item.setToolTip(str(detail or ""))
            item.setForeground(hud_colour(status_role(status), theme=self._theme))
            self.recent_list.addItem(item)
        self.recent_count.setText(str(len(rows)) if rows else DASH)
        self.recent_list.setVisible(bool(rows))
        self.recent_empty.setText(i18n.t("hudjobs.empty_recent", self._language))
        # A query that matched nothing is already reported by the one search
        # line; "No runs yet" would describe the data, which is not empty.
        source_has_runs = bool((self._data or {}).get("recent"))
        self.recent_empty.setVisible(not rows and not (self._query and source_has_runs))

    @staticmethod
    def _recent_parts(entry) -> tuple:
        """A snapshot recent row (tuple/list) or a fake dict -> five loose fields."""
        if isinstance(entry, dict):
            return (
                entry.get("when", ""),
                entry.get("name", ""),
                entry.get("status", ""),
                entry.get("detail", ""),
                entry.get("duration", entry.get("duration_ms", 0)),
            )
        values = list(entry) if isinstance(entry, (list, tuple)) else [entry]
        values += [""] * (5 - len(values))
        return tuple(values[:5])

    def _render_failing(self, cards: list) -> None:
        failing = [
            card
            for card in cards
            if str(_card_value(card, "last_status", "") or "").strip().lower() in FAILED_STATUSES
        ]
        failing.sort(key=lambda card: str(_card_value(card, "last_run_at", "") or ""), reverse=True)
        shown = failing[:FAILING_CAP]
        self.failing_list.clear()
        for card in shown:
            name = str(_card_value(card, "name", "") or "").strip() or DASH
            error = str(_card_value(card, "last_error", "") or "").strip()
            item = QListWidgetItem(f"{name} — {_brief(error) or DASH}")
            item.setToolTip(error)
            self.failing_list.addItem(item)
        self.failing_count.setText(str(len(failing)) if failing else DASH)
        self.failing_list.setVisible(bool(shown))
        self.failing_empty.setText(i18n.t("hudjobs.empty_failing", self._language))
        self.failing_empty.setVisible(not shown)

    def _render_notes(self, data: dict, cards: list) -> None:
        reason = str(data.get("reason") or "").strip()
        missing = "not found" in reason and "database" in reason
        self._reason_detail = reason
        self.hint.setText(i18n.t("hudjobs.missing", self._language))
        self.hint.setVisible(missing)
        if reason and not missing:
            self.reason_label.setText(
                i18n.t("hudjobs.reason", self._language).format(reason=reason)
            )
            self.reason_label.setVisible(True)
        else:
            self.reason_label.setVisible(False)
        self.jobs_empty.setText(i18n.t("hudjobs.empty_jobs", self._language))
        self.jobs_empty.setVisible(not cards)

    # -- language, accessibility, theme -----------------------------------

    def _name_controls(self) -> None:
        a11y.describe(
            self.refresh_button,
            i18n.t("hudjobs.name.refresh", self._language),
            i18n.t("hudjobs.desc.refresh", self._language),
        )
        a11y.describe(
            self.table,
            i18n.t("hudjobs.name.table", self._language),
            i18n.t("hudjobs.desc.table", self._language),
            focus=False,
        )
        a11y.describe(
            self.table.horizontalHeader(),
            i18n.t("hudjobs.name.table", self._language),
            focus=False,
        )
        a11y.describe(
            self.table.verticalHeader(),
            i18n.t("hudjobs.name.table", self._language),
            focus=False,
        )
        a11y.describe(
            self.recent_list,
            i18n.t("hudjobs.name.recent", self._language),
            i18n.t("hudjobs.desc.recent", self._language),
            focus=False,
        )
        a11y.describe(
            self.failing_list,
            i18n.t("hudjobs.name.failing", self._language),
            i18n.t("hudjobs.desc.failing", self._language),
            focus=False,
        )
        self.setAccessibleName(i18n.t("hudjobs.name.page", self._language))
        self.setAccessibleDescription(i18n.t("hudjobs.desc.table", self._language))

    def set_language(self, language: str) -> None:
        """Retitle every static label and re-render the cached snapshot."""
        self._language = i18n.normalize(language)
        self.brand.setText(i18n.t("hudjobs.title", self._language))
        self.brand_sub.setText(i18n.t("hudjobs.subtitle", self._language))
        self.refresh_button.setText(i18n.t("hudjobs.refresh", self._language))
        self.refresh_button.setToolTip(i18n.t("hudjobs.refresh_hint", self._language))
        self.summary_kicker.setText(i18n.t("hudjobs.summary", self._language))
        self.jobs_kicker.setText(i18n.t("hudjobs.jobs", self._language))
        self.recent_kicker.setText(i18n.t("hudjobs.recent", self._language))
        self.failing_kicker.setText(i18n.t("hudjobs.failing", self._language))
        for key, caption_key in TILE_KEYS:
            self.tiles[key].set_caption(i18n.t(caption_key, self._language))
        self.table.setHorizontalHeaderLabels(
            [i18n.t(key, self._language) for key in COLUMN_KEYS]
        )
        self.jobs_empty.setText(i18n.t("hudjobs.empty_jobs", self._language))
        self.recent_empty.setText(i18n.t("hudjobs.empty_recent", self._language))
        self.failing_empty.setText(i18n.t("hudjobs.empty_failing", self._language))
        self.hint.setText(i18n.t("hudjobs.missing", self._language))
        self._name_controls()
        if not self.reason_label.isHidden() and self._reason_detail:
            self.reason_label.setText(
                i18n.t("hudjobs.reason", self._language).format(reason=self._reason_detail)
            )
        if self._data is not None:
            self._render(self._data)
        if not self.error_label.isHidden():
            self.error_label.setText(
                i18n.t("hudjobs.error", self._language).format(detail=self._error_detail)
            )

    def _sync_theme(self) -> None:
        """Follow a live theme switch (the host updates its name first)."""
        active = page_theme(self.window_ref)
        if active != self._theme:
            self.apply_theme(active)

    def apply_theme(self, theme: str | None = None) -> None:
        """Rebuild the HUD label sheet for a theme (status colours follow live)."""
        self._theme = page_theme(self.window_ref, theme)
        self.setStyleSheet(hud_qss(self._theme))
        search = getattr(self, "search", None)
        if search is not None:
            search.apply_theme(self._theme)
        if self._data is not None:
            self._render(self._data)  # list/table item colours are per-item
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        """The HUD canvas, in the page's theme (tables sit above it)."""
        painter = QPainter(self)
        try:
            paint_backdrop(painter, QRectF(self.rect()), paint_theme_of(self))
        except Exception as exc:  # noqa: BLE001 - a HUD must not crash the app
            log.warning("hud jobs backdrop error: %s: %s", type(exc).__name__, exc)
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
    db_path=DEFAULT_DB,
    *,
    language: str | None = None,
) -> HudJobsPage:
    """Build the scheduler page for ``window`` (a HUD lane builder)."""
    return HudJobsPage(window, provider=provider, db_path=db_path, language=language)
