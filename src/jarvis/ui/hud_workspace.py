"""The Workspace page (row 2493): to-do by project, project status, brain.

The mockup (``docs/ui/hud-workspace.html``) is the reference: three columns
over the HUD backdrop - a grouped to-do list with a progress ring, project
cards with phase bars and blockers, and a live brain/memory panel.

Data always arrives through injected providers, never from this module:

* ``tasks_provider`` -> list of ``{title, project, due, done, priority}``;
* ``projects_provider`` -> list of project rows, or a mapping with
  ``projects`` / ``blockers`` / ``milestones`` sections;
* ``blockers_provider`` / ``milestones_provider`` -> optional separate lists;
* ``completed_provider`` -> completed items for ``digest.done_in_past``.

Every provider defaults to an empty list, so building the page never reads a
real to-do store. Memory is the one store this page reads: a SQLite file is
opened read-only (``memory_graph.open_readonly``), never created and never
written. A missing database, a broken file, a missing table or a recall probe
that exceeds its 0.5 s total budget all render one em dash, never an invented
number.

Providers run on a daemon thread and return through a Qt signal, so a slow
provider can never freeze the window. One refresh timer runs only while the
page is visible. The page carries no colour literal: painted pieces name
roles from :mod:`jarvis.ui.design` / :mod:`jarvis.ui.hud`, and the label sheet
is the shared :func:`jarvis.ui.hud.hud_qss`.
"""

from __future__ import annotations

import logging
import math
import os
import statistics
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPalette, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .. import digest, i18n, memory_graph
from ..tasks import TaskStore, default_db_path
from . import a11y, details, hud_projects_team, design
from .hud import (
    DASH,
    ElidedLabel,
    HudCard,
    HudHeader,
    HudMeter,
    HudStat,
    agent_name,
    hud_colour,
    hud_qss,
    page_theme,
    paint_backdrop,
    paint_theme_of,
)
from .hud_search import SearchBar, matches
from .memory_store import fact_count, memory_config

log = logging.getLogger(__name__)

PAGE_KEY = "hud-workspace"
NAV_LABEL = "Workspace"
NAV_SUBTITLE = "To-do by project, project status and memory health"

SEARCH_PLACEHOLDER = "Search tasks\u2026"
SEARCH_NAME = "Search tasks"
SEARCH_DESCRIPTION = "Filter to-dos, project cards and blockers."
SEARCH_NO_MATCH = "No matches for {query}."

#: A brain/memory tile keeps room for "RECALL LATENCY"; the caption elides only
#: when a column is forced below this (row 2511).
WORKSPACE_TILE_MIN = 92

REFRESH_MS = 20_000  # data refresh while the page is visible

MAX_TASKS = 200
MAX_PROJECTS = 12
MAX_BLOCKERS = 12
MAX_MILESTONES = 12
MAX_COMPLETED = 200
MAX_PHASES = 8
MAX_CHIPS = 8

#: Recall probe: four fixed sample queries inside one 0.5 s total budget.
SAMPLE_QUERIES: tuple[str, ...] = ("jarvis", "project", "voice", "memory")
RECALL_BUDGET_S = 0.5
RECALL_K = 5

REFRESH_TEXT = "\u25cf REFRESHING\u2026"
UPDATED_TEXT = "\u25cf UPDATED JUST NOW"
UNAVAILABLE_TEXT = "\u25cf DATA UNAVAILABLE"
_DONE_STATES = frozenset({"done", "completed", "complete"})
_CRITICAL_WORDS = ("crit", "block", "urgent", "high", "p0", "p1", "sev1")
_MEDIUM_WORDS = ("medium", "med", "warn", "p2", "sev2")


# ---------------------------------------------------------------------------
# text
# ---------------------------------------------------------------------------

_TEXTS: dict[str, dict[str, str]] = {
    "en": {
        "brand_sub": "YOUR DAY",
        "tab_command": "COMMAND",
        "tab_workspace": "WORKSPACE",
        "tab_team": "TEAM",
        "tab_system": "SYSTEM",
        "pill_hot": "\u25cf MEMORY HOT",
        "pill_cold": "\u25cf MEMORY \u2014",
        "todo_kicker": "TO-DO \u00b7 TODAY",
        "new_link": "+ NEW \u203a",
        "left_today": "{n} left today",
        "counts_detail": "{done} DONE \u00b7 {total} TOTAL",
        "filter_all": "ALL",
        "filter_mine": "MINE",
        "filter_team": "TEAM",
        "filter_hint": "Visual filter only; the list is unchanged.",
        "general_project": "General",
        "priority_high": "HIGH",
        "priority_normal": "MED",
        "priority_low": "LOW",
        "done_word": "DONE",
        "empty_tasks": "No tasks today. Ask {name} to add one.",
        "error_tasks": "TASKS UNAVAILABLE",
        "projects_kicker": "PROJECT STATUS",
        "detail_progress": "Progress",
        "detail_phases": "Phases",
        "detail_now": "Now",
        "projects_link": "ALL PROJECTS \u203a",
        "empty_projects": "No projects yet. Tracked team work shows up here.",
        "error_projects": "PROJECTS UNAVAILABLE",
        "blockers_kicker": "BLOCKERS & RISKS",
        "empty_blockers": "No blockers.",
        "error_blockers": "BLOCKERS UNAVAILABLE",
        "milestones_kicker": "MILESTONES",
        "milestones_link": "PLAN \u203a",
        "empty_milestones": "No milestones.",
        "error_milestones": "MILESTONES UNAVAILABLE",
        "brain_kicker": "MEMORY",
        "bench_link": "BENCH \u203a",
        "recall_caption": "RECALL",
        "recall_detail": "P95 {p95} \u00b7 {n} queries",
        "recall_none": "NO PROBE SAMPLES",
        "chunks_caption": "CHUNKS",
        "chunks_detail": "{facts} facts \u00b7 {sessions} sessions",
        "facts_caption": "FACTS",
        "facts_detail": "GRAPH ENTITIES",
        "facts_remembered": "REMEMBERED",
        "graph_caption": "GRAPH",
        "graph_detail": "{edges} links",
        "memory_updated": "UPDATED {when}",
        "memory_missing": "Nothing remembered yet. Ask {name} to remember something.",
        "memory_error": "MEMORY UNAVAILABLE",
        "memory_budget": "RECALL PROBE OVER BUDGET",
        "probes_kicker": "RECALL SAMPLES",
        "probe_summary": "4 SAMPLE QUERIES",
        "done_kicker": "DONE \u00b7 7 DAYS",
        "done_link": "HISTORY \u203a",
        "done_empty": "Nothing completed in the last 7 days.",
        "error_done": "COMPLETED UNAVAILABLE",
        "done_total": "{n} done",
        "refresh": "REFRESH",
        "idle": "\u25cf \u2014",
        "refreshing": "\u25cf REFRESHING\u2026",
        "updated": "\u25cf UPDATED JUST NOW",
        "unavailable": "\u25cf DATA UNAVAILABLE",
        "page_name": "Workspace",
        "page_desc": "To-do by project, project status and memory health.",
        "a11y_ring": "To-do progress: {done} of {total} done",
        "a11y_tasks": "To-do list grouped by project",
        "a11y_projects": "Project status cards",
        "a11y_blockers": "Blockers and risks",
        "a11y_milestones": "Milestones",
        "a11y_done": "Completed in the last seven days",
        "a11y_memory": "Brain and memory health",
        "a11y_refresh": "Refresh workspace data",
        "a11y_filter": "Filter {name} (visual only)",
    },
    "hi_en": {
        "brand_sub": "आपका दिन (Your day)",
        "tab_command": "कमांड (Command)",
        "tab_workspace": "वर्कस्पेस (Workspace)",
        "tab_team": "टीम (Team)",
        "tab_system": "सिस्टम (System)",
        "pill_hot": "● मेमोरी हॉट (Memory hot)",
        "pill_cold": "● मेमोरी — (Memory)",
        "todo_kicker": "काम · आज (To-do · today)",
        "new_link": "+ नया › (New)",
        "left_today": "{n} बाकी आज (left today)",
        "counts_detail": "{done} पूरे · {total} कुल (done · total)",
        "filter_all": "सभी (All)",
        "filter_mine": "मेरे (Mine)",
        "filter_team": "टीम (Team)",
        "filter_hint": "सिर्फ़ दिखावटी फ़िल्टर; सूची नहीं बदलती (visual only).",
        "general_project": "सामान्य (General)",
        "priority_high": "ज़्यादा (High)",
        "priority_normal": "मध्यम (Med)",
        "priority_low": "कम (Low)",
        "done_word": "पूरा (Done)",
        "empty_tasks": "आज कोई काम नहीं। {name} से एक जोड़ने को कहें (No tasks today).",
        "error_tasks": "काम उपलब्ध नहीं (Tasks unavailable)",
        "projects_kicker": "प्रोजेक्ट स्थिति (Project status)",
        "detail_progress": "प्रगति (Progress)",
        "detail_phases": "फ़ेज़ (Phases)",
        "detail_now": "अभी (Now)",
        "projects_link": "सभी प्रोजेक्ट › (All projects)",
        "empty_projects": "अभी कोई प्रोजेक्ट नहीं। टीम का काम यहाँ दिखेगा (No projects yet).",
        "error_projects": "प्रोजेक्ट उपलब्ध नहीं (Projects unavailable)",
        "blockers_kicker": "रुकावटें और जोखिम (Blockers & risks)",
        "empty_blockers": "कोई रुकावट नहीं (No blockers).",
        "error_blockers": "रुकावटें उपलब्ध नहीं (Blockers unavailable)",
        "milestones_kicker": "माइलस्टोन (Milestones)",
        "milestones_link": "प्लान › (Plan)",
        "empty_milestones": "कोई माइलस्टोन नहीं (No milestones).",
        "error_milestones": "माइलस्टोन उपलब्ध नहीं (Milestones unavailable)",
        "brain_kicker": "ब्रेन और मेमोरी · लाइव (Brain & memory · live)",
        "bench_link": "बेंच › (Bench)",
        "recall_caption": "रिकॉल लेटेंसी (Recall latency)",
        "recall_detail": "P95 {p95} · {n} क्वेरी (queries)",
        "recall_none": "कोई प्रोब सैंपल नहीं (No probe samples)",
        "chunks_caption": "मेमोरी चंक्स (Memory chunks)",
        "chunks_detail": "{facts} फैक्ट्स · {sessions} सेशन (facts · sessions)",
        "facts_caption": "फैक्ट्स (Facts)",
        "facts_detail": "ग्राफ़ एंटिटी (Graph entities)",
        "facts_remembered": "याद रखी बातें (Remembered)",
        "graph_caption": "ग्राफ़ (Graph)",
        "graph_detail": "{edges} लिंक (links)",
        "memory_updated": "अपडेट {when} (Updated)",
        "memory_missing": "अभी कुछ याद नहीं रखा गया। {name} से कुछ याद रखने को कहें (Nothing remembered yet).",
        "memory_error": "मेमोरी उपलब्ध नहीं (Memory unavailable)",
        "memory_budget": "रिकॉल प्रोब बजट से बाहर (Recall probe over budget)",
        "probes_kicker": "रिकॉल सैंपल (Recall samples)",
        "probe_summary": "4 सैंपल क्वेरी (sample queries)",
        "done_kicker": "पूरा हुआ · पिछले 7 दिन (Completed · last 7 days)",
        "done_link": "हिस्ट्री › (History)",
        "done_empty": "पिछले 7 दिनों में कुछ पूरा नहीं हुआ (Nothing completed in the last 7 days).",
        "error_done": "पूरा हुआ डेटा उपलब्ध नहीं (Completed unavailable)",
        "done_total": "{n} पूरे (done)",
        "refresh": "रीफ़्रेश (Refresh)",
        "idle": "● —",
        "refreshing": "● रीफ़्रेश हो रहा है… (Refreshing)",
        "updated": "● अभी अपडेट हुआ (Updated just now)",
        "unavailable": "● डेटा उपलब्ध नहीं (Data unavailable)",
        "page_name": "वर्कस्पेस (Workspace)",
        "page_desc": "काम, प्रोजेक्ट स्थिति और मेमोरी हेल्थ (To-do, project status and memory health).",
        "a11y_ring": "काम की प्रगति: {total} में {done} पूरे (To-do progress)",
        "a11y_tasks": "प्रोजेक्ट के हिसाब से काम (To-do grouped by project)",
        "a11y_projects": "प्रोजेक्ट स्थिति कार्ड (Project status cards)",
        "a11y_blockers": "रुकावटें और जोखिम (Blockers and risks)",
        "a11y_milestones": "माइलस्टोन (Milestones)",
        "a11y_done": "पिछले सात दिनों में पूरा हुआ (Completed in the last seven days)",
        "a11y_memory": "ब्रेन और मेमोरी हेल्थ (Brain and memory health)",
        "a11y_refresh": "वर्कस्पेस डेटा रीफ़्रेश करें (Refresh workspace data)",
        "a11y_filter": "फ़िल्टर {name} (सिर्फ़ दिखावटी / visual only)",
    },
}


def _language(value: str | None) -> str:
    return i18n.normalize(value)


def _t(language: str, key: str, **kwargs) -> str:
    text = _TEXTS["en"].get(key, key)  # screen labels are English in every mode (UX 14)
    if kwargs:
        try:
            return text.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            return text
    return text


# ---------------------------------------------------------------------------
# tolerant value helpers
# ---------------------------------------------------------------------------


def _mapping(value) -> dict:
    return value if isinstance(value, Mapping) else {}


def _number(value) -> float | None:
    """A finite float, or None (bools are not numbers here)."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _text_value(value, limit: int = 240) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = " ".join(value.split())
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        text = str(value)
    else:
        return ""
    return text[:limit]


def _flag(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "done", "completed", "complete")
    if isinstance(value, (int, float)):
        return value != 0
    return False


def _first_text(item, *names: str) -> str:
    row = _mapping(item)
    for name in names:
        text = _text_value(row.get(name))
        if text:
            return text
    return ""


def _rows(value, keys: tuple[str, ...]) -> list:
    """A provider's rows: a list/tuple, or one of the named mapping sections."""
    if isinstance(value, (list, tuple)):
        return list(value)
    row = _mapping(value)
    for key in keys:
        inner = row.get(key)
        if isinstance(inner, (list, tuple)):
            return list(inner)
    return []


def _count_text(value) -> str:
    number = _number(value)
    return DASH if number is None else f"{int(round(number)):,}"


def _pct_text(value) -> str:
    number = _number(value)
    if number is None:
        return DASH
    return f"{int(round(max(0.0, min(100.0, number))))}%"


def _fraction(value) -> float | None:
    number = _number(value)
    if number is None:
        return None
    return max(0.0, min(1.0, number / 100.0))


def _ms_text(value) -> str:
    number = _number(value)
    if number is None:
        return DASH
    if number < 1.0:
        return f"{number:.2f} ms"
    if number < 10.0:
        return f"{number:.1f} ms"
    return f"{number:.0f} ms"


def _short_stamp(value) -> str:
    text = _text_value(value, 80)
    if not text:
        return ""
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return moment.astimezone().strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return text[:16]


def _clock_text(value) -> str:
    text = _text_value(value, 80)
    if not text:
        return DASH
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return moment.astimezone().strftime("%H:%M")
    except (TypeError, ValueError):
        return text[11:16] if len(text) >= 16 and text[10:11] in ("T", " ") else text[:5]


def _phase_pairs(value) -> list[tuple[str, float | None]]:
    out: list[tuple[str, float | None]] = []
    for entry in value if isinstance(value, (list, tuple)) else []:
        label = ""
        raw = None
        if isinstance(entry, Mapping):
            label = _first_text(entry, "label", "name", "phase", "key")
            raw = entry.get("pct", entry.get("value", entry.get("percent")))
        elif isinstance(entry, (list, tuple)) and entry:
            label = _text_value(entry[0], 40)
            if len(entry) > 1:
                raw = entry[1]
        if not label:
            continue
        out.append((label, _fraction(raw)))
        if len(out) >= MAX_PHASES:
            break
    return out


def _chip_rows(value) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for entry in value if isinstance(value, (list, tuple)) else []:
        if isinstance(entry, Mapping):
            label = _first_text(entry, "text", "label", "name")
            tone = _first_text(entry, "tone", "kind", "state").lower()
        elif isinstance(entry, (list, tuple)) and entry:
            label = _text_value(entry[0], 40)
            tone = _text_value(entry[1], 20).lower() if len(entry) > 1 else ""
        else:
            label = _text_value(entry, 40)
            tone = ""
        if label:
            out.append((label.upper(), tone))
        if len(out) >= MAX_CHIPS:
            break
    return out


# ---------------------------------------------------------------------------
# painted pieces
# ---------------------------------------------------------------------------


class WorkspaceRing(QWidget):
    """A painted progress ring with the mockup's ``done/total`` text inside."""

    SIDE = 68

    def __init__(self, done: int = 0, total: int = 0, parent=None):
        super().__init__(parent)
        self._done = max(0, int(done))
        self._total = max(0, int(total))
        self.setFixedSize(self.SIDE, self.SIDE)
        self.label = QLabel("0/0", self)
        self.label.setObjectName("hudRowValue")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.label, 0, Qt.AlignmentFlag.AlignCenter)
        self.setAccessibleName("To-do progress")
        self.set_fraction_from_counts()

    def set_counts(self, done: int, total: int) -> None:
        self._done = max(0, int(done))
        self._total = max(0, int(total))
        self.set_fraction_from_counts()
        self.update()

    def set_fraction_from_counts(self) -> None:
        self.label.setText(f"{self._done}/{self._total}")

    def text(self) -> str:
        return self.label.text()

    def counts(self) -> tuple[int, int]:
        return self._done, self._total

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        side = float(min(self.width(), self.height()))
        if side <= 8:
            painter.end()
            return
        rect = QRectF(4.0, 4.0, side - 8.0, side - 8.0)
        theme = paint_theme_of(self)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(
            QPen(hud_colour("line_soft", theme=theme), 6.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        )
        painter.drawArc(rect, 0, 360 * 16)
        fraction = (self._done / self._total) if self._total else 0.0
        if fraction > 0.0:
            painter.setPen(
                QPen(hud_colour("teal", theme=theme), 6.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            )
            painter.drawArc(rect, 90 * 16, int(-360.0 * fraction * 16))
        painter.end()


class WorkspaceDot(QWidget):
    """A small severity dot; the colour role is read at paint time."""

    def __init__(self, role: str = "dim", parent=None):
        super().__init__(parent)
        self.colour_role = str(role)
        self.setFixedSize(8, 8)

    def set_role(self, role: str) -> None:
        self.colour_role = str(role)
        self.update()

    def _colour(self, theme: str | None = None) -> QColor:
        if self.colour_role in ("danger", "warn", "success", "accent"):
            return QColor(design.role(self.colour_role, theme))
        return hud_colour(self.colour_role, theme=theme)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._colour(paint_theme_of(self)))
        painter.drawEllipse(QRectF(0.0, 0.0, float(self.width()), float(self.height())))
        painter.end()


class WorkspaceGraph(QWidget):
    """A small painted memory graph: ring layout, node kinds, faint links."""

    HEIGHT = 150
    MAX_NODES = 160
    MAX_EDGES = 320

    def __init__(self, parent=None):
        super().__init__(parent)
        self._nodes = []
        self._edges = []
        self._positions: dict[str, tuple[float, float]] = {}
        self.setMinimumHeight(self.HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Memory graph")

    def set_graph(self, graph) -> None:
        nodes = list(getattr(graph, "nodes", []) or [])[: self.MAX_NODES]
        self._nodes = nodes
        self._edges = list(getattr(graph, "edges", []) or [])[: self.MAX_EDGES]
        try:
            self._positions = memory_graph.layout(nodes) if nodes else {}
        except Exception:  # noqa: BLE001 - a graph picture never takes the panel down
            self._positions = {}
        self.update()

    def node_count(self) -> int:
        return len(self._nodes)

    @staticmethod
    def _role(kind: str) -> str:
        return {
            memory_graph.KIND_SESSION: "cyan",
            memory_graph.KIND_CHUNK: "teal",
            memory_graph.KIND_FACT: "violet",
            memory_graph.KIND_ENTITY: "amber",
        }.get(kind, "dim")

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        try:
            self._paint()
        except Exception:  # noqa: BLE001 - painted decoration, never a crash
            return

    def _paint(self) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(8.0, 6.0, -8.0, -6.0)
        if rect.width() <= 4 or rect.height() <= 4:
            painter.end()
            return
        painter.setPen(QPen(hud_colour("line_soft", theme=paint_theme_of(self)), 1.0))
        for edge in self._edges:
            src = self._positions.get(getattr(edge, "src", ""))
            dst = self._positions.get(getattr(edge, "dst", ""))
            if src is None or dst is None:
                continue
            painter.drawLine(
                QPointF(rect.left() + src[0] * rect.width(), rect.top() + src[1] * rect.height()),
                QPointF(rect.left() + dst[0] * rect.width(), rect.top() + dst[1] * rect.height()),
            )
        painter.setPen(Qt.PenStyle.NoPen)
        for node in self._nodes:
            point = self._positions.get(node.id)
            if point is None:
                continue
            radius = 2.6 + min(2.8, max(0.0, float(node.weight)) * 0.7)
            centre = QPointF(
                rect.left() + point[0] * rect.width(), rect.top() + point[1] * rect.height()
            )
            painter.setBrush(hud_colour(self._role(node.kind), 210, theme=paint_theme_of(self)))
            painter.drawEllipse(centre, radius, radius)
        painter.end()


class WorkspaceTaskBox(QWidget):
    """The 12 px check box beside a to-do row (painted, never interactive)."""

    SIDE = 14

    def __init__(self, done: bool = False, parent=None):
        super().__init__(parent)
        self._done = bool(done)
        self.setFixedSize(self.SIDE, self.SIDE)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, self.SIDE - 1.0, self.SIDE - 1.0)
        theme = paint_theme_of(self)
        if self._done:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(hud_colour("teal", theme=theme))
            painter.drawRoundedRect(rect, 4.0, 4.0)
            pen = QPen(hud_colour("bg_deep", theme=theme), 1.8)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawLine(QPointF(3.5, 7.4), QPointF(6.0, 9.8))
            painter.drawLine(QPointF(6.0, 9.8), QPointF(10.6, 4.4))
        else:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(hud_colour("line", theme=theme), 1.0))
            painter.drawRoundedRect(rect, 4.0, 4.0)
        painter.end()


# ---------------------------------------------------------------------------
# rows and cards
# ---------------------------------------------------------------------------


class WorkspaceTaskRow(QWidget):
    """One to-do row: check box, title, due/priority meta, priority dot."""

    def __init__(self, task: Mapping, language: str, parent=None):
        super().__init__(parent)
        self.data = dict(task)
        self.title = _text_value(task.get("title"))
        self.project = _text_value(task.get("project")) or _t(language, "general_project")
        self.due = _text_value(task.get("due"))
        self.done = bool(task.get("done"))
        self.priority = str(task.get("priority") or "normal").lower()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 4, 0, 4)
        row.setSpacing(8)
        self.box = WorkspaceTaskBox(self.done)
        row.addWidget(self.box, 0, Qt.AlignmentFlag.AlignTop)
        text_box = QVBoxLayout()
        text_box.setContentsMargins(0, 0, 0, 0)
        text_box.setSpacing(1)
        self.title_label = QLabel(self.title)
        self.title_label.setObjectName("hudRowValue")
        self.title_label.setWordWrap(True)
        font = self.title_label.font()
        font.setStrikeOut(self.done)
        self.title_label.setFont(font)
        self.meta_label = QLabel(self._meta_text(language))
        self.meta_label.setObjectName("hudDetail")
        text_box.addWidget(self.title_label)
        text_box.addWidget(self.meta_label)
        row.addLayout(text_box, 1)
        role = "danger" if self.priority == "high" else ("dim" if self.priority == "low" else "amber")
        self.dot = WorkspaceDot(role)
        row.addWidget(self.dot, 0, Qt.AlignmentFlag.AlignVCenter)
        a11y.describe(
            self,
            self.title,
            f"{self.project} · {self._priority_text(language)}"
            + (f" · {_t(language, 'done_word')}" if self.done else ""),
            focus=False,
        )

    def _priority_text(self, language: str) -> str:
        key = {"high": "priority_high", "low": "priority_low"}.get(self.priority, "priority_normal")
        return _t(language, key)

    def _meta_text(self, language: str) -> str:
        parts = []
        if self.done:
            parts.append(_t(language, "done_word"))
        if self.due:
            parts.append(self.due)
        parts.append(self._priority_text(language))
        return " \u00b7 ".join(parts)

    def set_language(self, language: str) -> None:
        self.meta_label.setText(self._meta_text(language))
        a11y.describe(
            self,
            self.title,
            f"{self.project} · {self._priority_text(language)}"
            + (f" · {_t(language, 'done_word')}" if self.done else ""),
            focus=False,
        )


class WorkspaceProjectCard(QFrame):
    """One project: name, pct, main bar, phase bars and chips."""

    def __init__(self, project: Mapping, language: str, parent=None):
        super().__init__(parent)
        self.setObjectName("hudCell")
        self.data = dict(project)
        self.name = _text_value(project.get("name")) or _t(language, "general_project")
        pct = _number(project.get("pct"))
        if pct is None:
            pct = _number(project.get("progress"))
        if pct is None:
            pct = _number(project.get("percent"))
        self.pct: float | None = pct
        self.phases = _phase_pairs(project.get("phases") or project.get("phase_bars"))
        self.chip_texts = [text for text, _tone in _chip_rows(project.get("chips"))]

        box = QVBoxLayout(self)
        box.setContentsMargins(10, 8, 10, 8)
        box.setSpacing(5)
        head = QHBoxLayout()
        head.setSpacing(6)
        self.name_label = ElidedLabel(self.name)
        self.name_label.setObjectName("hudRowValue")
        self.pct_label = QLabel(_pct_text(self.pct))
        self.pct_label.setObjectName("hudTileValue")
        self.pct_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        head.addWidget(self.name_label, 1)
        head.addWidget(self.pct_label, 0)
        box.addLayout(head)
        self.meter = HudMeter()
        self.meter.set_fraction(_fraction(self.pct))
        box.addWidget(self.meter)

        self.phase_labels: list[QLabel] = []
        self.phase_meters: list[HudMeter] = []
        if self.phases:
            road = QVBoxLayout()
            road.setContentsMargins(0, 2, 0, 0)
            road.setSpacing(4)
            for label, fraction in self.phases:
                row = QHBoxLayout()
                row.setSpacing(8)
                phase_label = QLabel(label)
                phase_label.setObjectName("hudDetail")
                phase_label.setFixedWidth(40)
                meter = HudMeter()
                meter.set_fraction(fraction)
                row.addWidget(phase_label, 0)
                row.addWidget(meter, 1)
                road.addLayout(row)
                self.phase_labels.append(phase_label)
                self.phase_meters.append(meter)
            box.addLayout(road)

        self.chips: list[QLabel] = []
        chip_rows = _chip_rows(project.get("chips"))
        if chip_rows:
            chips = QHBoxLayout()
            chips.setContentsMargins(0, 2, 0, 0)
            chips.setSpacing(6)
            for text, tone in chip_rows:
                chip = ElidedLabel(text)
                if tone in ("ok", "good", "green", "success"):
                    chip.setObjectName("hudUpdated")
                elif tone in ("warn", "warning", "risk", "amber", "bad"):
                    chip.setObjectName("hudPill")
                    chip.setProperty("online", "false")
                else:
                    chip.setObjectName("hudKicker")
                chips.addWidget(chip, 0)
                self.chips.append(chip)
            chips.addStretch(1)
            box.addLayout(chips)

        a11y.describe(
            self,
            f"{self.name}: {_pct_text(self.pct)}",
            "Project progress, phases and chips.",
            focus=False,
        )

    def chip_texts_now(self) -> list[str]:
        return [chip.text() for chip in self.chips]


class WorkspaceBlockerRow(QWidget):
    """One blocker: severity dot, name and owner."""

    def __init__(self, blocker: Mapping, language: str, parent=None):
        super().__init__(parent)
        self.data = dict(blocker)
        self.name = _first_text(blocker, "name", "title", "text", "summary") or DASH
        self.owner = _first_text(blocker, "owner", "assignee", "by")
        self.severity = _first_text(blocker, "severity", "level", "risk").lower()
        self.level = self._level(self.severity)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 4, 0, 4)
        row.setSpacing(8)
        role = {"high": "danger", "medium": "amber", "low": "dim"}[self.level]
        self.dot = WorkspaceDot(role)
        row.addWidget(self.dot, 0, Qt.AlignmentFlag.AlignVCenter)
        self.name_label = QLabel(self.name)
        self.name_label.setObjectName("hudRowValue")
        self.name_label.setWordWrap(True)
        row.addWidget(self.name_label, 1)
        self.owner_label = QLabel(self.owner or DASH)
        self.owner_label.setObjectName("hudDetail")
        row.addWidget(self.owner_label, 0)
        a11y.describe(
            self,
            self.name,
            f"Blocker, owner {self.owner or DASH}, severity {self.severity or DASH}.",
            focus=False,
        )

    @staticmethod
    def _level(severity: str) -> str:
        text = str(severity or "").lower()
        if any(word in text for word in _CRITICAL_WORDS):
            return "high"
        if any(word in text for word in _MEDIUM_WORDS):
            return "medium"
        return "low"


class WorkspaceMilestoneRow(QWidget):
    """One milestone: name and its status (DONE / NEXT / a date)."""

    def __init__(self, milestone: Mapping, language: str, parent=None):
        super().__init__(parent)
        self.data = dict(milestone)
        self.name = _first_text(milestone, "name", "title", "text", "summary") or DASH
        status = _first_text(milestone, "status", "state", "when", "due")
        self.status = status or DASH
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 4, 0, 4)
        row.setSpacing(8)
        self.name_label = QLabel(self.name)
        self.name_label.setObjectName("hudRowValue")
        self.name_label.setWordWrap(True)
        self.status_label = QLabel(self.status.upper())
        self.status_label.setObjectName(
            "hudUpdated" if self.status.lower() in _DONE_STATES else "hudDetail"
        )
        row.addWidget(self.name_label, 1)
        row.addWidget(self.status_label, 0)
        a11y.describe(self, self.name, f"Milestone, status {self.status}.", focus=False)


class WorkspaceDoneRow(QWidget):
    """One completed item inside the done-in-past card."""

    def __init__(self, item: Mapping, parent=None):
        super().__init__(parent)
        self.data = dict(item)
        self.title = _first_text(item, "title", "name", "summary") or DASH
        self.when_text = _clock_text(item.get("done_at"))
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 3, 0, 3)
        row.setSpacing(8)
        self.title_label = QLabel(self.title)
        self.title_label.setObjectName("hudRowValue")
        self.title_label.setWordWrap(True)
        self.when_label = QLabel(self.when_text)
        self.when_label.setObjectName("hudDetail")
        row.addWidget(self.title_label, 1)
        row.addWidget(self.when_label, 0)
        a11y.describe(self, self.title, f"Completed at {self.when_text}.", focus=False)


# ---------------------------------------------------------------------------
# memory snapshot
# ---------------------------------------------------------------------------


def _empty_memory() -> dict:
    return {
        "available": False,
        "error": None,
        "nodes": None,
        "edges": None,
        "chunks": None,
        "facts": None,
        "conversations": None,
        "recall_median_ms": None,
        "recall_p95_ms": None,
        "recall_runs": 0,
        "probe_over_budget": False,
        "last_updated": None,
        "graph": None,
    }


def _probe_recall(
    conn,
    *,
    probe: Callable | None = None,
    clock: Callable[[], float] | None = None,
    budget_s: float = RECALL_BUDGET_S,
    queries: Sequence[str] = SAMPLE_QUERIES,
) -> dict | None:
    """Probe each sample query inside one total budget; None when over budget.

    ``recall_probe`` runs one query at a time here so the deadline is checked
    before every query. Each result carries one sample, so the median of the
    per-query medians is the median of the four samples and the largest p95 is
    the nearest-rank p95 - no extra timing code and no query outside budget.
    """
    probe_fn = probe or memory_graph.recall_probe
    clock_fn = clock or time.monotonic
    started = clock_fn()
    samples: list[float] = []
    used = 0
    for query in queries:
        if clock_fn() - started >= budget_s:
            return None
        try:
            timing = probe_fn(conn, [query], k=RECALL_K)
        except Exception:  # noqa: BLE001 - a probe must never take the page down
            return None
        if not isinstance(timing, Mapping):
            return None
        used += 1
        try:
            runs = int(timing.get("runs") or 0)
        except (TypeError, ValueError):
            runs = 0
        if runs:
            value = _number(timing.get("median_ms"))
            if value is not None:
                samples.append(value)
    elapsed = clock_fn() - started
    if elapsed > budget_s or used < len(queries):
        return None
    if not samples:
        return {"median_ms": None, "p95_ms": None, "runs": 0, "queries": used, "elapsed_s": elapsed}
    ordered = sorted(samples)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "median_ms": float(statistics.median(ordered)),
        "p95_ms": float(ordered[p95_index]),
        "runs": len(ordered),
        "queries": used,
        "elapsed_s": elapsed,
    }


def memory_snapshot(
    path: str | Path | None,
    *,
    probe: Callable | None = None,
    clock: Callable[[], float] | None = None,
    budget_s: float = RECALL_BUDGET_S,
) -> dict:
    """Read one memory database read-only and return the panel's numbers.

    Nothing raises: a missing file, a foreign schema, a broken graph build or
    an over-budget probe each leave the corresponding field ``None`` so the
    page can draw an em dash.
    """
    result = _empty_memory()
    if not path:
        result["error"] = "missing"
        return result
    try:
        conn = memory_graph.open_readonly(path)
    except Exception as exc:  # noqa: BLE001 - a missing DB is a dash, not a dialog
        result["error"] = type(exc).__name__
        return result
    try:
        # A short/garbage file can open; one schema read tells us it is SQLite.
        conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
        graph = memory_graph.build_graph(conn)
        stats = memory_graph.graph_stats(conn, graph=graph)
        result.update(
            available=True,
            error=None,
            nodes=len(graph.nodes),
            edges=len(graph.edges),
            chunks=stats.chunks,
            facts=stats.facts,
            conversations=stats.conversations,
            last_updated=stats.last_updated,
            graph=graph,
        )
        timing = _probe_recall(conn, probe=probe, clock=clock, budget_s=budget_s)
        if timing is None:
            result["probe_over_budget"] = True
        else:
            result["recall_median_ms"] = timing["median_ms"]
            result["recall_p95_ms"] = timing["p95_ms"]
            result["recall_runs"] = timing["runs"]
    except Exception as exc:  # noqa: BLE001 - a broken file shows dashes, never a crash
        result["available"] = False
        result["error"] = type(exc).__name__
    finally:
        conn.close()
    return result


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------


class _WorkspaceSignals(QObject):
    """Cross-thread hop: provider results land on the UI thread here."""

    ready = Signal(object)
    failed = Signal(str)


def _empty_provider():
    return []


def _window_provider(window, name: str):
    value = getattr(window, name, None)
    return value if callable(value) else None


def _memory_path_for(window, given) -> Path | None:
    if given is not None:
        return Path(given).expanduser() if str(given).strip() else None
    for name in ("hud_memory_path", "memory_path", "memory_db_path"):
        value = getattr(window, name, None)
        if value:
            return Path(value).expanduser()
    env = os.environ.get("JARVIS_MEMORY_DB")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".jarvis" / "memory.db"


def _clear_layout(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.setParent(None)
            widget.deleteLater()
            continue
        child = item.layout()
        if child is not None:
            _clear_layout(child)


class _LinkFilter(QObject):
    """Click, Enter or Space on a section link shows the page it names."""

    def __init__(self, window, targets: dict, parent=None):
        super().__init__(parent)
        self._window = window
        self._targets = targets
        for label in targets:
            label.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            label.setCursor(Qt.CursorShape.PointingHandCursor)
            label.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        kind = event.type()
        clicked = kind == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton
        pressed = kind == QEvent.Type.KeyPress and event.key() in (
            Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space,
        )
        if (clicked or pressed) and watched in self._targets:
            self._window.show_panel(self._targets[watched])
            return True
        return False


def _task_rows(window) -> list:
    """Every task in the app's own store; a store that is not there stays absent."""
    cfg = window.data.cfg()
    tools = (getattr(cfg, "raw", None) or {}).get("tools") or {}
    env = os.environ.get("JARVIS_TASKS_DB")
    path = Path(env or tools.get("tasks_db") or default_db_path()).expanduser()
    if not path.is_file():
        return []
    store = TaskStore(path)
    try:
        return store.list(include_done=True)
    finally:
        store.close()


def _window_tasks(window) -> list[dict]:
    """Open tasks due by today (or with no date), plus those finished today."""
    today = datetime.now().astimezone().date()
    rows = []
    for task in _task_rows(window):
        done = task.status == "done"
        stamp = _moment(task.done_at) if done else task.due
        day = stamp.astimezone().date() if stamp else None
        if (done and day != today) or (not done and day is not None and day > today):
            continue
        rows.append({
            "title": task.title,
            "due": "" if done or day is None else day.strftime("%a %d %b"),
            "done": done,
            "priority": task.priority,
        })
    return rows


def _window_completed(window) -> list[dict]:
    return [
        {"title": task.title, "done_at": task.done_at}
        for task in _task_rows(window)
        if task.status == "done" and task.done_at
    ]


def _moment(value) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _window_projects() -> dict:
    """Project cards and blockers from the same ledger the Projects page reads."""
    rows = list(hud_projects_team._default_rows_provider()() or [])
    projects = []
    for summary in hud_projects_team.group_projects(rows):
        chips = [f"{summary.open} OPEN"] if summary.open else []
        chips += [
            {"text": f"{count} BLOCKED", "tone": "warn"}
            for key, count, _tone in summary.chips
            if key == "blocked"
        ]
        projects.append(
            {"name": summary.name, "pct": round(summary.fraction * 100), "chips": chips}
        )
    blockers = []
    for row in rows:
        get = row.get if isinstance(row, Mapping) else lambda key, row=row: getattr(row, key, "")
        if str(get("state") or "").strip().lower() == "blocked":
            blockers.append(
                {"name": get("task"), "owner": get("owner"), "severity": "blocked"}
            )
    return {"projects": projects, "blockers": blockers}


class HudWorkspacePage(QWidget):
    """The Workspace page: injected data, read-only memory, no blocking call."""

    def __init__(
        self,
        window=None,
        tasks_provider: Callable | None = None,
        projects_provider: Callable | None = None,
        completed_provider: Callable | None = None,
        memory_path=None,
        blockers_provider: Callable | None = None,
        milestones_provider: Callable | None = None,
        language: str | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ):
        super().__init__()
        self.setObjectName("hudPage")
        self.window_ref = window
        self.language = _language(language if language is not None else getattr(window, "language", None))
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._tasks_provider = (
            tasks_provider
            or _window_provider(window, "hud_tasks_provider")
            or _window_provider(window, "tasks_provider")
            or _empty_provider
        )
        self._projects_provider = (
            projects_provider
            or _window_provider(window, "hud_projects_provider")
            or _window_provider(window, "projects_provider")
            or _empty_provider
        )
        self._completed_provider = (
            completed_provider
            or _window_provider(window, "hud_completed_provider")
            or _window_provider(window, "completed_provider")
            or _empty_provider
        )
        self._blockers_provider = (
            blockers_provider
            or _window_provider(window, "hud_blockers_provider")
            or _window_provider(window, "blockers_provider")
        )
        self._milestones_provider = (
            milestones_provider
            or _window_provider(window, "hud_milestones_provider")
            or _window_provider(window, "milestones_provider")
        )
        self._memory_path = _memory_path_for(window, memory_path)
        self._busy = False
        self._reduced = bool(getattr(window, "_reduce_motion", False))
        self.agent_name = agent_name(window)
        self._theme: str | None = page_theme(window)
        self._snapshot: dict = {}
        self.errors: dict[str, str] = {}
        self.snapshot: dict = {}
        self.memory_data: dict = _empty_memory()
        self._query = ""  # the search field's current query ("" = show everything)
        self._task_matches = 0
        self._project_matches = 0
        self._blocker_matches = 0
        self._task_data = 0
        self._project_data = 0
        self._blocker_data = 0

        # row state (tests and the language switch read these)
        self.task_rows: list[WorkspaceTaskRow] = []
        self.task_groups: dict[str, list[WorkspaceTaskRow]] = {}
        self.task_total = 0
        self.task_done = 0
        self.project_cards: list[WorkspaceProjectCard] = []
        self.blocker_rows: list[WorkspaceBlockerRow] = []
        self.milestone_rows: list[WorkspaceMilestoneRow] = []
        self.done_rows: list[WorkspaceDoneRow] = []
        self.done_total = 0
        self.active_filter = "all"
        self.last_refreshed: datetime | None = None
        self._updated_state = "idle"
        self.filter_buttons: dict[str, QPushButton] = {}
        self.memory_tiles: dict[str, HudStat] = {}
        self.probe_labels: list[QLabel] = []

        self._signals = _WorkspaceSignals(self)
        self._signals.ready.connect(self.apply_snapshot)
        self._signals.failed.connect(self._on_provider_failed)
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(REFRESH_MS)
        self._refresh_timer.timeout.connect(self.refresh)
        self._build()
        self._wire_links()
        self.apply_theme()
        self._render({}, {})
        self._tick_clock()
        if window is not None:
            try:
                window.hud_workspace_page = self
            except AttributeError:  # a frozen/foreign host: the page still works
                pass

    # -- layout ------------------------------------------------------------

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 2, 4, 2)
        root.setSpacing(10)
        root.addWidget(self._build_top_strip())
        self.search_note = QLabel("")
        self.search_note.setObjectName("hudDetail")
        self.search_note.setWordWrap(True)
        self.search_note.setVisible(False)
        root.addWidget(self.search_note)
        columns = QHBoxLayout()
        columns.setSpacing(14)
        left, left_box = self._scroll_column()
        self._build_left(left_box)
        columns.addWidget(left, 102)
        middle, middle_box = self._scroll_column()
        self._build_middle(middle_box)
        columns.addWidget(middle, 118)
        right, right_box = self._scroll_column()
        self._build_right(right_box)
        columns.addWidget(right, 100)
        root.addLayout(columns, 1)
        root.addLayout(self._build_footer())

    def _scroll_column(self) -> tuple[QScrollArea, QVBoxLayout]:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        scroll.setAutoFillBackground(False)
        scroll.viewport().setAutoFillBackground(False)
        scroll.viewport().setBackgroundRole(QPalette.ColorRole.NoRole)
        body = QWidget()
        body.setObjectName("hudWorkspaceColumn")
        body.setAutoFillBackground(False)
        body.setBackgroundRole(QPalette.ColorRole.NoRole)
        box = QVBoxLayout(body)
        box.setContentsMargins(0, 0, 4, 0)
        box.setSpacing(10)
        scroll.setWidget(body)
        return scroll, box

    def _build_top_strip(self) -> HudHeader:
        """Brand | search | tab chips | status | spacer | clock (row 2511).

        The strip places its columns itself (see
        :class:`~jarvis.ui.hud.HudHeader`), so the clock can never land on the
        status text; the tab chips are the column that drops out when the
        window is too narrow for all of them.
        """
        self.search = SearchBar(
            self,
            placeholder=SEARCH_PLACEHOLDER,
            on_change=self._on_search,
            accessible_name=SEARCH_NAME,
            accessible_description=SEARCH_DESCRIPTION,
        )
        tabs_host = QWidget(self)
        tabs = QHBoxLayout(tabs_host)
        tabs.setContentsMargins(0, 0, 0, 0)
        tabs.setSpacing(6)
        self.tab_labels: dict[str, QLabel] = {}
        for key in ("command", "workspace", "team", "system"):
            tab = ElidedLabel()
            tab.setObjectName("hudPill" if key == "workspace" else "hudKicker")
            tab.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tabs.addWidget(tab, 0)
            self.tab_labels[key] = tab
        self.tabs_host = tabs_host
        tabs_host.hide()  # not clickable: the rail already navigates
        self.header = HudHeader(self.search, self)
        self.brand = self.header.brand
        self.brand_sub = self.header.brand_sub
        self.pill = self.header.pill
        self.clock = self.header.clock
        self.clock_date = self.header.clock_date
        self.search_bar = self.search  # a plain alias for hosts and tests
        self.brand.setText(self.agent_name.upper())
        return self.header

    def _section_header(self, kicker_label: QLabel, link_label: QLabel | None = None) -> QHBoxLayout:
        """A section row: the kicker elides, the link keeps its own column.

        Row 2511: the link ("ALL PROJECTS ›") is never squeezed by a long
        kicker - the kicker is an :class:`~jarvis.ui.hud.ElidedLabel` with a
        floor - so at a narrow width the heading shortens instead of the link
        being pushed out of the card and onto the project chips below.
        """
        header = QHBoxLayout()
        header.setSpacing(8)
        header.addWidget(kicker_label, 1)
        if link_label is not None:
            header.addWidget(link_label, 0)
        return header

    def _build_left(self, column: QVBoxLayout) -> None:
        tasks_card = HudCard()
        self.todo_kicker = ElidedLabel()
        self.todo_kicker.setObjectName("hudSectionKicker")
        self.new_link = ElidedLabel()
        self.new_link.setObjectName("hudLink")
        tasks_card.body.addLayout(self._section_header(self.todo_kicker, self.new_link))

        counts = QHBoxLayout()
        counts.setSpacing(12)
        self.ring = WorkspaceRing()
        counts.addWidget(self.ring, 0)
        counts_box = QVBoxLayout()
        counts_box.setSpacing(2)
        self.left_label = QLabel()
        self.left_label.setObjectName("hudRowValue")
        self.counts_detail = QLabel()
        self.counts_detail.setObjectName("hudDetail")
        counts_box.addWidget(self.left_label)
        counts_box.addWidget(self.counts_detail)
        counts_box.addStretch(1)
        counts.addLayout(counts_box, 1)
        tasks_card.body.addLayout(counts)

        filters = QHBoxLayout()
        filters.setSpacing(6)
        for key in ("all", "mine", "team"):
            button = QPushButton()
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.clicked.connect(lambda _checked=False, name=key: self._select_filter(name))
            filters.addWidget(button, 0)
            button.setVisible(False)  # visual only, so it has no visible effect
            self.filter_buttons[key] = button
        filters.addStretch(1)
        tasks_card.body.addLayout(filters)
        self.filter_buttons["all"].setChecked(True)

        self.tasks_error = QLabel()
        self.tasks_error.setObjectName("hudDetail")
        self.tasks_error.setWordWrap(True)
        self.tasks_empty = QLabel()
        self.tasks_empty.setObjectName("hudDetail")
        self.tasks_empty.setWordWrap(True)
        tasks_card.body.addWidget(self.tasks_error)
        tasks_card.body.addWidget(self.tasks_empty)
        self.task_list = QVBoxLayout()
        self.task_list.setContentsMargins(0, 0, 0, 0)
        self.task_list.setSpacing(2)
        tasks_card.body.addLayout(self.task_list)
        tasks_card.body.addStretch(1)
        column.addWidget(tasks_card)

        done_card = HudCard()
        self.done_kicker = ElidedLabel()
        self.done_kicker.setObjectName("hudSectionKicker")
        self.done_link = ElidedLabel()
        self.done_link.setObjectName("hudLink")
        done_card.body.addLayout(self._section_header(self.done_kicker, self.done_link))
        self.done_total_label = QLabel()
        self.done_total_label.setObjectName("hudDetail")
        done_card.body.addWidget(self.done_total_label)
        self.done_error = QLabel()
        self.done_error.setObjectName("hudDetail")
        self.done_error.setWordWrap(True)
        self.done_empty = QLabel()
        self.done_empty.setObjectName("hudDetail")
        self.done_empty.setWordWrap(True)
        done_card.body.addWidget(self.done_error)
        done_card.body.addWidget(self.done_empty)
        self.done_list = QVBoxLayout()
        self.done_list.setContentsMargins(0, 0, 0, 0)
        self.done_list.setSpacing(1)
        done_card.body.addLayout(self.done_list)
        done_card.body.addStretch(1)
        column.addWidget(done_card)
        column.addStretch(1)

    def _build_middle(self, column: QVBoxLayout) -> None:
        projects_card = HudCard()
        self.projects_kicker = ElidedLabel()
        self.projects_kicker.setObjectName("hudSectionKicker")
        self.projects_link = ElidedLabel()
        self.projects_link.setObjectName("hudLink")
        projects_card.body.addLayout(self._section_header(self.projects_kicker, self.projects_link))
        self.projects_error = QLabel()
        self.projects_error.setObjectName("hudDetail")
        self.projects_error.setWordWrap(True)
        self.projects_empty = QLabel()
        self.projects_empty.setObjectName("hudDetail")
        self.projects_empty.setWordWrap(True)
        projects_card.body.addWidget(self.projects_error)
        projects_card.body.addWidget(self.projects_empty)
        self.projects_list = QVBoxLayout()
        self.projects_list.setContentsMargins(0, 0, 0, 0)
        self.projects_list.setSpacing(8)
        projects_card.body.addLayout(self.projects_list)

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setObjectName("hudDivider")
        projects_card.body.addWidget(divider)
        self.blockers_kicker = ElidedLabel()
        self.blockers_kicker.setObjectName("hudSectionKicker")
        projects_card.body.addWidget(self.blockers_kicker)
        self.blockers_empty = QLabel()
        self.blockers_empty.setObjectName("hudDetail")
        self.blockers_empty.setWordWrap(True)
        projects_card.body.addWidget(self.blockers_empty)
        self.blockers_error = QLabel()
        self.blockers_error.setObjectName("hudDetail")
        self.blockers_error.setWordWrap(True)
        projects_card.body.addWidget(self.blockers_error)
        self.blockers_list = QVBoxLayout()
        self.blockers_list.setContentsMargins(0, 0, 0, 0)
        self.blockers_list.setSpacing(1)
        projects_card.body.addLayout(self.blockers_list)
        projects_card.body.addStretch(1)
        column.addWidget(projects_card)

        milestones_card = HudCard()
        self.milestones_card = milestones_card
        self.milestones_kicker = ElidedLabel()
        self.milestones_kicker.setObjectName("hudSectionKicker")
        self.milestones_link = ElidedLabel()
        self.milestones_link.setObjectName("hudLink")
        milestones_card.body.addLayout(
            self._section_header(self.milestones_kicker, self.milestones_link)
        )
        self.milestones_error = QLabel()
        self.milestones_error.setObjectName("hudDetail")
        self.milestones_error.setWordWrap(True)
        self.milestones_empty = QLabel()
        self.milestones_empty.setObjectName("hudDetail")
        self.milestones_empty.setWordWrap(True)
        milestones_card.body.addWidget(self.milestones_error)
        milestones_card.body.addWidget(self.milestones_empty)
        self.milestones_list = QVBoxLayout()
        self.milestones_list.setContentsMargins(0, 0, 0, 0)
        self.milestones_list.setSpacing(1)
        milestones_card.body.addLayout(self.milestones_list)
        milestones_card.body.addStretch(1)
        column.addWidget(milestones_card)
        column.addStretch(1)

    def _build_right(self, column: QVBoxLayout) -> None:
        brain_card = HudCard()
        self.brain_kicker = ElidedLabel()
        self.brain_kicker.setObjectName("hudSectionKicker")
        self.bench_link = ElidedLabel()
        self.bench_link.setObjectName("hudLink")
        brain_card.body.addLayout(self._section_header(self.brain_kicker, self.bench_link))

        tiles = QHBoxLayout()
        tiles.setSpacing(8)
        top_tiles = QVBoxLayout()
        top_tiles.setSpacing(8)
        bottom_tiles = QVBoxLayout()
        bottom_tiles.setSpacing(8)
        specs = (
            ("recall", "recall_caption", "recall_none"),
            ("chunks", "chunks_caption", ""),
            ("facts", "facts_caption", "facts_detail"),
            ("graph", "graph_caption", ""),
        )
        for key, caption_key, detail_key in specs:
            frame = QFrame()
            frame.setObjectName("hudTile")
            frame.setMinimumWidth(WORKSPACE_TILE_MIN)
            frame_layout = QVBoxLayout(frame)
            frame_layout.setContentsMargins(8, 8, 8, 8)
            frame_layout.setSpacing(2)
            stat = HudStat(
                "",
                DASH,
                "",
                caption_name="hudTileKicker",
                value_name="hudTileValue",
                detail_name="hudDetail",
                stretch=False,
                elide=True,
            )
            frame_layout.addWidget(stat.caption_label)
            frame_layout.addWidget(stat.value_label)
            frame_layout.addWidget(stat.detail_label)
            (top_tiles if len(self.memory_tiles) % 2 == 0 else bottom_tiles).addWidget(frame)
            self.memory_tiles[key] = stat
            stat.caption_key = caption_key  # type: ignore[attr-defined]
            stat.detail_key = detail_key  # type: ignore[attr-defined]
        tiles.addLayout(top_tiles, 1)
        tiles.addLayout(bottom_tiles, 1)
        brain_card.body.addLayout(tiles)

        self.memory_note = QLabel()
        self.memory_note.setObjectName("hudDetail")
        self.memory_note.setWordWrap(True)
        brain_card.body.addWidget(self.memory_note)
        self.memory_last = QLabel()
        self.memory_last.setObjectName("hudDetail")
        self.memory_last.setWordWrap(True)
        brain_card.body.addWidget(self.memory_last)

        self.graph_view = WorkspaceGraph()
        brain_card.body.addWidget(self.graph_view)

        self.probes_kicker = QLabel()
        self.probes_kicker.setObjectName("hudSectionKicker")
        brain_card.body.addWidget(self.probes_kicker)
        probe_row = QHBoxLayout()
        probe_row.setSpacing(6)
        for query in SAMPLE_QUERIES:
            label = QLabel(query)
            label.setObjectName("hudKicker")
            probe_row.addWidget(label, 0)
            self.probe_labels.append(label)
        probe_row.addStretch(1)
        brain_card.body.addLayout(probe_row)
        self.probe_summary = QLabel()
        self.probe_summary.setObjectName("hudDetail")
        brain_card.body.addWidget(self.probe_summary)
        brain_card.body.addStretch(1)
        for widget in (self.probes_kicker, *self.probe_labels, self.probe_summary):
            widget.setVisible(False)  # internal probe words, nothing a user can use
        column.addWidget(brain_card)
        column.addStretch(1)

    def _build_footer(self) -> QHBoxLayout:
        footer = QHBoxLayout()
        footer.setSpacing(10)
        self.updated = QLabel(f"\u25cf {DASH}")
        self.updated.setObjectName("hudUpdated")
        footer.addWidget(self.updated)
        footer.addStretch(1)
        self.refresh_button = QPushButton()
        self.refresh_button.clicked.connect(self.refresh)
        footer.addWidget(self.refresh_button, 0)
        return footer

    def _wire_links(self) -> None:
        """Make the section links open their page, by mouse or keyboard."""
        if not callable(getattr(self.window_ref, "show_panel", None)):
            return
        self.milestones_link.setVisible(False)  # there is no plan page to open
        self._links = _LinkFilter(
            self.window_ref,
            {
                self.new_link: "things",
                self.done_link: "things",
                self.projects_link: "hud-projects",
                self.bench_link: "hud-memory",
            },
            self,
        )

    # -- language + theme --------------------------------------------------

    def _apply_language(self) -> None:
        language = self.language
        self.brand.setText(self.agent_name.upper())
        self.brand_sub.setText(_t(language, "brand_sub"))
        for key in ("command", "workspace", "team", "system"):
            self.tab_labels[key].setText(_t(language, f"tab_{key}"))
        self.todo_kicker.setText(_t(language, "todo_kicker"))
        self.new_link.setText(_t(language, "new_link"))
        self.done_kicker.setText(_t(language, "done_kicker"))
        self.done_link.setText(_t(language, "done_link"))
        self.projects_kicker.setText(_t(language, "projects_kicker"))
        self.projects_link.setText(_t(language, "projects_link"))
        self.blockers_kicker.setText(_t(language, "blockers_kicker"))
        self.milestones_kicker.setText(_t(language, "milestones_kicker"))
        self.milestones_link.setText(_t(language, "milestones_link"))
        self.brain_kicker.setText(_t(language, "brain_kicker"))
        self.bench_link.setText(_t(language, "bench_link"))
        self.probes_kicker.setText(_t(language, "probes_kicker"))
        self.refresh_button.setText(_t(language, "refresh"))
        self.tasks_empty.setText(_t(language, "empty_tasks", name=self.agent_name))
        self.tasks_error.setText(_t(language, "error_tasks"))
        self.projects_empty.setText(_t(language, "empty_projects"))
        self.projects_error.setText(_t(language, "error_projects"))
        self.blockers_empty.setText(_t(language, "empty_blockers"))
        self.blockers_error.setText(_t(language, "error_blockers"))
        self.milestones_empty.setText(_t(language, "empty_milestones"))
        self.milestones_error.setText(_t(language, "error_milestones"))
        self.done_empty.setText(_t(language, "done_empty"))
        self.done_error.setText(_t(language, "error_done"))
        for key, caption_key in (
            ("recall", "recall_caption"),
            ("chunks", "chunks_caption"),
            ("facts", "facts_caption"),
            ("graph", "graph_caption"),
        ):
            self.memory_tiles[key].set_caption(_t(language, caption_key))
        for key in self.filter_buttons:
            self.filter_buttons[key].setText(_t(language, f"filter_{key}"))
        a11y.describe(self, _t(language, "page_name"), _t(language, "page_desc"), focus=False)
        a11y.describe(
            self.ring, _t(language, "a11y_ring", done=self.task_done, total=self.task_total), focus=False
        )
        for key, button in self.filter_buttons.items():
            a11y.describe(
                button,
                _t(language, "a11y_filter", name=_t(language, f"filter_{key}")),
                _t(language, "filter_hint"),
            )
        a11y.describe(self.refresh_button, _t(language, "a11y_refresh"))
        for link in (self.new_link, self.done_link, self.projects_link, self.bench_link):
            a11y.describe(link, link.text().strip(" +\u203a"), focus=False)
        self._set_updated_text()
        # The chips changed width: re-place the header columns so the row is
        # sized to its own text instead of the empty-label widths (row 2511).
        self.header.layout_columns()

    def _set_updated_text(self) -> None:
        key = {"idle": "idle", "refreshing": "refreshing", "unavailable": "unavailable"}.get(
            self._updated_state, "updated"
        )
        self.updated.setText(_t(self.language, key))

    def set_language(self, language: str | None) -> None:
        self.language = _language(language)
        self._apply_language()
        self._render(self._snapshot, self.errors)

    def set_agent_name(self, name: str | None) -> None:
        """Re-read the configured name (row 2511): the brand follows it live."""
        self.agent_name = agent_name(self.window_ref, name)
        self._render(self._snapshot, self.errors)

    def apply_theme(self, theme: str | None = None) -> None:
        """Rebuild the shared HUD label sheet for a theme."""
        self._theme = page_theme(self.window_ref, theme)
        self.setStyleSheet(
            hud_qss(self._theme) + "QLabel#hudLink:focus { text-decoration: underline; }"
        )
        search = getattr(self, "search", None)
        if search is not None:
            search.apply_theme(self._theme)
        self.update()

    def set_reduced_motion(self, on: bool) -> None:
        self._reduced = bool(on)

    # -- providers ---------------------------------------------------------

    def tasks_provider(self):
        return self._tasks_provider

    def projects_provider(self):
        return self._projects_provider

    def completed_provider(self):
        return self._completed_provider

    def set_tasks_provider(self, provider: Callable | None) -> None:
        self._tasks_provider = provider or _empty_provider

    def set_projects_provider(self, provider: Callable | None) -> None:
        self._projects_provider = provider or _empty_provider

    def set_completed_provider(self, provider: Callable | None) -> None:
        self._completed_provider = provider or _empty_provider

    def memory_path(self) -> Path | None:
        return self._memory_path

    def set_memory_path(self, path) -> None:
        self._memory_path = Path(path).expanduser() if path else None

    # -- refresh -----------------------------------------------------------

    def refresh(self) -> None:
        """Start one background read; a second call while busy is a no-op."""
        if self._busy:
            return
        self._busy = True
        self._updated_state = "refreshing"
        self._set_updated_text()
        thread = threading.Thread(target=self._collect, name="jarvis-hud-workspace", daemon=True)
        thread.start()

    def _collect(self) -> None:
        data: dict = {}
        errors: dict[str, str] = {}
        for key, provider in (
            ("tasks", self._tasks_provider),
            ("projects", self._projects_provider),
            ("completed", self._completed_provider),
        ):
            if provider is None:
                data[key] = []
                continue
            try:
                data[key] = provider()
            except Exception as exc:  # noqa: BLE001 - one bad provider is an error state
                errors[key] = f"{type(exc).__name__}: {exc}"
                data[key] = []
        projects_value = data.get("projects")
        payload = _mapping(projects_value)
        if self._blockers_provider is not None:
            try:
                data["blockers"] = self._blockers_provider()
            except Exception as exc:  # noqa: BLE001
                errors["blockers"] = f"{type(exc).__name__}: {exc}"
                data["blockers"] = []
        else:
            data["blockers"] = payload.get("blockers") or []
        if self._milestones_provider is not None:
            try:
                data["milestones"] = self._milestones_provider()
            except Exception as exc:  # noqa: BLE001
                errors["milestones"] = f"{type(exc).__name__}: {exc}"
                data["milestones"] = []
        else:
            data["milestones"] = payload.get("milestones") or []
        try:
            data["memory"] = memory_snapshot(self._memory_path)
            # One fact count everywhere: with app settings, the Memory page's list, not graph entities.
            if memory_config(self.window_ref) is not None:
                data["memory"].update(facts=fact_count(self.window_ref), facts_remembered=True)
        except Exception as exc:  # noqa: BLE001 - memory must never fail the page
            errors["memory"] = f"{type(exc).__name__}: {exc}"
            data["memory"] = _empty_memory()
            data["memory"]["error"] = type(exc).__name__
        self._emit(self._signals.ready, {"data": data, "errors": errors})

    @staticmethod
    def _emit(signal, value) -> None:
        try:
            signal.emit(value)
        except RuntimeError:  # the page was deleted while a provider ran
            pass

    def _on_provider_failed(self, message: str) -> None:
        self._busy = False
        log.warning("hud workspace refresh failed: %s", message)
        self._updated_state = "unavailable"
        self._set_updated_text()

    def apply_snapshot(self, payload: Mapping | None) -> None:
        """Render one collected snapshot (also the test entry point)."""
        self._busy = False
        payload = _mapping(payload)
        if isinstance(payload.get("data"), Mapping):
            data = dict(payload["data"])
            errors = dict(payload.get("errors") or {})
        else:
            data = dict(payload)
            errors = {}
        self._snapshot = data
        self.snapshot = data
        self.errors = {str(key): str(value) for key, value in errors.items()}
        self.last_refreshed = self._now_fn()
        self._render(data, self.errors)
        self._updated_state = "updated"
        self._set_updated_text()
        self._tick_clock()

    # -- rendering ---------------------------------------------------------

    def _render(self, data: Mapping, errors: Mapping) -> None:
        self._render_tasks(data.get("tasks"), errors.get("tasks"))
        self._render_projects(
            data.get("projects"),
            data.get("blockers"),
            data.get("milestones"),
            errors.get("projects"),
            errors.get("blockers") or errors.get("projects"),
            errors.get("milestones") or errors.get("projects"),
        )
        self._render_completed(data.get("completed"), errors.get("completed"))
        self._render_memory(data.get("memory"), errors.get("memory"))
        self._apply_language()
        self._update_search_note(errors)

    def _on_search(self, text: str) -> None:
        """Filter the three lists from the last snapshot; never read a provider."""
        query = " ".join(str(text or "").split())
        if query == self._query:
            return
        self._query = query
        self._render(self._snapshot, self.errors)

    @staticmethod
    def _search_rows(rows: Sequence, query: str, fields: Callable[[Mapping], tuple]) -> list:
        """Rows whose visible fields match ``query``; order is untouched."""
        if not query:
            return list(rows)
        return [row for row in rows if matches(query, *fields(row))]

    def _task_fields(self, item: Mapping) -> tuple[str, ...]:
        priority = item.get("priority") if item.get("priority") in ("high", "low") else "normal"
        return (
            item.get("title", ""),
            item.get("project") or _t(self.language, "general_project"),
            item.get("due", ""),
            item.get("priority", ""),
            _t(self.language, f"priority_{priority}"),
        )

    def _project_fields(self, project: Mapping) -> tuple[str, ...]:
        name = _text_value(project.get("name")) or _t(self.language, "general_project")
        chips = tuple(text for text, _tone in _chip_rows(project.get("chips")))
        phases = tuple(
            label
            for label, _fraction in _phase_pairs(project.get("phases") or project.get("phase_bars"))
        )
        return (name, *chips, *phases)

    @staticmethod
    def _blocker_fields(blocker: Mapping) -> tuple[str, ...]:
        name = _first_text(blocker, "name", "title", "text", "summary")
        owner = _first_text(blocker, "owner", "assignee", "by")
        severity = _first_text(blocker, "severity", "level", "risk")
        level = WorkspaceBlockerRow._level(severity)
        return (name, owner, severity, level)

    def _update_search_note(self, errors: Mapping | None = None) -> None:
        """One plain line when the query matches nothing the page filters."""
        if not self._query or not (
            self._task_data or self._project_data or self._blocker_data
        ):
            self.search_note.setText("")
            self.search_note.setVisible(False)
            return
        failed = isinstance(errors, Mapping) and any(
            errors.get(key) for key in ("tasks", "projects", "blockers")
        )
        matched = self._task_matches + self._project_matches + self._blocker_matches
        if matched or failed:
            self.search_note.setText("")
            self.search_note.setVisible(False)
            return
        self.search_note.setText(SEARCH_NO_MATCH.format(query=self._query))
        self.search_note.setVisible(True)

    def _render_tasks(self, value, error: str | None) -> None:
        _clear_layout(self.task_list)
        self.task_rows = []
        self.task_groups = {}
        items: list[dict] = []
        raw_rows = _rows(value, ("tasks", "items"))
        if not raw_rows and _mapping(value) and _first_text(value, "title", "name", "text", "summary"):
            raw_rows = [value]
        for raw in raw_rows:
            row = _mapping(raw)
            title = _first_text(row, "title", "name", "text", "summary")
            if not title:
                continue
            status = _first_text(row, "status", "state").lower()
            priority = _first_text(row, "priority", "importance").lower()
            if priority in ("urgent", "critical", "p0", "p1"):
                priority = "high"
            elif priority in ("medium", "med"):
                priority = "normal"
            elif "low" in priority:
                priority = "low"
            else:
                priority = "high" if "high" in priority else "normal"
            items.append(
                {
                    "title": title,
                    "project": _first_text(row, "project", "project_name", "group"),
                    "due": _first_text(row, "due", "due_at", "when"),
                    "done": _flag(row.get("done")) or _flag(row.get("completed")) or status in _DONE_STATES,
                    "priority": priority,
                }
            )
        self.task_total = len(items)
        self.task_done = sum(1 for item in items if item["done"])
        self._task_data = len(items)
        shown = self._search_rows(items, self._query, self._task_fields)
        self._task_matches = len(shown)
        self.ring.set_counts(self.task_done, self.task_total)
        for widget in (self.ring, self.left_label, self.counts_detail):
            widget.setVisible(bool(items))
        a11y.describe(
            self.ring,
            _t(self.language, "a11y_ring", done=self.task_done, total=self.task_total),
            focus=False,
        )
        self.left_label.setText(
            _t(self.language, "left_today", n=max(0, self.task_total - self.task_done))
        )
        self.counts_detail.setText(
            _t(self.language, "counts_detail", done=self.task_done, total=self.task_total)
        )
        self.tasks_error.setText(_t(self.language, "error_tasks"))
        self.tasks_error.setVisible(bool(error))
        self.tasks_empty.setText(_t(self.language, "empty_tasks", name=self.agent_name))
        self.tasks_empty.setVisible(not items and not error)
        for item in shown[:MAX_TASKS]:
            project = item["project"] or _t(self.language, "general_project")
            group = self.task_groups.setdefault(project, [])
            row = WorkspaceTaskRow(item, self.language)
            self.task_rows.append(row)
            group.append(row)
        for project, rows in self.task_groups.items():
            header = QLabel(project.upper())
            header.setObjectName("hudKicker")
            self.task_list.addWidget(header)
            for row in rows:
                self.task_list.addWidget(row)
        self.task_list.addStretch(1)

    def open_project(self, card: WorkspaceProjectCard):
        """The plain details popup for one project card (read only)."""
        phases = ", ".join(f"{label} {round(part * 100)}%" for label, part in card.phases)
        rows = [
            (_t(self.language, "detail_progress"), "" if card.pct is None else card.pct_label.text()),
            (_t(self.language, "detail_phases"), phases),
            (_t(self.language, "detail_now"), ", ".join(card.chip_texts_now())),
        ]
        name = card.name
        return details.open_details(
            self, name, rows, language=self.language,
            fallback=lambda: next((c for c in self.project_cards if c.name == name), None),
        )

    def _render_projects(
        self,
        projects_value,
        blockers_value,
        milestones_value,
        projects_error: str | None,
        blockers_error: str | None,
        milestones_error: str | None,
    ) -> None:
        _clear_layout(self.projects_list)
        _clear_layout(self.blockers_list)
        _clear_layout(self.milestones_list)
        self.project_cards = []
        self.blocker_rows = []
        self.milestone_rows = []

        project_rows = _rows(projects_value, ("projects", "items"))
        if not project_rows and _mapping(projects_value) and _first_text(
            projects_value, "name", "title", "project"
        ):
            project_rows = [projects_value]
        projects = [_mapping(raw) for raw in project_rows if _mapping(raw)]
        blockers_raw = _rows(blockers_value, ("blockers", "items", "risks"))
        if not blockers_raw and _mapping(blockers_value) and _first_text(
            blockers_value, "name", "title", "text", "summary"
        ):
            blockers_raw = [blockers_value]
        shown_projects = self._search_rows(projects, self._query, self._project_fields)
        shown_blockers = self._search_rows(blockers_raw, self._query, self._blocker_fields)
        self._project_data = len(projects)
        self._project_matches = len(shown_projects)
        self._blocker_data = len(blockers_raw)
        self._blocker_matches = len(shown_blockers)
        milestones_raw = _rows(milestones_value, ("milestones", "items"))
        if not milestones_raw and _mapping(milestones_value) and _first_text(
            milestones_value, "name", "title", "text", "summary"
        ):
            milestones_raw = [milestones_value]
        self.projects_error.setText(_t(self.language, "error_projects"))
        self.projects_error.setVisible(bool(projects_error))
        self.projects_empty.setText(_t(self.language, "empty_projects"))
        self.projects_empty.setVisible(not projects and not projects_error)
        for project in shown_projects[:MAX_PROJECTS]:
            card = WorkspaceProjectCard(project, self.language)
            details.clickable(card, lambda chosen=card: self.open_project(chosen), card.accessibleName())
            self.project_cards.append(card)
            self.projects_list.addWidget(card)
        if not shown_projects:
            self.projects_list.addStretch(1)

        self.blockers_empty.setText(_t(self.language, "empty_blockers"))
        self.blockers_error.setText(_t(self.language, "error_blockers"))
        self.blockers_error.setVisible(bool(blockers_error))
        self.blockers_empty.setVisible(not blockers_raw and not blockers_error)
        for raw in shown_blockers[:MAX_BLOCKERS]:
            row = WorkspaceBlockerRow(_mapping(raw), self.language)
            self.blocker_rows.append(row)
            self.blockers_list.addWidget(row)
        if not shown_blockers:
            self.blockers_list.addStretch(1)

        self.milestones_error.setText(_t(self.language, "error_milestones"))
        self.milestones_error.setVisible(bool(milestones_error))
        self.milestones_empty.setText(_t(self.language, "empty_milestones"))
        self.milestones_empty.setVisible(not milestones_raw and not milestones_error)
        self.milestones_card.setVisible(bool(milestones_raw or milestones_error))
        for raw in milestones_raw[:MAX_MILESTONES]:
            row = WorkspaceMilestoneRow(_mapping(raw), self.language)
            self.milestone_rows.append(row)
            self.milestones_list.addWidget(row)
        if not milestones_raw:
            self.milestones_list.addStretch(1)

    def _render_completed(self, value, error: str | None) -> None:
        _clear_layout(self.done_list)
        self.done_rows = []
        items = []
        raw_rows = _rows(value, ("completed", "items", "tasks"))
        if not raw_rows and _mapping(value) and _first_text(value, "title", "name", "summary"):
            raw_rows = [value]
        for raw in raw_rows[:MAX_COMPLETED]:
            row = _mapping(raw)
            if row:
                items.append(row)
        try:
            grouped = digest.done_in_past(items, days=7, now=self._now_fn())
        except Exception:  # noqa: BLE001 - one bad item must not take the card down
            grouped = {"days": [], "total": 0}
        self.done_total = int(grouped.get("total") or 0)
        self.done_total_label.setText(_t(self.language, "done_total", n=self.done_total))
        self.done_total_label.setVisible(self.done_total > 0)
        self.done_error.setText(_t(self.language, "error_done"))
        self.done_error.setVisible(bool(error))
        self.done_empty.setText(_t(self.language, "done_empty"))
        self.done_empty.setVisible(self.done_total == 0 and not error)
        for day, count, entries in grouped.get("days") or []:
            header = QLabel(f"{day.strftime('%a %d %b').upper()} \u00b7 {count}")
            header.setObjectName("hudKicker")
            self.done_list.addWidget(header)
            for entry in entries:
                row = WorkspaceDoneRow(_mapping(entry))
                self.done_rows.append(row)
                self.done_list.addWidget(row)
        self.done_list.addStretch(1)

    def _render_memory(self, value, error: str | None) -> None:
        data = dict(_empty_memory())
        if isinstance(value, Mapping):
            data.update(value)
        if error and not data.get("error"):
            data["error"] = error
        self.memory_data = data
        available = bool(data.get("available"))
        note = ""
        if not available:
            # No file yet is a fresh install, not a fault.
            exists = self._memory_path is not None and self._memory_path.is_file()
            key = "memory_error" if data.get("error") and exists else "memory_missing"
            note = _t(self.language, key, name=self.agent_name)
        elif data.get("probe_over_budget"):
            note = _t(self.language, "memory_budget")
        self.memory_note.setText(note)
        self.memory_note.setVisible(bool(note))
        median = data.get("recall_median_ms") if available else None
        p95 = data.get("recall_p95_ms") if available else None
        runs = int(data.get("recall_runs") or 0) if available else 0
        recall_stat = self.memory_tiles["recall"]
        recall_stat.set_value(_ms_text(median) if runs else DASH)
        recall_stat.set_detail(
            _t(self.language, "recall_detail", p95=_ms_text(p95), n=runs)
            if runs
            else _t(self.language, "recall_none")
        )
        chunks_stat = self.memory_tiles["chunks"]
        chunks_stat.set_value(_count_text(data.get("chunks")) if available else DASH)
        chunks_stat.set_detail(
            _t(
                self.language,
                "chunks_detail",
                facts=_count_text(data.get("facts")),
                sessions=_count_text(data.get("conversations")),
            )
            if available
            else ""
        )
        facts_stat = self.memory_tiles["facts"]
        facts_stat.set_value(_count_text(data.get("facts")) if available else DASH)
        facts_key = "facts_remembered" if data.get("facts_remembered") else "facts_detail"
        facts_stat.set_detail(_t(self.language, facts_key) if available else "")
        graph_stat = self.memory_tiles["graph"]
        graph_stat.set_value(_count_text(data.get("nodes")) if available else DASH)
        graph_stat.set_detail(
            _t(self.language, "graph_detail", edges=_count_text(data.get("edges")))
            if available
            else ""
        )
        stamp = _short_stamp(data.get("last_updated")) if available else ""
        self.memory_last.setText(
            _t(self.language, "memory_updated", when=stamp) if stamp else DASH
        )
        self.memory_last.setVisible(bool(stamp))
        for stat in self.memory_tiles.values():
            stat.value_label.parentWidget().setVisible(available)
        graph = data.get("graph") if available else None
        self.graph_view.set_graph(graph)
        self.graph_view.setVisible(bool(getattr(graph, "nodes", None)))
        if available and median is not None:
            self.pill.setText(_t(self.language, "pill_hot", ms=_ms_text(median)))
            self.pill.setProperty("online", "true")
        else:
            self.pill.setText(_t(self.language, "pill_cold"))
            self.pill.setProperty("online", "false")
        self.header.pill_off = not (available and median is not None)  # the note says it
        self.pill.setVisible(not self.header.pill_off)
        style = self.pill.style()
        style.unpolish(self.pill)
        style.polish(self.pill)
        self.probe_summary.setText(
            _t(self.language, "probe_summary")
            + (f" \u00b7 {runs}" if runs else "")
        )

    def _select_filter(self, name: str) -> None:
        """Visual only: switching All/Mine/Team never changes the rows."""
        self.active_filter = str(name)

    # -- clock + lifecycle -------------------------------------------------

    def _tick_clock(self) -> None:
        try:
            now = self._now_fn()
        except Exception:  # noqa: BLE001
            now = datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        local = now.astimezone()
        self.clock.setText(local.strftime("%H:%M"))
        self.clock_date.setText(local.strftime("%a %d %b"))

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._sync_from_window()
        if not self._refresh_timer.isActive():
            self._refresh_timer.start()
        self.refresh()

    def _sync_from_window(self) -> None:
        """Follow the host's language and active theme without a desktop_qt edit."""
        window_language = getattr(self.window_ref, "language", None)
        if window_language and _language(window_language) != self.language:
            self.set_language(window_language)
        active = page_theme(self.window_ref)
        if active and self._theme != active:
            self.apply_theme(active)

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._refresh_timer.stop()
        super().hideEvent(event)

    # -- backdrop ----------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        """The mockup canvas: navy base, radial glow, faint 48 px grid."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect())
        if rect.width() <= 2 or rect.height() <= 2:
            painter.end()
            return
        paint_backdrop(painter, rect, paint_theme_of(self))
        painter.end()


def build_page(
    window,
    tasks_provider: Callable | None = None,
    projects_provider: Callable | None = None,
    completed_provider: Callable | None = None,
    memory_path=None,
    blockers_provider: Callable | None = None,
    milestones_provider: Callable | None = None,
    language: str | None = None,
    now_fn: Callable[[], datetime] | None = None,
) -> HudWorkspacePage:
    """Build the Workspace page for ``window`` (``desktop_qt`` extension lane)."""
    if callable(getattr(getattr(window, "data", None), "cfg", None)):
        # The real window: its own stores, unless it names a provider itself.
        if tasks_provider is None and not _window_provider(window, "tasks_provider"):
            tasks_provider = lambda: _window_tasks(window)  # noqa: E731
        if completed_provider is None and not _window_provider(window, "completed_provider"):
            completed_provider = lambda: _window_completed(window)  # noqa: E731
        if projects_provider is None and not _window_provider(window, "projects_provider"):
            projects_provider = _window_projects
    return HudWorkspacePage(
        window,
        tasks_provider=tasks_provider,
        projects_provider=projects_provider,
        completed_provider=completed_provider,
        memory_path=memory_path,
        blockers_provider=blockers_provider,
        milestones_provider=milestones_provider,
        language=language,
        now_fn=now_fn,
    )
