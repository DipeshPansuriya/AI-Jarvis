"""The Memory console page (row 2494, F-03): stats, painted graph, ask, recall.

The screen answers one question at a glance - *what does the assistant remember,
and how fast can it recall it?* - and then lets the user ask the memory store a
question. It owns pixels only: every number and every edge comes from
:mod:`jarvis.memory_graph`, which reads the memory database and never writes.

Layout, top to bottom:

* a strip with the console title, the refresh button and a freshness pill;
* a stats cell for nodes / edges / chunks / facts / conversations / recall
  median / recall p95 / last updated;
* the graph card (a :class:`MemoryGraphView`, now clickable) with a node
  details pane under it (row 2512), beside a side column holding the ask box
  and the four fixed recall samples.

Selecting a node is a pure view operation: click it, or Tab to the graph and
use the arrow keys then Enter. The details pane lists its label, kind, weight
and up to :data:`DETAIL_NEIGHBOUR_CAP` neighbours, and "Ask about this"
prefills the ask box with the node's label. Clicking empty space, or the
clear button, restores the default pane.

Data rules, matching the rest of the HUD lanes:

* the database path is, in order: the explicit ``db_path`` argument, the
  window's own config (``cfg.memory_cfg()["db_path"]``, also reached through
  ``window.data.cfg()``), then ``~/.jarvis/memory.db``. The settings panel can
  move the store, and the console must read the file the indexer writes - the
  hard-coded home path is only the fallback. It is opened through
  ``memory_graph.open_readonly`` (``file:...?mode=ro``), so a missing file is
  never created and a write is refused by SQLite;
* a missing or unreadable database paints one plain hint and dashes, never a
  dialog; a store that opens but fails mid-read still renders the reason, so
  the page is never silently blank;
* the first read happens in ``__init__`` (a page built offscreen is already
  populated) and is retried once when the page is first shown if there is no
  live connection; a re-entrancy guard keeps one refresh from nesting into
  another;
* the drawn graph is capped at :data:`GRAPH_NODE_CAP` nodes, spread across the
  node families so a chunk-heavy store cannot hide facts and sessions;
* ``refresh()`` reopens and re-reads everything; the connection is closed when
  the page is destroyed (and by ``close_db()``).

No colour literal lives here: painted widgets name roles through
``hud.hud_colour`` and the label sheet is ``hud.hud_qss``. Text follows the
app language (en / hi_en) through the shared ``i18n`` catalog, and
``set_language`` retranslates a live page.
"""

from __future__ import annotations

import logging
import math
import re
import sqlite3
import statistics
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .. import i18n, memory_graph
from . import a11y, design, hud_search
from .hud import (
    DASH,
    HudCard,
    HudStat,
    agent_name,
    hud_colour,
    hud_qss,
    page_theme,
    paint_backdrop,
    paint_theme_of,
)
from .memory_store import Memory, forget_one, memory_config

log = logging.getLogger(__name__)


#: Default store, the same path ``memory.backend_from_config`` writes.
DEFAULT_DB_PATH = "~/.jarvis/memory.db"

#: Hard cap on painted nodes. ``memory_graph.build_graph(limit=N)`` bounds each
#: source family; this caps the painted total.
GRAPH_NODE_CAP = 200

#: Painted edges are bounded too, so a dense chunk store still repaints fast.
EDGE_DRAW_CAP = 600

#: ``ask()`` depth, as specified for the console.
ASK_K = 5

#: One result's body is clipped so a long chunk cannot fill the side column.
RESULT_TEXT_MAX = 280

#: How many matching nodes the search field lists under itself. The graph
#: already paints every match; the list only needs enough rows to scan.
SEARCH_RESULT_MAX = 20

#: How many neighbour rows a selected node's details panel lists. A hub can
#: touch hundreds of edges; the panel stays scannable.
DETAIL_NEIGHBOUR_CAP = 12

#: The four fixed recall probes. They are sample questions, not user input, so
#: they stay the same in both languages.
RECALL_QUERIES: tuple[str, ...] = (
    "kubernetes",
    "nightly backups",
    "who leads the project",
    "memory graph",
)

#: Node family -> HUD palette role. Painting names roles, never colours.
KIND_ROLES: dict[str, str] = {
    memory_graph.KIND_CHUNK: "cyan",
    memory_graph.KIND_FACT: "amber",
    memory_graph.KIND_ENTITY: "violet",
    memory_graph.KIND_SESSION: "teal",
}

#: Painted size per family (a fact reads heavier than a derived entity).
KIND_BASE_RADIUS: dict[str, float] = {
    memory_graph.KIND_SESSION: 3.2,
    memory_graph.KIND_CHUNK: 4.2,
    memory_graph.KIND_FACT: 4.6,
    memory_graph.KIND_ENTITY: 3.0,
}

STAT_CAPTIONS: dict[str, str] = {
    "nodes": "hud.memory.stat.nodes",
    "edges": "hud.memory.stat.edges",
    "chunks": "hud.memory.stat.chunks",
    "facts": "hud.memory.stat.facts",
    "conversations": "hud.memory.stat.conversations",
    "recall_median": "hud.memory.stat.recall_median",
    "recall_p95": "hud.memory.stat.recall_p95",
    "last_updated": "hud.memory.stat.last_updated",
}

_ISO_TAIL = re.compile(r"^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2})")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _safe_paint(method):
    """Never let a paint bug escape a C++ virtual (same rule as ``ui.hud``)."""

    def wrapper(self, event):
        try:
            return method(self, event)
        except Exception as exc:  # noqa: BLE001 - a HUD must not crash the app
            key = f"{type(exc).__name__}: {exc}"
            errors = getattr(self, "_paint_errors", None)
            if errors is None:
                errors = self._paint_errors = set()
            if key not in errors:  # log once per distinct error, not every frame
                errors.add(key)
                log.warning("memory console paint error in %s: %s", type(self).__name__, key)
            return None

    return wrapper


def _clean_name(value: str, limit: int = 40) -> str:
    """One trimmed line for a name that reaches the UI (never a secret/path)."""
    return " ".join(str(value).split())[:limit]


def _page_agent_name(window=None, name: str | None = None) -> str:
    """The configured assistant name for the console (row 2599 D4).

    Order: a name passed in, then ``window.agent_name``/``assistant_name``
    (string or callable), then ``app.name`` from ``window.cfg`` as a mapping or
    an object (``JarvisConfig``), then the shared HUD fallback. Every lookup is
    guarded: a foreign or frozen window must not raise or invent "Jarvis".
    """
    if isinstance(name, str) and name.strip():
        return _clean_name(name)
    candidates: list[str] = []
    if window is not None:
        for attribute in ("agent_name", "assistant_name"):
            value = getattr(window, attribute, None)
            if callable(value):
                try:
                    value = value()
                except Exception:  # noqa: BLE001 - a broken host must not raise
                    value = None
            if isinstance(value, str) and value.strip():
                candidates.append(value)
        cfg = getattr(window, "cfg", None)
        if cfg is None:
            cfg = getattr(window, "store", None)
        app = cfg.get("app") if isinstance(cfg, dict) else getattr(cfg, "app", None)
        app_name = app.get("name") if isinstance(app, dict) else getattr(app, "name", None)
        if isinstance(app_name, str) and app_name.strip():
            candidates.append(app_name)
    for candidate in candidates:
        return _clean_name(candidate)
    try:
        return agent_name(window)
    except Exception:  # noqa: BLE001 - the page still renders with a neutral name
        return "AI assistant"


def _count(value: Any) -> str:
    """Whole numbers with thousands separators; anything unknown is one dash."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return DASH
    return f"{number:,}"


def _ms_text(value: Any) -> str:
    """A millisecond figure with enough digits to stay readable below 1 ms.

    A warm FTS5 probe answers in ~0.03 ms; one decimal turned that into
    ``0.0``, which reads as "nothing measured". Sub-millisecond samples keep
    three decimals instead.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return DASH
    if not math.isfinite(number) or number < 0.0:
        return DASH
    if number >= 10.0:
        return f"{number:.1f}"
    if number >= 1.0:
        return f"{number:.2f}"
    return f"{number:.3f}"


def _millis(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return DASH
    if not math.isfinite(number) or number <= 0.0:
        return DASH
    return f"{_ms_text(number)} ms"


def _stamp(value: Any) -> str:
    """``2026-12-19T09:45:00`` -> ``2026-12-19 09:45``; missing -> dash."""
    text = str(value or "").strip()
    if not text:
        return DASH
    match = _ISO_TAIL.match(text)
    return f"{match.group(1)} {match.group(2)}" if match else text[:16]


def _clip(text: object, limit: int = RESULT_TEXT_MAX) -> str:
    flat = " ".join(str(text or "").split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1].rstrip() + "…"


def _weight_text(value: Any) -> str:
    """A graph weight as a short number; unknown -> dash."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return DASH
    if not math.isfinite(number):
        return DASH
    return f"{number:g}"


def _kind_colour(kind: str, theme: str | None = None) -> QColor:
    return hud_colour(KIND_ROLES.get(kind, "text"), theme=theme)


def cap_graph(graph: memory_graph.MemoryGraph, cap: int = GRAPH_NODE_CAP) -> memory_graph.MemoryGraph:
    """Cap the painted graph, keeping every node family visible.

    ``build_graph`` caps *per family*; a store with hundreds of chunks can
    still produce more than ``cap`` nodes in total. When that happens each
    family gets a proportional quota (at least one node, when the cap allows),
    always taking the lowest ids of the family, so the subset is deterministic
    and a single family cannot crowd out the others.
    """
    nodes = list(graph.nodes)
    cap = max(1, int(cap))
    if len(nodes) <= cap:
        chosen = nodes
    else:
        groups: dict[str, list[memory_graph.GraphNode]] = {}
        for node in nodes:
            groups.setdefault(node.kind, []).append(node)
        kinds = list(groups)
        total = len(nodes)
        quotas: dict[str, int] = {}
        fractions: list[tuple[float, int, str]] = []
        for rank, kind in enumerate(kinds):
            exact = cap * len(groups[kind]) / float(total)
            quotas[kind] = int(exact)
            fractions.append((exact - int(exact), -rank, kind))
        leftover = cap - sum(quotas.values())
        for _, _, kind in sorted(fractions, reverse=True)[:leftover]:
            quotas[kind] += 1
        # A family that rounded to zero still deserves its one node: borrow it
        # from the largest quota, which is always above one for cap >= 2.
        for kind in kinds:
            if quotas[kind]:
                continue
            donor = max(kinds, key=lambda name: (quotas[name], -kinds.index(name)))
            if quotas[donor] > 1:
                quotas[donor] -= 1
                quotas[kind] = 1
        counts = {kind: 0 for kind in kinds}
        chosen = []
        for node in nodes:
            if counts.get(node.kind, 0) < quotas.get(node.kind, 0):
                chosen.append(node)
                counts[node.kind] += 1
    keep = {node.id for node in chosen}
    edges = [edge for edge in graph.edges if edge.src in keep and edge.dst in keep]
    return memory_graph.MemoryGraph(nodes=chosen, edges=edges[:EDGE_DRAW_CAP])


def _recall_summary(samples: list[tuple[str, float | None]]) -> tuple[float, float, int]:
    """Median / nearest-rank p95 (ms) over the samples that produced a number."""
    values = sorted(value for _, value in samples if value is not None)
    if not values:
        return 0.0, 0.0, 0
    median = statistics.median(values)
    p95 = values[max(0, math.ceil(0.95 * len(values)) - 1)]
    return round(float(median), 3), round(float(p95), 3), len(values)


def _window_configs(window) -> list[Any]:
    """The config objects a host window exposes, if any (duck-typed).

    The desktop window keeps its ``JarvisConfig`` behind
    ``window.data.cfg()``; other hosts inject ``window.cfg`` (an object or a
    factory). Nothing here is required - a window without a config simply
    falls back to the default store.
    """
    found: list[Any] = []
    for name in ("cfg", "config"):
        value = getattr(window, name, None)
        if value is None:
            continue
        if callable(value) and not hasattr(value, "memory_cfg"):
            try:
                value = value()
            except Exception:  # noqa: BLE001 - a broken host config is not fatal
                continue
        if hasattr(value, "memory_cfg"):
            found.append(value)
    data = getattr(window, "data", None)
    getter = getattr(data, "cfg", None)
    if callable(getter):
        try:
            cfg = getter()
        except Exception:  # noqa: BLE001 - same rule: fall back, never raise
            cfg = None
        if hasattr(cfg, "memory_cfg"):
            found.append(cfg)
    return found


def configured_db_path(window) -> Path | None:
    """``memory.db_path`` from the window's config, or None when it has none.

    This is the file ``memory.build_memory_service`` and the indexer write; the
    Settings panel exposes the field, so a user who moves the store must see
    that store here too. Blank/garbage values are ignored.
    """
    for cfg in _window_configs(window):
        try:
            memory = cfg.memory_cfg() or {}
        except Exception:  # noqa: BLE001 - one bad source must not hide the next
            continue
        text = str(memory.get("db_path") or "").strip()
        if text:
            return Path(text).expanduser()
    return None


def resolve_db_path(window, given: str | Path | None = None) -> Path:
    """Explicit argument, then the window's config, then the home default."""
    if given is not None and str(given).strip():
        return Path(str(given)).expanduser()
    return configured_db_path(window) or Path(DEFAULT_DB_PATH).expanduser()


# ---------------------------------------------------------------------------
# the painted graph
# ---------------------------------------------------------------------------


class _ConnectionCloser(QObject):
    """Closes the SQLite handle when the page's C++ object is destroyed.

    The slot cannot live on the page itself: Qt auto-disconnects a bound
    method whose receiver is the object being destroyed, so
    ``self.destroyed.connect(self.close_db)`` would never run. This tiny
    receiver owns a shared box instead, so it stays alive independently.
    """

    def __init__(self, box: dict[str, sqlite3.Connection | None], parent=None):
        super().__init__(parent)
        self._box = box

    def close(self, *_args) -> None:
        conn = self._box.get("conn")
        self._box["conn"] = None
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:  # already closed
                pass


class MemoryGraphView(QWidget):
    """A QPainter view of one ``MemoryGraph``: edges first, then nodes by kind.

    The widget stores the graph it was handed and the layout from
    ``memory_graph.layout``; it never builds or queries anything itself. With
    no nodes it paints a centred hint (missing database, unreadable file, or
    an empty store).

    Selection (row 2512) is a view concern: clicking within a node's reach
    selects it and paints a ring; clicking empty space clears. A mouse hover
    switches to a pointing-hand cursor, and Tab + arrow keys walk a keyboard
    cursor that Enter commits. Every change is reported through
    :attr:`selectionChanged` (a node id, or ``None`` when cleared) and through
    the optional :meth:`set_selection_callback` callable, so the hosting page
    can show details without the view knowing about it.
    """

    selectionChanged = Signal(object)

    MARGIN = 16.0
    MIN_HEIGHT = 260

    #: Extra points around a node's painted radius that still count as a hit.
    #: The glow already reads as "this node"; a 5 px slop makes small nodes
    #: clickable without letting neighbouring rings overlap in dense rings.
    HIT_SLOP = 5.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self._graph = memory_graph.MemoryGraph(nodes=[], edges=[])
        self._positions: dict[str, tuple[float, float]] = {}
        self._centres: dict[str, QPointF] = {}
        self._centres_rect: QRectF | None = None
        self._hovered: str | None = None
        self._selected: str | None = None
        self._keyboard_index: int | None = None
        self._selection_callback = None
        self._message = ""
        self._state = "missing"
        self._paint_errors: set[str] = set()
        self.setMinimumHeight(self.MIN_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setAccessibleName("Memory graph")

    # -- data --------------------------------------------------------------

    def set_graph(
        self,
        graph: memory_graph.MemoryGraph,
        *,
        state: str = "ok",
        message: str = "",
    ) -> None:
        """Install one graph (capped) and its empty-state hint.

        A new graph invalidates any selection: ids may disappear, and the
        page must not keep showing details for a node that is no longer
        drawn. The clear is reported like any other selection change.
        """
        had_selection = self._selected is not None
        graph = cap_graph(graph)
        self._graph = graph
        self._positions = memory_graph.layout(graph.nodes)
        self._centres = {}
        self._centres_rect = None
        self._hovered = None
        self._selected = None
        self._keyboard_index = None
        self._state = str(state)
        self._message = str(message or "")
        self.update()
        if had_selection:
            self._report_selection(None)

    def state(self) -> str:
        return self._state

    def nodes(self) -> tuple[memory_graph.GraphNode, ...]:
        return tuple(self._graph.nodes)

    def edges(self) -> tuple[memory_graph.GraphEdge, ...]:
        return tuple(self._graph.edges)

    def node_count(self) -> int:
        return len(self._graph.nodes)

    def edge_count(self) -> int:
        return len(self._graph.edges)

    def positions(self) -> dict[str, tuple[float, float]]:
        return dict(self._positions)

    def node_centres(self) -> dict[str, QPointF]:
        """Device coordinates of each painted node centre (valid after a paint)."""
        return dict(self._ensure_centres())

    def hovered_id(self) -> str | None:
        return self._hovered

    def message_text(self) -> str:
        return self._message

    def set_message(self, message: str) -> None:
        """Replace the empty-state hint without touching the graph."""
        self._message = str(message or "")
        self.update()

    # -- selection ---------------------------------------------------------

    def selected_id(self) -> str | None:
        """The id of the selected node, or None when nothing is selected."""
        return self._selected

    def selected_node(self) -> memory_graph.GraphNode | None:
        if self._selected is None:
            return None
        return next((node for node in self._graph.nodes if node.id == self._selected), None)

    def select_node(self, node_id: object) -> bool:
        """Select a node by id; ``None`` clears. Unknown ids are ignored."""
        if node_id is None:
            return self.clear_selection()
        text = str(node_id)
        node = next((item for item in self._graph.nodes if item.id == text), None)
        if node is None:
            return False
        self._set_selected(node.id)
        return True

    def clear_selection(self) -> bool:
        """Drop the selection and report it; False when nothing was selected."""
        if self._selected is None:
            return False
        self._set_selected(None)
        return True

    def keyboard_index(self) -> int | None:
        """Index of the arrow-key cursor in :meth:`nodes`, or None."""
        return self._keyboard_index

    def set_selection_callback(self, callback) -> None:
        """Call ``callback(node_id)`` on every selection change (id or None).

        The Qt signal already is a callback; this hook is for hosts that
        prefer a plain callable. A broken callback is logged, never raised
        into a paint or a key press.
        """
        self._selection_callback = callback

    def _report_selection(self, node_id: str | None) -> None:
        self.selectionChanged.emit(node_id)
        callback = self._selection_callback
        if callback is None:
            return
        try:
            callback(node_id)
        except Exception:  # noqa: BLE001 - a host bug must not break input
            log.warning("memory graph selection callback failed", exc_info=True)

    def _set_selected(self, node_id: str | None) -> None:
        if node_id == self._selected:
            return
        self._selected = node_id
        order = [node.id for node in self._graph.nodes]
        if node_id is None:
            self._keyboard_index = None
        elif node_id in order:
            self._keyboard_index = order.index(node_id)
        self.update()
        self._report_selection(node_id)

    # -- hit testing -------------------------------------------------------

    def _radius(self, node: memory_graph.GraphNode) -> float:
        base = KIND_BASE_RADIUS.get(node.kind, 3.5)
        return min(12.0, base + 1.4 * math.sqrt(max(1.0, float(node.weight))))

    def _inner_rect(self) -> QRectF:
        """The painted area, matching the inset paintEvent uses (6 px border)."""
        return QRectF(self.rect()).adjusted(6.0, 6.0, -6.0, -6.0)

    def _compute_centres(self, rect: QRectF) -> dict[str, QPointF]:
        width = max(1.0, rect.width() - 2.0 * self.MARGIN)
        height = max(1.0, rect.height() - 2.0 * self.MARGIN)
        centres: dict[str, QPointF] = {}
        for node in self._graph.nodes:
            position = self._positions.get(node.id)
            if position is None:
                continue
            centres[node.id] = QPointF(
                rect.left() + self.MARGIN + position[0] * width,
                rect.top() + self.MARGIN + position[1] * height,
            )
        return centres

    def _ensure_centres(self) -> dict[str, QPointF]:
        """Centres for the current size; keeps click/hover working pre-paint."""
        rect = self._inner_rect()
        if self._centres_rect != rect:
            self._centres = self._compute_centres(rect)
            self._centres_rect = QRectF(rect)
        return self._centres

    # -- hover / click -----------------------------------------------------

    def hover_at(self, x: float, y: float) -> str | None:
        """The node within reach of a point, or None (also used by tests)."""
        best: str | None = None
        best_distance = 0.0
        centres = self._ensure_centres()
        for node in self._graph.nodes:
            centre = centres.get(node.id)
            if centre is None:
                continue
            distance = math.hypot(x - centre.x(), y - centre.y())
            if (
                distance <= self._radius(node) + self.HIT_SLOP
                and (best is None or distance < best_distance)
            ):
                best = node.id
                best_distance = distance
        return best

    def _sync_cursor(self) -> None:
        shape = (
            Qt.CursorShape.PointingHandCursor
            if self._hovered is not None
            else Qt.CursorShape.ArrowCursor
        )
        if self.cursor().shape() != shape:
            self.setCursor(shape)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        point = event.position()
        hovered = self.hover_at(point.x(), point.y())
        if hovered != self._hovered:
            self._hovered = hovered
            self.update()
        self._sync_cursor()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            point = event.position()
            # Clicking empty space passes None, which clears an active
            # selection; clicking a node selects it and moves the keyboard
            # cursor there, so arrows continue from what was clicked.
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self._set_selected(self.hover_at(point.x(), point.y()))
            event.accept()
            return
        super().mousePressEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._hovered is not None:
            self._hovered = None
            self.update()
        self._sync_cursor()
        super().leaveEvent(event)

    # -- keyboard ----------------------------------------------------------

    def _set_keyboard_index(self, index: int) -> None:
        count = len(self._graph.nodes)
        if not count:
            return
        self._keyboard_index = max(0, min(count - 1, int(index)))
        self.update()

    def _step_keyboard(self, step: int) -> None:
        count = len(self._graph.nodes)
        if not count:
            return
        if self._keyboard_index is None:
            self._set_keyboard_index(0 if step > 0 else count - 1)
            return
        self._set_keyboard_index((self._keyboard_index + step) % count)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        key = event.key()
        if key in (Qt.Key.Key_Right, Qt.Key.Key_Down):
            self._step_keyboard(1)
            event.accept()
            return
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Up):
            self._step_keyboard(-1)
            event.accept()
            return
        if key == Qt.Key.Key_Home:
            self._set_keyboard_index(0)
            event.accept()
            return
        if key == Qt.Key.Key_End:
            self._set_keyboard_index(len(self._graph.nodes) - 1)
            event.accept()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            if self._keyboard_index is not None and self._graph.nodes:
                index = min(self._keyboard_index, len(self._graph.nodes) - 1)
                self._set_selected(self._graph.nodes[index].id)
            event.accept()
            return
        super().keyPressEvent(event)

    def focusInEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.update()
        super().focusInEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.update()
        super().focusOutEvent(event)

    # -- painting ----------------------------------------------------------

    @_safe_paint
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect())
        theme = paint_theme_of(self)
        painter.fillRect(rect, hud_colour("panel_bottom", theme=theme))
        border = rect.adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(hud_colour("line_soft", theme=theme), 1.0))
        painter.drawRoundedRect(border, 12.0, 12.0)
        inner = rect.adjusted(6.0, 6.0, -6.0, -6.0)
        if inner.width() <= 4 or inner.height() <= 4:
            painter.end()
            return

        centres = self._compute_centres(inner)
        self._centres = centres
        self._centres_rect = QRectF(inner)

        # Edges first: the nodes paint over the line ends.
        for edge in self._graph.edges:
            start = centres.get(edge.src)
            end = centres.get(edge.dst)
            if start is None or end is None:
                continue
            colour = hud_colour("line", theme=theme)
            colour.setAlpha(min(210, 55 + int(28 * max(1.0, float(edge.weight)))))
            width = 0.8 + min(1.4, 0.25 * max(1.0, float(edge.weight)))
            painter.setPen(QPen(colour, width))
            painter.drawLine(start, end)

        # Then nodes, by family, each with a faint halo for the mockup glow.
        for node in self._graph.nodes:
            centre = centres.get(node.id)
            if centre is None:
                continue
            colour = _kind_colour(node.kind, theme)
            radius = self._radius(node)
            halo = QColor(colour)
            halo.setAlpha(38)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(halo)
            painter.drawEllipse(centre, radius * 1.9, radius * 1.9)
            painter.setBrush(colour)
            painter.drawEllipse(centre, radius, radius)

        if self._selected is not None:
            node = next((item for item in self._graph.nodes if item.id == self._selected), None)
            centre = centres.get(self._selected)
            if node is not None and centre is not None:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(_kind_colour(node.kind, theme), 2.0))
                reach = self._radius(node) + 3.2
                painter.drawEllipse(centre, reach, reach)

        if self.hasFocus() and self._keyboard_index is not None and self._graph.nodes:
            index = min(self._keyboard_index, len(self._graph.nodes) - 1)
            node = self._graph.nodes[index]
            centre = centres.get(node.id)
            if node is not None and centre is not None and node.id != self._selected:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                cursor_pen = QPen(
                    hud_colour("text_hi", 170, theme=theme), 1.3, Qt.PenStyle.DashLine
                )
                painter.setPen(cursor_pen)
                reach = self._radius(node) + 4.5
                painter.drawEllipse(centre, reach, reach)

        if self._hovered is not None:
            node = next((item for item in self._graph.nodes if item.id == self._hovered), None)
            centre = centres.get(self._hovered)
            if node is not None and centre is not None:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(hud_colour("text_hi", 235, theme=theme), 1.6))
                reach = self._radius(node) + 4.0
                painter.drawEllipse(centre, reach, reach)

        if not self._graph.nodes and self._message:
            font = QFont(self.font())
            font.setPixelSize(design.TYPE_SCALE["body"])
            painter.setFont(font)
            painter.setPen(hud_colour("dim", theme=theme))
            flags = int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextWordWrap)
            painter.drawText(inner.adjusted(14.0, 14.0, -14.0, -14.0), flags, self._message)
        if self.hasFocus():
            # A custom-painted widget owns its focus look; the ring says
            # "Tab landed here" before any node is chosen.
            a11y.paint_focus_ring(
                painter,
                border.adjusted(2.0, 2.0, -2.0, -2.0),
                hud_colour("cyan", theme=theme),
                10.0,
                1.4,
            )
        painter.end()


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------


class HudMemoryPage(QWidget):
    """Read-only memory console: stats, painted graph, ask box, recall samples."""

    def __init__(
        self,
        window=None,
        *,
        db_path: str | Path | None = None,
        language: str | None = None,
        name: str | None = None,
    ):
        super().__init__()
        self.setObjectName("hudPage")
        self.window_ref = window
        self.agent_name = _page_agent_name(window, name)
        self._theme = page_theme(window)
        self._language = i18n.normalize(language or getattr(window, "language", None))
        self.db_path = resolve_db_path(window, db_path)
        self._conn: sqlite3.Connection | None = None
        self._conn_box: dict[str, sqlite3.Connection | None] = {"conn": None}
        self._closer = _ConnectionCloser(self._conn_box)
        self._state = "missing"
        self._error = ""
        self._stats = memory_graph.GraphStats()
        self._recall: list[tuple[str, float | None]] = [
            (query, None) for query in RECALL_QUERIES
        ]
        self._last_hits: list[memory_graph.MemoryHit] = []
        self._last_query = ""
        self._full_graph = memory_graph.MemoryGraph(nodes=[], edges=[])
        self._search_query = ""
        self.search_rows: list[QLabel] = []
        self._ask_key = "hud.memory.ask.hint"
        self._ask_args: dict[str, Any] = {"k": ASK_K}
        self._full_node_count = 0
        self._labels: list[tuple[QLabel, str]] = []
        self._paint_errors: set[str] = set()
        self._read_errors: set[str] = set()
        self._refreshing = False
        self._refresh_count = 0
        self._shown_once = False
        self._build()
        self.apply_theme()
        # Offscreen is the normal case for tests and for the window's stacked
        # panels: the page is populated before anyone shows it.
        self.refresh()
        self._apply_a11y()
        # A dedicated receiver: a bound method on this page would be
        # auto-disconnected before Qt emits ``destroyed``.
        self.destroyed.connect(self._closer.close)
        if window is not None:
            try:
                window.hud_memory_page = self
            except AttributeError:  # a frozen/foreign host: the page still works
                pass

    # -- i18n --------------------------------------------------------------

    def _t(self, key: str, **kwargs) -> str:
        text = i18n.t(key, self._language)
        kwargs.setdefault("name", self.agent_name)
        kwargs.setdefault("k", ASK_K)  # the ask hint says "Top {k} matches"
        try:
            return text.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            return text

    @property
    def language(self) -> str:
        return self._language

    def set_language(self, language: str | None) -> None:
        """Switch the console between en and hi_en without rebuilding it."""
        self._language = i18n.normalize(language)
        self._retranslate()

    def _label(self, key: str, name: str) -> QLabel:
        label = QLabel(self._t(key))
        label.setObjectName(name)
        self._labels.append((label, key))
        return label

    def _retranslate(self) -> None:
        for label, key in self._labels:
            label.setText(self._t(key))
        for key, stat in self.stat_cells.items():
            stat.set_caption(self._t(STAT_CAPTIONS[key]))
        self.ask_input.setPlaceholderText(self._t("hud.memory.ask.placeholder"))
        self.ask_button.setText(self._t("hud.memory.ask.button"))
        self.refresh_button.setText(self._t("hud.memory.refresh"))
        self.details_ask_button.setText(self._t("hud.memory.details.ask"))
        self.details_clear_button.setText(self._t("hud.memory.details.clear"))
        self.search_bar.edit.setPlaceholderText(self._t("memory.search_placeholder"))
        self._render_stats()
        self._render_graph_labels()
        self._render_details(self.selected_node())
        if hasattr(self, "facts_card"):
            self.facts_card.retranslate()
        self._render_recall()
        self._render_status()
        self.apply_search(self.search_bar.text())
        if self._last_hits:
            self._render_hits(self._last_hits, self._last_query)
        else:
            self._set_ask_status(self._ask_key, **self._ask_args)
        self.hint.setText(self._hint_text())
        self.hint.setVisible(bool(self.hint.text()))
        self._apply_a11y()
        self.graph_view.set_message(self._graph_message())
        self.update()

    # -- layout ------------------------------------------------------------

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(10)
        layout.addLayout(self._build_top())
        layout.addWidget(self._build_stats())
        self.hint = QLabel("")
        self.hint.setObjectName("hudDetail")
        self.hint.setWordWrap(True)
        self.hint.setVisible(False)
        layout.addWidget(self.hint)
        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self._build_graph_card(), 3)
        side = QVBoxLayout()
        side.setSpacing(10)
        side.addWidget(self._build_ask_card())
        side.addWidget(self._build_recall_card())
        self.facts_card = FactsCard(
            self.window_ref,
            t=self._t,
            language=self._language,
            memory_db_path=self.db_path,
            on_deleted=self._on_facts_deleted,
        )
        side.addWidget(self.facts_card)
        side.addStretch(1)
        body.addLayout(side, 2)
        layout.addLayout(body, 1)

    def _build_top(self) -> QHBoxLayout:
        strip = QHBoxLayout()
        strip.setSpacing(12)
        title_box = QVBoxLayout()
        title_box.setSpacing(1)
        self.title_label = self._label("hud.memory.title", "hudBrand")
        self.subtitle = self._label("hud.memory.subtitle", "hudBrandSub")
        self.subtitle.setWordWrap(True)
        title_box.addWidget(self.title_label)
        title_box.addWidget(self.subtitle)
        strip.addLayout(title_box)
        strip.addStretch(1)
        self.updated = QLabel(self._t("hud.memory.updated"))
        self.updated.setObjectName("hudUpdated")
        self.updated.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        strip.addWidget(self.updated)
        self.refresh_button = QPushButton(self._t("hud.memory.refresh"))
        self.refresh_button.setObjectName("ghost")
        self.refresh_button.clicked.connect(self.refresh)
        strip.addWidget(self.refresh_button)
        return strip

    def _build_stats(self) -> HudCard:
        self.stats_card = HudCard()
        self.stats_card.body.addWidget(self._label("hud.memory.stats.title", "hudSectionKicker"))
        host = QWidget()
        self.stats_grid_host = host
        grid = QGridLayout(host)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(6)
        self.stat_cells: dict[str, HudStat] = {}
        for index, key in enumerate(STAT_CAPTIONS):
            stat = HudStat(
                self._t(STAT_CAPTIONS[key]),
                DASH,
                caption_name="hudCellCaption",
                value_name="hudTileValue",
                stretch=False,
            )
            grid.addWidget(stat, index // 4, index % 4)
            self.stat_cells[key] = stat
        self.stats_card.body.addWidget(host)
        # An empty store gets one explicit sentence, not eight dashes or zeros.
        self.stats_empty = QLabel(self._t("hud.memory.empty_state"))
        self.stats_empty.setWordWrap(True)
        self.stats_empty.setObjectName("hudDetail")
        self.stats_empty.setVisible(False)
        self.stats_card.body.addWidget(self.stats_empty)
        return self.stats_card

    def _build_graph_card(self) -> HudCard:
        self.graph_card = HudCard()
        header = QHBoxLayout()
        header.setSpacing(8)
        header.addWidget(self._label("hud.memory.graph.title", "hudSectionKicker"))
        header.addStretch(1)
        self.graph_count = QLabel(DASH)
        self.graph_count.setObjectName("hudDetail")
        header.addWidget(self.graph_count)
        self.graph_card.body.addLayout(header)
        self.graph_hint = self._label("hud.memory.graph.hint", "hudDetail")
        self.graph_hint.setWordWrap(True)
        self.graph_card.body.addWidget(self.graph_hint)
        self.capped_label = QLabel("")
        self.capped_label.setObjectName("hudUpdated")
        self.capped_label.setVisible(False)
        self.graph_card.body.addWidget(self.capped_label)
        self.graph_view = MemoryGraphView()
        self.graph_view.selectionChanged.connect(self._on_node_selected)
        self.graph_card.body.addWidget(self.graph_view, 1)
        self.details_panel = self._build_details_panel()
        self.graph_card.body.addWidget(self.details_panel)
        self._render_details(None)
        return self.graph_card

    def _build_details_panel(self) -> QFrame:
        """The pane under the graph: default hint, or the selected node (row 2512)."""
        panel = QFrame()
        panel.setObjectName("hudNodeDetails")
        body = QVBoxLayout(panel)
        body.setContentsMargins(0, 4, 0, 0)
        body.setSpacing(4)
        header = QHBoxLayout()
        header.setSpacing(8)
        header.addWidget(self._label("hud.memory.details.title", "hudSectionKicker"))
        header.addStretch(1)
        self.details_ask_button = QPushButton(self._t("hud.memory.details.ask"))
        self.details_ask_button.setObjectName("ghost")
        self.details_ask_button.clicked.connect(lambda *_args: self.ask_about_selected())
        header.addWidget(self.details_ask_button)
        self.details_clear_button = QPushButton(self._t("hud.memory.details.clear"))
        self.details_clear_button.setObjectName("ghost")
        # clicked sends a bool; clear_selection() takes no argument.
        self.details_clear_button.clicked.connect(lambda *_args: self.clear_selection())
        self.details_clear_button.setEnabled(False)
        header.addWidget(self.details_clear_button)
        body.addLayout(header)

        # The default pane - what the card shows before anything is picked.
        self.details_hint = self._label("hud.memory.details.hint", "hudDetail")
        self.details_hint.setWordWrap(True)
        body.addWidget(self.details_hint)

        self.details_label = QLabel("")
        self.details_label.setObjectName("hudRowValue")
        self.details_label.setWordWrap(True)
        self.details_label.setTextFormat(Qt.TextFormat.PlainText)
        body.addWidget(self.details_label)

        meta = QHBoxLayout()
        meta.setSpacing(12)
        self.details_kind = QLabel("")
        self.details_kind.setObjectName("hudDetail")
        self.details_kind.setTextFormat(Qt.TextFormat.PlainText)
        self.details_weight = QLabel("")
        self.details_weight.setObjectName("hudDetail")
        self.details_weight.setTextFormat(Qt.TextFormat.PlainText)
        meta.addWidget(self.details_kind)
        meta.addWidget(self.details_weight)
        meta.addStretch(1)
        body.addLayout(meta)

        self.details_neighbours_header = QLabel("")
        self.details_neighbours_header.setObjectName("hudSectionKicker")
        body.addWidget(self.details_neighbours_header)
        # A hub may list twelve rows; the pane scrolls instead of growing the
        # card past the window and clipping the last rows.
        self.details_neighbours_host = QWidget()
        neighbours_layout = QVBoxLayout(self.details_neighbours_host)
        neighbours_layout.setContentsMargins(0, 0, 0, 0)
        neighbours_layout.setSpacing(2)
        self.details_neighbours_label = QLabel("")
        self.details_neighbours_label.setObjectName("hudDetail")
        self.details_neighbours_label.setWordWrap(True)
        self.details_neighbours_label.setTextFormat(Qt.TextFormat.PlainText)
        neighbours_layout.addWidget(self.details_neighbours_label)
        neighbours_layout.addStretch(1)
        self.details_neighbours_scroll = QScrollArea()
        self.details_neighbours_scroll.setWidgetResizable(True)
        self.details_neighbours_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.details_neighbours_scroll.setWidget(self.details_neighbours_host)
        self.details_neighbours_scroll.setMinimumHeight(0)
        self.details_neighbours_scroll.setMaximumHeight(110)
        body.addWidget(self.details_neighbours_scroll, 1)

        self._details_dynamic = (
            self.details_label,
            self.details_kind,
            self.details_weight,
            self.details_ask_button,
            self.details_neighbours_header,
            self.details_neighbours_scroll,
        )
        self.details_neighbours: list[tuple[str, str]] = []
        return panel

    def _build_ask_card(self) -> HudCard:
        self.ask_card = HudCard()
        self.ask_card.body.addWidget(self._label("hud.memory.ask.title", "hudSectionKicker"))
        self.search_bar = hud_search.SearchBar(
            self.ask_card,
            placeholder=self._t("memory.search_placeholder"),
            on_change=self._on_search,
            accessible_name=self._t("memory.search"),
            accessible_description="Filters the memory graph and lists matching nodes.",
        )
        self.search_bar.setMaximumWidth(360)
        self.ask_card.body.addWidget(self.search_bar)
        self.search_status = QLabel("")
        self.search_status.setObjectName("hudDetail")
        self.search_status.setWordWrap(True)
        self.search_status.setVisible(False)
        self.ask_card.body.addWidget(self.search_status)
        self.search_results_host = QWidget()
        self.search_results_layout = QVBoxLayout(self.search_results_host)
        self.search_results_layout.setContentsMargins(0, 0, 0, 0)
        self.search_results_layout.setSpacing(4)
        self.search_results_layout.addStretch(1)
        self.search_results_scroll = QScrollArea()
        self.search_results_scroll.setWidgetResizable(True)
        self.search_results_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.search_results_scroll.setWidget(self.search_results_host)
        self.search_results_scroll.setMinimumHeight(0)
        self.search_results_scroll.setMaximumHeight(140)
        self.search_results_scroll.setVisible(False)
        self.ask_card.body.addWidget(self.search_results_scroll)
        self.ask_hint = self._label("hud.memory.ask.hint", "hudDetail")
        self.ask_hint.setWordWrap(True)
        self.ask_card.body.addWidget(self.ask_hint)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.ask_input = QLineEdit()
        self.ask_input.setPlaceholderText(self._t("hud.memory.ask.placeholder"))
        self.ask_input.returnPressed.connect(self.ask)
        row.addWidget(self.ask_input, 1)
        self.ask_button = QPushButton(self._t("hud.memory.ask.button"))
        self.ask_button.setObjectName("accent")
        # clicked sends a bool; ask(query=None) would read it as the question.
        self.ask_button.clicked.connect(lambda *_args: self.ask())
        row.addWidget(self.ask_button)
        self.ask_card.body.addLayout(row)
        self.ask_status = QLabel("")
        self.ask_status.setObjectName("hudDetail")
        self.ask_status.setWordWrap(True)
        self.ask_card.body.addWidget(self.ask_status)
        self.ask_results_host = QWidget()
        self.ask_results_layout = QVBoxLayout(self.ask_results_host)
        self.ask_results_layout.setContentsMargins(0, 0, 0, 0)
        self.ask_results_layout.setSpacing(6)
        self.ask_results_layout.addStretch(1)
        self.ask_scroll = QScrollArea()
        self.ask_scroll.setWidgetResizable(True)
        self.ask_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.ask_scroll.setWidget(self.ask_results_host)
        self.ask_scroll.setMinimumHeight(90)
        self.ask_scroll.setMaximumHeight(220)
        self.ask_card.body.addWidget(self.ask_scroll, 1)
        self.ask_rows: list[QLabel] = []
        return self.ask_card

    def _build_recall_card(self) -> HudCard:
        self.recall_card = HudCard()
        self.recall_card.body.addWidget(self._label("hud.memory.recall.title", "hudSectionKicker"))
        self.recall_hint = self._label("hud.memory.recall.hint", "hudDetail")
        self.recall_hint.setWordWrap(True)
        self.recall_card.body.addWidget(self.recall_hint)
        self.recall_rows: list[QLabel] = []
        for _ in RECALL_QUERIES:
            row = QLabel(DASH)
            row.setObjectName("hudDetail")
            row.setWordWrap(True)
            self.recall_card.body.addWidget(row)
            self.recall_rows.append(row)
        return self.recall_card

    # -- data --------------------------------------------------------------

    def connection(self) -> sqlite3.Connection | None:
        return self._conn_box["conn"]

    def state(self) -> str:
        """``ok``, ``missing`` or ``unreadable``."""
        return self._state

    def stats(self) -> memory_graph.GraphStats:
        return self._stats

    def recall_samples(self) -> tuple[tuple[str, float | None], ...]:
        return tuple(self._recall)

    def last_hits(self) -> tuple[memory_graph.MemoryHit, ...]:
        return tuple(self._last_hits)

    def close_db(self) -> None:
        """Close the read-only connection (idempotent; also runs on destroy)."""
        conn, self._conn = self._conn, None
        self._conn_box["conn"] = None
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:  # already closed / never opened
                pass
        self.facts_card.close()

    def __del__(self) -> None:
        try:
            self.close_db()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass

    def _display_path(self) -> str:
        text = str(self.db_path)
        try:
            home = str(Path.home())
        except RuntimeError:  # no home directory available
            return text
        return text.replace(home, "~", 1) if home and text.startswith(home) else text

    def _open(self) -> sqlite3.Connection | None:
        """Open + sanity-check the store; sets ``_state``/``_error``."""
        if not self.db_path.exists():
            self._state, self._error = "missing", ""
            return None
        try:
            conn = memory_graph.open_readonly(self.db_path)
        except sqlite3.Error as exc:
            self._state, self._error = "unreadable", str(exc)
            return None
        try:
            conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
        except sqlite3.Error as exc:  # not a SQLite file, or not readable
            self._state, self._error = "unreadable", str(exc)
            conn.close()
            return None
        self._state, self._error = "ok", ""
        # Facts live in a sibling facts.db (row 2599): attach it read-only so
        # they paint as graph nodes alongside chunks and sessions. A missing
        # file is fine - the list simply shows its empty state.
        facts_db = resolve_facts_db(self.db_path)
        if facts_db is not None:
            try:
                conn.execute("ATTACH DATABASE ? AS facts", (str(facts_db),))
            except sqlite3.Error:  # a read-only host: chunks still render
                pass
        return conn

    def _on_facts_deleted(self) -> None:
        """A confirmed fact delete: rebuild so the node and the counts drop."""
        self.refresh()

    def _sample_recall(self, conn: sqlite3.Connection) -> list[tuple[str, float | None]]:
        # No chunks means the probes would all return [] quickly: a timing
        # there measures nothing, so the console shows "no sample" instead.
        if memory_graph.count_rows(conn, "memory_fts") <= 0:
            return [(query, None) for query in RECALL_QUERIES]
        samples: list[tuple[str, float | None]] = []
        for query in RECALL_QUERIES:
            try:
                timing = memory_graph.recall_probe(conn, [query], ASK_K)
                value = float(timing["median_ms"]) if timing.get("runs") else None
            except Exception:  # noqa: BLE001 - one probe is a dash, never a crash
                value = None
            samples.append((query, value))
        return samples

    def refresh(self) -> None:
        """Reopen the store and re-read stats, graph and recall samples.

        Never raises and never leaves the page blank. A file that will not open
        is ``missing`` / ``unreadable`` with one plain line; a read that fails
        halfway records the same line, keeps whatever did render and logs the
        traceback once, so a broken store is a reason on screen rather than an
        empty console.
        """
        if self._refreshing:  # a nested refresh would fight the outer one
            return
        self._refreshing = True
        try:
            graph = memory_graph.MemoryGraph(nodes=[], edges=[])
            stats = memory_graph.GraphStats()
            recall = [(query, None) for query in RECALL_QUERIES]
            full_nodes = 0
            self.close_db()
            conn = self._open()
            if conn is not None:
                self._conn = conn
                self._conn_box["conn"] = conn
                try:
                    full = memory_graph.build_graph(conn, GRAPH_NODE_CAP)
                    full_nodes = len(full.nodes)
                    graph = cap_graph(full)
                except Exception as exc:  # noqa: BLE001 - never a blank page
                    self._read_failed(exc, "graph")
                try:
                    stats = memory_graph.graph_stats(conn, graph=graph, queries=())
                    recall = self._sample_recall(conn)
                    median, p95, runs = _recall_summary(recall)
                    stats.recall_ms_median = median if runs else 0.0
                    stats.recall_ms_p95 = p95 if runs else 0.0
                except Exception as exc:  # noqa: BLE001 - same rule for the strip
                    self._read_failed(exc, "stats")
            self._stats = stats
            self._recall = recall
            self._full_node_count = full_nodes
            self._full_graph = graph
            self.graph_view.set_graph(graph, state=self._state, message="")
            self.graph_view.set_message(self._graph_message())
            self._render_stats()
            self._render_recall()
            self._render_graph_labels()
            self._set_ask_status(self._ask_key, **self._ask_args)
            self.hint.setText(self._hint_text())
            self.hint.setVisible(bool(self.hint.text()))
            self._render_status()
            self._apply_a11y()
            self.facts_card.refresh()
            self.apply_search(self.search_bar.text())  # keep an active filter live
            self.update()
            self._refresh_count += 1
        finally:
            self._refreshing = False

    def _read_failed(self, exc: BaseException, where: str) -> None:
        """Turn one failed read into the page's one-line ``unreadable`` state."""
        detail = str(exc).strip() or type(exc).__name__
        self._state, self._error = "unreadable", detail
        key = f"{where}: {detail}"
        if key not in self._read_errors:  # one traceback per distinct failure
            self._read_errors.add(key)
            log.warning(
                "memory console could not read the %s: %s", where, detail, exc_info=True
            )

    def refresh_count(self) -> int:
        """How many times this page has finished a read (tests / diagnostics)."""
        return self._refresh_count

    # -- rendering ---------------------------------------------------------

    def _render_status(self) -> None:
        key = (
            "hud.memory.updated"
            if self._state == "ok"
            else "hud.memory.status_missing"
            if self._state == "missing"
            else "hud.memory.status_unreadable"
        )
        self.updated.setText(self._t(key))

    def _render_stats(self) -> None:
        ok = self._state == "ok"
        stats = self._stats
        empty = not ok or (
            stats.nodes == 0
            and stats.edges == 0
            and stats.chunks == 0
            and stats.facts == 0
            and stats.conversations == 0
        )
        self.stats_empty.setVisible(empty)
        self.stats_grid_host.setVisible(not empty)
        if empty:
            # No dashes or zeros left behind in the hidden tiles either.
            for stat in self.stat_cells.values():
                stat.set_value("")
            return
        values = {
            "nodes": _count(stats.nodes),
            "edges": _count(stats.edges),
            "chunks": _count(stats.chunks),
            "facts": _count(stats.facts),
            "conversations": _count(stats.conversations),
            "recall_median": _millis(stats.recall_ms_median),
            "recall_p95": _millis(stats.recall_ms_p95),
            "last_updated": _stamp(stats.last_updated),
        }
        for key, stat in self.stat_cells.items():
            stat.set_value(values[key])

    def _render_recall(self) -> None:
        for index, row in enumerate(self.recall_rows):
            query, value = self._recall[index] if index < len(self._recall) else (RECALL_QUERIES[index], None)
            ms = _ms_text(value) if value is not None else ""
            if value is None:
                row.setText(self._t("hud.memory.recall.none", query=query))
                row.setAccessibleName(self._t("hud.memory.recall.none", query=query))
            else:
                row.setText(self._t("hud.memory.recall.row", query=query, ms=ms))
                row.setAccessibleName(self._t("hud.memory.recall.row", query=query, ms=ms))

    def _render_graph_labels(self) -> None:
        empty = self._t("hud.memory.empty_state")
        if self._state != "ok":
            self.graph_count.setText(empty)
            self.capped_label.setText("")
            self.capped_label.setVisible(False)
            return
        drawn = self.graph_view.node_count()
        if drawn == 0 and self._full_node_count == 0:
            # Nothing remembered: say so instead of "0 nodes · 0 edges".
            self.graph_count.setText(empty)
            self.capped_label.setText("")
            self.capped_label.setVisible(False)
            return
        self.graph_count.setText(
            self._t(
                "hud.memory.graph.count",
                nodes=_count(drawn),
                edges=_count(self.graph_view.edge_count()),
            )
        )
        if self._search_query:
            # The view is showing a filtered subgraph, not a cap: the "showing
            # N of M" line would misread as truncation.
            self.capped_label.setText("")
            self.capped_label.setVisible(False)
            return
        capped = self._full_node_count > drawn
        self.capped_label.setText(
            self._t(
                "hud.memory.graph.capped",
                shown=_count(drawn),
                total=_count(self._full_node_count),
            )
            if capped
            else ""
        )
        self.capped_label.setVisible(capped)

    # -- selection (row 2512) ----------------------------------------------

    def selected_id(self) -> str | None:
        """The drawn node the user picked, or None (nothing selected)."""
        return self.graph_view.selected_id()

    def selected_node(self) -> memory_graph.GraphNode | None:
        return self.graph_view.selected_node()

    def select_node(self, node_id: object) -> bool:
        """Select a drawn node by id; unknown ids leave the selection alone."""
        return self.graph_view.select_node(node_id)

    def clear_selection(self) -> bool:
        """Clear the graph selection; the details pane returns to its hint."""
        return self.graph_view.clear_selection()

    def ask_about_selected(self) -> bool:
        """Prefill the ask box with the selected node's label (no query sent)."""
        node = self.selected_node()
        if node is None:
            return False
        self.ask_input.setText(node.label)
        self.ask_input.setCursorPosition(len(node.label))
        self.ask_input.setFocus(Qt.FocusReason.OtherFocusReason)
        return True

    def _on_node_selected(self, node_id: object) -> None:
        # The view owns the truth (ids can vanish on refresh); re-read it
        # instead of trusting the emitted value.
        self._render_details(self.graph_view.selected_node() if node_id is not None else None)

    def _kind_text(self, kind: str) -> str:
        key = f"hud.memory.kind.{kind}"
        text = self._t(key)
        return kind if text == key else text

    def neighbours_of(
        self, node_id: str, limit: int = DETAIL_NEIGHBOUR_CAP
    ) -> list[tuple[str, str]]:
        """``(edge kind, neighbour label)`` rows for one node, capped.

        The full graph is the source, not the filtered view, so selecting a
        node while a search narrows the picture still lists every edge the
        store knows about. Duplicate ``(kind, label)`` pairs collapse; order
        follows the graph's deterministic edge order.
        """
        graph = self._full_graph
        nodes = {node.id: node for node in graph.nodes}
        if node_id not in nodes:
            graph = memory_graph.MemoryGraph(
                nodes=list(self.graph_view.nodes()), edges=list(self.graph_view.edges())
            )
            nodes = {node.id: node for node in graph.nodes}
        rows: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for edge in graph.edges:
            if edge.src == node_id:
                other = edge.dst
            elif edge.dst == node_id:
                other = edge.src
            else:
                continue
            neighbour = nodes.get(other)
            if neighbour is None:
                continue
            row = (str(edge.kind), neighbour.label)
            if row in seen:
                continue
            seen.add(row)
            rows.append(row)
            if len(rows) >= max(1, int(limit)):
                break
        return rows

    def _render_details(self, node: memory_graph.GraphNode | None) -> None:
        """Show the selected node, or restore the default pane on clear."""
        selected = node is not None
        for widget in self._details_dynamic:
            widget.setVisible(selected)
        self.details_hint.setVisible(not selected)
        self.details_clear_button.setEnabled(selected)
        self.details_ask_button.setEnabled(selected)
        if not selected:
            self.details_label.setText("")
            self.details_kind.setText("")
            self.details_weight.setText("")
            self.details_neighbours_header.setText("")
            self.details_neighbours_label.setText("")
            self.details_neighbours = []
            self.details_panel.setAccessibleDescription("")
            a11y.describe(
                self.details_panel, self._t("hud.memory.details.a11y"), focus=False
            )
            return
        kind_text = self._kind_text(node.kind)
        weight_text = _weight_text(node.weight)
        self.details_label.setText(node.label)
        self.details_label.setAccessibleName(node.label)
        self.details_kind.setText(self._t("hud.memory.details.kind", kind=kind_text))
        self.details_weight.setText(self._t("hud.memory.details.weight", weight=weight_text))
        self.details_neighbours = self.neighbours_of(node.id)
        self.details_neighbours_header.setText(
            self._t("hud.memory.details.neighbours", count=len(self.details_neighbours))
        )
        if self.details_neighbours:
            text = "\n".join(
                self._t("hud.memory.details.edge", kind=kind, label=label)
                for kind, label in self.details_neighbours
            )
        else:
            text = self._t("hud.memory.details.no_neighbours")
        self.details_neighbours_label.setText(text)
        summary = self._t(
            "hud.memory.details.selected",
            label=node.label,
            kind=kind_text,
            weight=weight_text,
        )
        a11y.describe(self.details_panel, self._t("hud.memory.details.a11y"), summary, focus=False)

    # -- search ------------------------------------------------------------

    def search_query(self) -> str:
        """The text the graph is currently filtered by (``""`` means full)."""
        return self._search_query

    def _on_search(self, text: str) -> None:
        self.apply_search(text)

    def apply_search(self, text: object) -> None:
        """Rebuild the graph view with the nodes matching ``text``.

        Filtering is a pure view operation: it reads the graph this page cached
        in :meth:`refresh` and never reopens the store. The empty query puts the
        full graph back, which is what the field's clear button means.
        """
        query = " ".join(str(text or "").split())
        self._search_query = query
        full = self._full_graph
        if not query:
            matched = list(full.nodes)
            graph = full
        else:
            matched = [
                node
                for node in full.nodes
                if hud_search.matches(query, node.label, node.kind)
            ]
            ids = {node.id for node in matched}
            graph = memory_graph.MemoryGraph(
                nodes=matched,
                edges=[edge for edge in full.edges if edge.src in ids and edge.dst in ids],
            )
        self.graph_view.set_graph(graph, state=self._state, message="")
        self.graph_view.set_message(self._graph_message() if not query else self._search_message())
        self._render_graph_labels()
        self._render_search_results(matched, query)

    def _search_message(self) -> str:
        if self._state != "ok":
            return self._graph_message()
        return self._t("hud.memory.ask.empty")

    def _clear_search_rows(self) -> None:
        while self.search_results_layout.count() > 1:  # the trailing stretch stays
            item = self.search_results_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.search_rows = []

    def _render_search_results(
        self, matched: list[memory_graph.GraphNode], query: str
    ) -> None:
        self._clear_search_rows()
        active = bool(query)
        self.search_status.setVisible(active)
        self.search_results_scroll.setVisible(active and bool(matched))
        if not active:
            self.search_status.setText("")
            return
        if not matched:
            self.search_status.setText(self._t("hud.memory.ask.empty"))
            return
        self.search_status.setText(
            self._t("hud.memory.ask.count", count=len(matched), query=_clip(query, 60))
        )
        for node in matched[:SEARCH_RESULT_MAX]:
            kind_key = f"hud.memory.kind.{node.kind}"
            kind_text = self._t(kind_key)
            if kind_text == kind_key:  # an unknown family from stored metadata
                kind_text = node.kind
            row = QLabel(f"{node.label} · {kind_text}")
            row.setTextFormat(Qt.TextFormat.PlainText)
            row.setObjectName("hudDetail")
            row.setWordWrap(True)
            row.setAccessibleName(f"{node.label} ({kind_text})")
            self.search_results_layout.insertWidget(self.search_results_layout.count() - 1, row)
            self.search_rows.append(row)

    def _graph_message(self) -> str:
        if self._state == "missing":
            return (
                self._t("hud.memory.empty_title")
                + "\n"
                + self._t("hud.memory.empty_hint", path=self._display_path())
            )
        if self._state == "unreadable":
            return self._t("hud.memory.unreadable", error=self._error or DASH)
        if not self.graph_view.node_count():
            return self._t("hud.memory.empty_graph")
        return ""

    def _hint_text(self) -> str:
        if self._state == "ok":
            return ""
        return self._graph_message()

    def _set_ask_status(self, key: str, **args) -> None:
        self._ask_key, self._ask_args = key, dict(args)
        self.ask_status.setText(self._t(key, **args) if key else "")

    def _clear_rows(self) -> None:
        while self.ask_results_layout.count() > 1:  # the trailing stretch stays
            item = self.ask_results_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.ask_rows = []

    def _render_hits(self, hits: list[memory_graph.MemoryHit], query: str) -> None:
        self._clear_rows()
        for hit in hits:
            metadata = dict(hit.metadata or {})
            label = str(metadata.get("label") or f"memory#{hit.id}")
            kind = str(metadata.get("kind") or memory_graph.KIND_CHUNK)
            kind_key = f"hud.memory.kind.{kind}"
            kind_text = self._t(kind_key)
            if kind_text == kind_key:  # unknown family from stored metadata
                kind_text = kind
            try:
                score = f"{float(hit.score):.3f}"
            except (TypeError, ValueError):
                score = DASH
            title = self._t("hud.memory.ask.meta", label=label, kind=kind_text, score=score)
            row = QLabel(f"{title}\n{_clip(hit.text)}")
            row.setTextFormat(Qt.TextFormat.PlainText)
            row.setObjectName("hudDetail")
            row.setWordWrap(True)
            row.setAccessibleName(title)
            row.setToolTip(_clip(hit.text, 800))
            self.ask_results_layout.insertWidget(self.ask_results_layout.count() - 1, row)
            self.ask_rows.append(row)
        count = len(hits)
        if not count:
            self._set_ask_status("hud.memory.ask.empty")
        else:
            key = "hud.memory.ask.count_one" if count == 1 else "hud.memory.ask.count"
            self._set_ask_status(key, count=count, query=_clip(query, 60))

    # -- ask ---------------------------------------------------------------

    def ask(self, query: str | None = None) -> list[memory_graph.MemoryHit]:
        """Ask memory for the top :data:`ASK_K` hits; render labelled rows.

        Never raises: a blank query, a missing store, a search error and no
        matches each render one translated line.
        """
        text = self.ask_input.text() if query is None else str(query)
        self._last_query = text
        if not text.strip():
            self._last_hits = []
            self._clear_rows()
            self._set_ask_status("hud.memory.ask.needs_query")
            return []
        if self._conn is None:
            self._last_hits = []
            self._clear_rows()
            self._set_ask_status("hud.memory.ask.no_db")
            return []
        try:
            hits = memory_graph.ask(self._conn, text, ASK_K)
        except Exception as exc:  # noqa: BLE001 - ask-memory must never raise
            self._last_hits = []
            self._clear_rows()
            self._set_ask_status("hud.memory.ask.failed", error=str(exc))
            return []
        self._last_hits = list(hits)
        self._render_hits(self._last_hits, text)
        return list(hits)

    # -- a11y, theme, backdrop --------------------------------------------

    def _apply_a11y(self) -> None:
        a11y.describe(self, self._t("hud.memory.a11y.page"), focus=False)
        a11y.describe(self.stats_card, self._t("hud.memory.a11y.stats"), focus=False)
        a11y.describe(self.recall_card, self._t("hud.memory.recall.a11y"), focus=False)
        a11y.describe(
            self.graph_view,
            self._t(
                "hud.memory.graph.a11y",
                nodes=_count(self.graph_view.node_count()),
                edges=_count(self.graph_view.edge_count()),
            ),
            self._t("hud.memory.details.hint"),
            focus=False,
        )
        a11y.describe(
            self.ask_input,
            self._t("hud.memory.a11y.ask"),
            self._t("hud.memory.a11y.ask_desc"),
        )
        a11y.describe(
            self.search_bar.edit,
            self._t("memory.search"),
            "Filters the memory graph and lists matching nodes.",
        )
        a11y.describe(
            self.details_panel,
            self._t("hud.memory.details.a11y"),
            focus=False,
        )
        a11y.describe(self.details_ask_button, self._t("hud.memory.details.ask"))
        a11y.describe(self.details_clear_button, self._t("hud.memory.details.clear"))
        a11y.describe(self.ask_button, self._t("hud.memory.ask.button"))
        a11y.describe(self.refresh_button, self._t("hud.memory.a11y.refresh"))
        a11y.tab_chain(
            [
                self.search_bar.edit,
                self.graph_view,
                self.details_ask_button,
                self.details_clear_button,
                self.ask_input,
                self.ask_button,
                self.refresh_button,
            ]
        )

    @_safe_paint
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        """The HUD canvas: base, radial glow and a faint 48 px grid."""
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
        self.setStyleSheet(hud_qss(self._theme))
        search = getattr(self, "search_bar", None)
        if search is not None:
            search.apply_theme(self._theme)
        self.graph_view.update()
        self.update()

    # -- lifecycle ---------------------------------------------------------

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._sync_theme()
        # The constructor read once already; the first show only retries when
        # that read had nothing to attach to (store not created yet, or the
        # window was built before the indexer ran). Later shows never re-read:
        # the Refresh button owns that, so switching pages stays instant.
        if self._shown_once:
            return
        self._shown_once = True
        if self._conn is None:
            self.refresh()


# Facts store beside the graph (row 2599).
#: Shipped facts file; the console reads the sibling facts.db of the memory
#: store so one folder holds both (config.memory.facts_db).
DEFAULT_FACTS_DB = "~/.jarvis/facts.db"
FACTS_LIST_ROWS = 200


def resolve_facts_db(db_path: str | Path, given: str | Path | None = None) -> Path | None:
    """The facts file for ``db_path``: explicit, else the sibling facts.db, else
    the default when it exists. None means "nothing to show" - never an error,
    and never a file this function creates (the console only reads until a user
    confirms a delete)."""
    if given:
        path = Path(given).expanduser()
        return path if path.exists() else None
    memory = Path(db_path).expanduser()
    sibling = memory.parent / "facts.db"
    if sibling.exists():
        return sibling
    # Only the default store's facts file stands in for it: a temp or custom
    # memory.db must never pull in the developer's real facts (tests, previews).
    default_memory = Path(DEFAULT_DB_PATH).expanduser()
    default_facts = Path(DEFAULT_FACTS_DB).expanduser()
    if memory == default_memory and default_facts.exists():
        return default_facts
    return None


def _fact_columns(conn: sqlite3.Connection) -> dict[str, str]:
    try:
        rows = conn.execute("PRAGMA table_info(facts)").fetchall()
    except sqlite3.Error:
        return {}
    return {str(row[1]).lower(): str(row[1]) for row in rows}


def read_fact_rows(conn: sqlite3.Connection, limit: int = FACTS_LIST_ROWS) -> list[dict]:
    """Facts as dicts, newest first; tolerant of a partial/older schema.

    Keys: id, text, created_at, source, status, memory_line, memory_rowid.
    A missing facts table returns [] (the list then shows its empty state).
    """
    columns = _fact_columns(conn)
    if not columns:
        return []
    text_col = columns.get("text") or columns.get("fact") or columns.get("value")
    if not text_col:
        return []
    id_col = columns.get("id") or "rowid"
    created_col = columns.get("created_at") or columns.get("last_confirmed")
    source_col = columns.get("source")
    status_col = columns.get("status")
    line_col = columns.get("memory_line")
    rowid_col = columns.get("memory_rowid")

    keys = ["id", "text"]
    selects = [f'"{id_col}" AS _id', f'"{text_col}" AS _text']
    if created_col:
        keys.append("created_at")
        selects.append(f'"{created_col}" AS _created')
    if source_col:
        keys.append("source")
        selects.append(f'"{source_col}" AS _source')
    if status_col:
        keys.append("status")
        selects.append(f'"{status_col}" AS _status')
    if line_col:
        keys.append("memory_line")
        selects.append(f'"{line_col}" AS _line')
    if rowid_col:
        keys.append("memory_rowid")
        selects.append(f'"{rowid_col}" AS _rowid')
    order = created_col or id_col
    try:
        rows = conn.execute(
            f"SELECT {', '.join(selects)} FROM facts ORDER BY \"{order}\" DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    except sqlite3.Error:
        return []
    out: list[dict] = []
    for row in rows:
        item = {key: value for key, value in zip(keys, row)}
        item["id"] = int(item.get("id") or 0)
        item["created_at"] = str(item.get("created_at") or "")
        item["source"] = str(item.get("source") or "")
        item["status"] = str(item.get("status") or "")
        item["memory_line"] = str(item.get("memory_line") or "")
        item["memory_rowid"] = int(item.get("memory_rowid") or 0)
        out.append(item)
    return out


class FactsCard(QFrame):
    """The facts list beside the graph (row 2599).

    Real counts straight from the facts table (not the graph cap), a filter
    box, and a delete button that asks first and only then removes the fact
    from the facts table, its memory mirror and the MEMORY.md line that
    documents it. Reads are read-only; the only write is a confirmed delete.
    """

    def __init__(
        self,
        window=None,
        *,
        t=None,
        language: str | None = None,
        memory_db_path: str | Path | None = None,
        on_deleted=None,
    ):
        super().__init__()
        self.setObjectName("hudFactsCard")
        self.window_ref = window
        self._t = t or (lambda key, **kw: i18n.t(key, language))
        self._on_deleted = on_deleted
        self.memory_db_path = Path(memory_db_path).expanduser() if memory_db_path else None
        self._conn: sqlite3.Connection | None = None
        self._facts_path: Path | None = None
        self._rows: list[dict] = []
        self._visible: list[dict] = []
        self._build()

    # -- construction -----------------------------------------------------

    def _build(self) -> None:
        body = QVBoxLayout(self)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(4)
        header = QHBoxLayout()
        header.setSpacing(6)
        self.title_label = QLabel(self._t("hud.memory.facts.title"))
        self.title_label.setObjectName("hudSectionKicker")
        header.addWidget(self.title_label)
        header.addStretch(1)
        self.count_label = QLabel("")
        self.count_label.setObjectName("hudUpdated")
        header.addWidget(self.count_label)
        body.addLayout(header)

        self.search = QLineEdit("")
        self.search.setPlaceholderText(self._t("hud.memory.facts.search_placeholder"))
        self.search.setAccessibleName(self._t("hud.memory.facts.search_placeholder"))
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda *_args: self.refresh())
        body.addWidget(self.search)

        self.list = QListWidget()
        self.list.setObjectName("hudFactsList")
        self.list.setAccessibleName(self._t("hud.memory.facts.a11y", count=0))
        self.list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.list.setWordWrap(True)
        self.list.itemSelectionChanged.connect(self._update_delete_button)
        body.addWidget(self.list, 1)

        self.empty_label = QLabel(self._t("hud.memory.facts.empty"))
        self.empty_label.setObjectName("hudDetail")
        self.empty_label.setWordWrap(True)
        self.empty_label.setVisible(False)
        body.addWidget(self.empty_label)

        self.note_label = QLabel("")
        self.note_label.setObjectName("hudDetail")
        self.note_label.setTextFormat(Qt.TextFormat.PlainText)
        self.note_label.setWordWrap(True)
        self.note_label.setVisible(False)
        body.addWidget(self.note_label)

        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        self.delete_button = QPushButton(self._t("hud.memory.facts.delete"))
        self.delete_button.setObjectName("ghost")
        self.delete_button.setAccessibleName(self._t("hud.memory.facts.a11y.delete"))
        self.delete_button.setEnabled(False)
        self.delete_button.clicked.connect(self.delete_selected)
        buttons.addWidget(self.delete_button)
        buttons.addStretch(1)
        body.addLayout(buttons)
        self._update_delete_button()

    def _fact_text(self, fact: dict) -> str:
        text = " ".join(str(fact.get("text") or "").split())
        if len(text) > 220:
            text = text[:217].rstrip() + "..."
        when = fact.get("created_at") or ""
        date = when[:10] if when else "no date"
        meta = " · ".join(
            part
            for part in (
                fact.get("status") or "approved",
                fact.get("source") or "",
                date,
            )
            if part
        )
        return f"{text}\n{meta}"

    def _fact_tooltip(self, fact: dict) -> str:
        bits = [f"id: {fact.get('id')}"]
        if fact.get("status"):
            bits.append(f"status: {fact['status']}")
        if fact.get("source"):
            bits.append(f"source: {fact['source']}")
        if fact.get("created_at"):
            bits.append(f"created: {fact['created_at']}")
        if fact.get("memory_line"):
            bits.append(f"MEMORY.md: {fact['memory_line']}")
        return "\n".join(bits)

    # -- data -------------------------------------------------------------

    def set_db(self, db_path: str | Path | None) -> None:
        """Point the card at a memory store (and its facts.db sibling)."""
        self.memory_db_path = Path(db_path).expanduser() if db_path else None
        self._facts_path = None
        self._close_conn()
        self.refresh()

    def _facts_connection(self) -> tuple[sqlite3.Connection, str] | None:
        """Read-only handle on the facts file (facts.db, else the memory store).

        The shipped layout keeps facts in facts.db, but an older or single-file
        install keeps them in memory.db; the card falls back so the list never
        shows zero because of a filename.
        """
        if self._conn is not None:
            return self._conn, self._source
        facts_path = resolve_facts_db(self.memory_db_path or "")
        memory = Path(self.memory_db_path or "")
        order = [facts_path] if facts_path is not None else []
        if memory.exists():
            order.append(memory)
        self._facts_path = None
        self._source = ""
        for path in order:
            if path is None:
                continue
            try:
                conn = memory_graph.open_readonly(path)
                conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
                names = {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master")}
            except sqlite3.Error:
                conn.close()
                continue
            if "facts" in names:
                self._conn = conn
                self._facts_path = path
                self._source = "facts" if path == facts_path else "memory"
                return conn, self._source
            conn.close()
        return None

    def refresh(self) -> None:
        if not hasattr(self, "list"):
            return  # not built yet
        conn = self._facts_connection()
        rows: list[dict] = []
        if conn is not None:
            try:
                rows = read_fact_rows(conn[0])
            except sqlite3.Error:
                rows = []
        self._rows = rows
        query = " ".join(str(self.search.text() or "").lower().split())
        self._visible = [
            row
            for row in rows
            if not query
            or query in " ".join(
                str(row.get(key) or "") for key in ("text", "source", "status")
            ).lower()
        ]
        self.list.setAccessibleName(self._t("hud.memory.facts.a11y", count=len(rows)))
        self._populate()

    def _populate(self) -> None:
        self.list.clear()
        total = len(self._rows)
        shown = len(self._visible)
        if shown == total:
            self.count_label.setText(self._t("hud.memory.facts.count", count=total))
        else:
            label = self._t("hud.memory.facts.count", count=total)
            self.count_label.setText(label.replace(str(total), f"{shown} of {total}", 1))
        if not self._rows:
            self.empty_label.setText(self._t("hud.memory.facts.empty"))
            self.empty_label.setVisible(True)
            self.list.setVisible(False)
        elif not self._visible:
            self.empty_label.setText(self._t("hud.memory.facts.none", query=self.search.text().strip()))
            self.empty_label.setVisible(True)
            self.list.setVisible(False)
        else:
            self.empty_label.setVisible(False)
            self.list.setVisible(True)
            for fact in self._visible[:FACTS_LIST_ROWS]:
                item = QListWidgetItem(self._fact_text(fact))
                item.setData(Qt.ItemDataRole.UserRole, int(fact.get("id") or 0))
                item.setToolTip(self._fact_tooltip(fact))
                self.list.addItem(item)
        self._update_delete_button()

    def _update_delete_button(self) -> None:
        selected = self.list.currentRow() if hasattr(self, "list") else -1
        self.delete_button.setEnabled(
            hasattr(self, "list") and 0 <= selected < self.list.count()
        )

    def selected_fact(self) -> dict | None:
        row = self.list.currentRow()
        if not hasattr(self, "list") or row < 0 or row >= self.list.count():
            return None
        item = self.list.item(row)
        fact_id = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        for fact in self._visible:
            if int(fact.get("id") or 0) == int(fact_id or -1):
                return fact
        return None

    def _close_conn(self) -> None:
        conn, self._conn = self._conn, None
        self._source = ""
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass  # already closed or broken; nothing to release

    def close(self) -> None:  # noqa: A003 - Qt API
        self._close_conn()
        super().close()

    def retranslate(self) -> None:
        """Re-label the card after a language switch (list items are rebuilt)."""
        if not hasattr(self, "title_label"):
            return
        self.title_label.setText(self._t("hud.memory.facts.title"))
        self.search.setPlaceholderText(self._t("hud.memory.facts.search_placeholder"))
        self.delete_button.setText(self._t("hud.memory.facts.delete"))
        self.refresh()

    # -- delete (confirm-gated) -------------------------------------------

    def delete_selected(self) -> None:
        fact = self.selected_fact()
        if fact is None:
            return
        parent = self.window_ref if self.window_ref is not None else self
        answer = QMessageBox.question(
            parent,
            self._t("hud.memory.facts.delete.title"),
            self._t("hud.memory.facts.delete.body", text=str(fact.get("text") or "")),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        note = self._delete_fact(fact)
        self.note_label.setText(note)
        self.note_label.setVisible(bool(note))
        self.refresh()
        if self._on_deleted is not None:
            self._on_deleted()

    def _delete_fact(self, fact: dict) -> str:
        """Delete through the Memory page's own path. Returns a note for the person, or ""."""
        path = self._facts_path or resolve_facts_db(self.memory_db_path or "")
        if path is None or self.memory_db_path is None:
            return ""
        try:
            item = Memory(str(fact.get("text") or ""), fact_id=int(fact.get("id") or 0))
            return forget_one(self._store_config(path), item)
        except Exception as exc:  # noqa: BLE001 - never pretend it was deleted
            log.warning("facts card: delete failed: %s: %s", type(exc).__name__, exc)
            return "I couldn't delete that. Please try again."

    def _store_config(self, facts_path: Path) -> dict:
        """The window's memory settings when they are for this store, else the store's own folder."""
        cfg = memory_config(self.window_ref) or {}
        configured = Path(str(cfg.get("db_path") or "~/.jarvis/memory.db")).expanduser()
        if configured != self.memory_db_path:
            cfg = {"dir": str(self.memory_db_path.parent)}
        return {**cfg, "enabled": True, "db_path": str(self.memory_db_path), "facts_db": str(facts_path)}


def build_console(
    window,
    *,
    db_path: str | Path | None = None,
    language: str | None = None,
    name: str | None = None,
) -> HudMemoryPage:
    """Build the graph and timings console (Advanced).

    ``name`` overrides the configured assistant name (``app.name``); the page
    falls back to the window's own config, so a page built without a host still
    shows the neutral default instead of a product name (row 2599 D4).
    """
    return HudMemoryPage(window, db_path=db_path, language=language, name=name)


def build_page(window) -> QWidget:
    """Build the Memory page for ``window`` (the HUD lane's builder contract)."""
    from .remember_page import RememberPage

    return RememberPage(window)


__all__ = [
    "ASK_K",
    "DEFAULT_DB_PATH",
    "DETAIL_NEIGHBOUR_CAP",
    "GRAPH_NODE_CAP",
    "HudMemoryPage",
    "KIND_ROLES",
    "MemoryGraphView",
    "RECALL_QUERIES",
    "SEARCH_RESULT_MAX",
    "build_console",
    "build_page",
    "cap_graph",
    "configured_db_path",
    "resolve_db_path",
]
