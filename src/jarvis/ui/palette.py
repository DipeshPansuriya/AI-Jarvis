"""The Cmd+K command palette (row 2485, F-02).

One floating card, one search field, one ranked list of things the app can do.
The palette owns no business logic: the window passes a ``provider`` that returns
``Action`` objects, and the palette calls ``Action.run`` only when the person
picks one. Everything here is standalone (no ``desktop_qt`` import) so the window
lane can wire it later without this module dragging the whole app in.

Design notes
------------
* **Fuzzy, not substring.** ``fuzzy_score`` is a subsequence matcher with a
  prefix / word-boundary bonus, so "opset" finds "Open settings" and a hit at
  the start of a word beats one buried inside another word.
* **Ranked then grouped.** Results are cut to ``MAX_RESULTS`` *before* section
  headers are inserted, so the cap counts actions, never chrome. Sections keep
  the order their best-ranked action appeared in, which keeps the section the
  person is aiming at near the top.
* **Never stale.** ``open_with`` replaces the action list, and ``close`` clears
  it: a provider that re-reads config between opens can never leave a dead
  action behind.
* **Run at most once.** Enter and a click both funnel through ``_activate``;
  the palette clears itself as soon as a run succeeds, so a second signal is a
  no-op. A raising action is logged and shown as one dim error row - the app
  never sees the exception.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from . import design

log = logging.getLogger(__name__)

MAX_RESULTS = 12
PREFERRED_WIDTH = 640
MAX_HEIGHT = 520
MAX_LIST_HEIGHT = 420
ROW_HEIGHT = 38
HEADER_HEIGHT = 30
EDGE_GAP = 24
TOP_FRACTION = 0.16
DEFAULT_SECTION = "Actions"
SHORTCUTS: tuple[str, ...] = ("Ctrl+K", "Meta+K")

# Item data roles. DisplayRole stays the plain label so screen readers and
# ``QListWidgetItem.text()`` keep saying what the row does.
KIND_ROLE = int(Qt.ItemDataRole.UserRole)
INDEX_ROLE = int(Qt.ItemDataRole.UserRole) + 1
HINT_ROLE = int(Qt.ItemDataRole.UserRole) + 2

KIND_SECTION = "section"
KIND_ACTION = "action"

Run = Callable[[], object]


@dataclass(frozen=True)
class Action:
    """One thing the palette can do.

    ``run`` is only ever called from ``CommandPalette``'s activation path; it
    may return anything (the return value is ignored) and may raise - the
    palette shows the message instead of letting it reach the event loop.
    """

    id: str
    label: str
    run: Run
    hint: str = ""
    section: str = DEFAULT_SECTION
    keywords: Sequence[str] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        # Accept a bare string or a list; scoring only needs an iterable.
        if isinstance(self.keywords, str):
            object.__setattr__(self, "keywords", (self.keywords,))
        else:
            object.__setattr__(self, "keywords", tuple(self.keywords or ()))
        if not isinstance(self.section, str) or not self.section.strip():
            object.__setattr__(self, "section", DEFAULT_SECTION)

    @property
    def section_name(self) -> str:
        return self.section.strip() or DEFAULT_SECTION


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

_SEPARATORS = " \t-_/.:\\|()[]"


def _boundary(text: str, pos: int) -> bool:
    return pos == 0 or text[pos - 1] in _SEPARATORS


def _subsequence_score(query: str, text: str) -> float | None:
    """How well ``query`` matches ``text``; ``None`` when it does not.

    A contiguous hit (especially at a word start) scores in the 100s. A
    scattered subsequence is capped at 90 so it can never outrank a clean
    substring hit, and long labels pay a small length penalty so "Quit" beats
    "Quit the application" for the same query.
    """
    q = query.lower()
    t = text.lower()
    if not q:
        return 0.0
    if not t:
        return None

    pos = t.find(q)
    if pos >= 0:
        score = 100.0
        if pos == 0:
            score += 50.0
        elif _boundary(t, pos):
            score += 30.0
        score -= pos * 0.5
        score -= max(0, len(t) - len(q)) * 0.25
        return score

    score = 0.0
    streak = 0
    last = -1
    i = 0
    for j, ch in enumerate(t):
        if i >= len(q):
            break
        if ch != q[i]:
            continue
        if j == last + 1:
            streak += 1
            score += 3.0 * streak
        else:
            streak = 0
            score += 4.0
        if _boundary(t, j):
            score += 5.0
        last = j
        i += 1
    if i < len(q):
        return None
    score -= last * 0.1
    score -= max(0, len(t) - len(q)) * 0.25
    return min(score, 90.0)


def score_action(query: str, action: Action) -> float | None:
    """Best score over every token of ``query``; ``None`` = filtered out.

    The label is weighted above keywords (1.25x) so an action named after the
    query wins over one that merely mentions it in a synonym.
    """
    tokens = query.strip().lower().split()
    if not tokens:
        return 0.0
    total = 0.0
    for token in tokens:
        best = _subsequence_score(token, action.label)
        if best is not None:
            best *= 1.25
        for keyword in action.keywords:
            kw_score = _subsequence_score(token, str(keyword))
            if kw_score is not None and (best is None or kw_score > best):
                best = kw_score
        if best is None:
            return None
        total += best
    return total


def rank_actions(query: str, actions: Iterable[Action], limit: int = MAX_RESULTS) -> list[Action]:
    """Filter, rank (stable on ties) and cut to ``limit`` actions."""
    scored: list[tuple[float, int, Action]] = []
    for index, action in enumerate(actions):
        score = score_action(query, action)
        if score is not None:
            scored.append((score, index, action))
    scored.sort(key=lambda row: (-row[0], row[1]))
    return [action for _score, _index, action in scored[: max(0, limit)]]


def fuzzy_score(query: str, text: str) -> float | None:
    """Public matcher used by the tests and by anything that wants a score."""
    return _subsequence_score(query, text)


# ---------------------------------------------------------------------------
# look
# ---------------------------------------------------------------------------


def palette_qss(tokens: dict[str, str] | None = None) -> str:
    """The palette's own small sheet, built from design tokens only."""
    t = tokens or design.active_tokens()
    surface = t.get("surface_raised", t.get("surface", ""))
    border = t.get("border_strong", t.get("border", ""))
    text = t.get("text", "")
    dim = t.get("text_dim", "")
    faint = t.get("text_faint", dim)
    row_selected = t.get("row_selected", t.get("accent_faint", ""))
    danger = t.get("danger", "")
    danger_bg = t.get("danger_soft", "")
    accent = t.get("accent", "")
    return f"""
    QFrame#paletteCard {{
        background: {surface};
        border: 1px solid {border};
        border-radius: {design.RADII['card']}px;
    }}
    QLineEdit#paletteSearch {{
        background: transparent;
        border: none;
        border-bottom: 1px solid {t.get('border', border)};
        padding: {design.SPACE['xs'] + 4}px {design.SPACE['sm'] - 2}px;
        color: {text};
        selection-background-color: {row_selected};
        selection-color: {text};
        font-size: {design.TYPE_SCALE['subtitle']}px;
    }}
    QLineEdit#paletteSearch:focus {{ border-bottom: 1px solid {accent}; }}
    QListWidget#paletteResults {{
        background: transparent;
        border: none;
        outline: none;
        padding: {design.SPACE['xs'] - 2}px;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 4px 2px;
    }}
    QScrollBar::handle:vertical {{
        background: {t.get('scroll_handle', border)};
        min-height: 24px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {t.get('scroll_handle_hover', border)};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
    QLabel#paletteEmpty {{
        color: {dim};
        padding: {design.SPACE['lg']}px {design.SPACE['sm']}px;
    }}
    QLabel#paletteError {{
        background: {danger_bg};
        color: {danger};
        border-radius: {design.RADII['control']}px;
        padding: {design.SPACE['xs'] - 2}px {design.SPACE['xs'] + 2}px;
    }}
    QLabel#paletteFooter {{
        color: {faint};
        padding: 2px {design.SPACE['sm'] - 2}px {design.SPACE['xs'] - 2}px {design.SPACE['sm'] - 2}px;
    }}
    """


class _RowDelegate(QStyledItemDelegate):
    """Paint a section header or an action row (label left, hint right)."""

    def __init__(self, tokens: dict[str, str], parent=None):
        super().__init__(parent)
        self._t = tokens
        self._text = tokens.get("text") or design.TOKENS["text"]
        self._dim = tokens.get("text_dim") or design.TOKENS["text_dim"]
        self._faint = tokens.get("text_faint") or self._dim

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:  # noqa: N802 - Qt API
        kind = index.data(KIND_ROLE)
        return QSize(0, HEADER_HEIGHT if kind == KIND_SECTION else ROW_HEIGHT)

    def paint(self, painter, option: QStyleOptionViewItem, index) -> None:  # noqa: N802 - Qt API
        try:
            self._paint(painter, option, index)
        except Exception:  # noqa: BLE001 - a paint error must not kill the frame
            log.debug("palette: row paint failed", exc_info=True)

    def _paint(self, painter, option, index) -> None:
        painter.save()
        rect = option.rect.adjusted(2, 0, -2, 0)
        kind = index.data(KIND_ROLE)
        if kind == KIND_SECTION:
            font = QFont(option.font)
            font.setBold(True)
            if font.pixelSize() > 0:
                font.setPixelSize(max(9, font.pixelSize() - 2))
            painter.setFont(font)
            painter.setPen(QColor(self._faint))
            text = str(index.data(Qt.ItemDataRole.DisplayRole) or "").upper()
            painter.drawText(
                rect.adjusted(10, 6, -8, -2),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                text,
            )
        else:
            state = option.state
            selected = bool(state & QStyle.StateFlag.State_Selected)
            hover = bool(state & QStyle.StateFlag.State_MouseOver)
            if selected or hover:
                fill = self._t.get("row_selected", "") if selected else self._t.get("row_hover", "")
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(fill))
                painter.drawRoundedRect(rect.adjusted(0, 1, 0, -1), 6, 6)

            font = QFont(option.font)
            painter.setFont(font)
            metrics = painter.fontMetrics()
            hint = str(index.data(HINT_ROLE) or "")
            hint_width = metrics.horizontalAdvance(hint) + 12 if hint else 0
            label = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
            available = max(20, rect.width() - 24 - hint_width)
            painter.setPen(QColor(self._text))
            painter.drawText(
                rect.adjusted(12, 0, -12 - hint_width, 0),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                metrics.elidedText(label, Qt.TextElideMode.ElideRight, available),
            )
            if hint:
                painter.setPen(QColor(self._dim))
                painter.drawText(
                    rect.adjusted(12, 0, -12, 0),
                    int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                    hint,
                )
        painter.restore()


# ---------------------------------------------------------------------------
# the dialog
# ---------------------------------------------------------------------------


def _one_line(exc: BaseException) -> str:
    text = " ".join(str(exc).split()) or type(exc).__name__
    return text[:200]


class CommandPalette(QDialog):
    """A frameless search card. Use ``open_with(provider)`` or ``attach``."""

    def __init__(self, parent: QWidget | None = None, tokens: dict[str, str] | None = None):
        super().__init__(parent)
        self._tokens = tokens or design.active_tokens()
        self._actions: list[Action] = []
        self._in_flight = False
        self._build_ui()

    # -- construction -------------------------------------------------------

    def _build_ui(self) -> None:
        self.setObjectName("commandPalette")
        self.setWindowTitle("Command palette")
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setModal(False)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setStyleSheet(palette_qss(self._tokens))

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.card = QFrame(self)
        self.card.setObjectName("paletteCard")
        # The card draws its own rounded surface over the translucent dialog.
        self.card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        outer.addWidget(self.card)

        inner = QVBoxLayout(self.card)
        inner.setContentsMargins(design.SPACE['xs'] - 2, design.SPACE['xs'] - 2,
                                 design.SPACE['xs'] - 2, design.SPACE['xs'] - 2)
        inner.setSpacing(design.SPACE['xs'] - 4)

        self.search = QLineEdit(self.card)
        self.search.setObjectName("paletteSearch")
        self.search.setPlaceholderText("Type a command…")
        self.search.setClearButtonEnabled(True)
        self.search.setAccessibleName("Search commands")
        self.search.installEventFilter(self)
        self.search.textChanged.connect(self._refresh)
        inner.addWidget(self.search)

        self.error_row = QLabel(self.card)
        self.error_row.setObjectName("paletteError")
        self.error_row.setWordWrap(False)
        self.error_row.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        self.error_row.hide()
        inner.addWidget(self.error_row)

        self.results = QListWidget(self.card)
        self.results.setObjectName("paletteResults")
        self.results.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.results.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.results.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.results.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.results.setUniformItemSizes(False)
        self.results.setItemDelegate(_RowDelegate(self._tokens, self.results))
        self.results.itemClicked.connect(self._on_item_clicked)
        inner.addWidget(self.results, 1)

        self.empty = QLabel("No matching action", self.card)
        self.empty.setObjectName("paletteEmpty")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.hide()
        inner.addWidget(self.empty)

        self.footer = QLabel("↑↓ move    ↵ run    esc close", self.card)
        self.footer.setObjectName("paletteFooter")
        self.footer.setAlignment(Qt.AlignmentFlag.AlignLeft)
        inner.addWidget(self.footer)

        self.resize(PREFERRED_WIDTH, 360)

    # -- public state -------------------------------------------------------

    def actions(self) -> tuple[Action, ...]:
        """The actions collected for the current open (rank order)."""
        return tuple(self._actions)

    def action_rows(self) -> list[int]:
        return [
            row for row in range(self.results.count())
            if self.results.item(row).data(KIND_ROLE) == KIND_ACTION
        ]

    def section_titles(self) -> list[str]:
        return [
            self.results.item(row).text()
            for row in range(self.results.count())
            if self.results.item(row).data(KIND_ROLE) == KIND_SECTION
        ]

    def visible_labels(self) -> list[str]:
        return [self.results.item(row).text() for row in self.action_rows()]

    def open_with(self, provider: Callable[[], Iterable[Action]] | None) -> None:
        """Collect fresh actions from ``provider`` and show the card."""
        self._clear_results()
        self.error_row.hide()
        self._actions = self._collect(provider)
        self._set_query("")
        self._refresh()
        self._place_over_parent()
        self.show()
        self.raise_()
        self.activateWindow()
        self.search.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.search.selectAll()

    # -- provider -----------------------------------------------------------

    def _collect(self, provider) -> list[Action]:
        if provider is None:
            return []
        try:
            raw = list(provider() or ())
        except Exception as exc:  # noqa: BLE001 - a broken provider is a row, not a crash
            log.exception("palette: provider failed")
            self._show_error(exc)
            return []
        seen: set[str] = set()
        actions: list[Action] = []
        for item in raw:
            if not isinstance(item, Action):
                log.debug("palette: ignoring non-Action %r", item)
                continue
            key = str(item.id or "").strip()
            if not key or key in seen:
                continue
            seen.add(key)
            actions.append(item)
        return actions

    # -- results ------------------------------------------------------------

    def _clear_results(self) -> None:
        self.results.clear()
        self.empty.hide()

    def _set_query(self, text: str) -> None:
        self.search.blockSignals(True)
        self.search.setText(text)
        self.search.blockSignals(False)

    def _refresh(self, *_args) -> None:
        if self.error_row.isVisible() and self.search.text():
            self.error_row.hide()
        self.results.clear()
        ranked = rank_actions(self.search.text(), self._actions, MAX_RESULTS)

        groups: dict[str, list[Action]] = {}
        order: list[str] = []
        for action in ranked:
            name = action.section_name
            if name not in groups:
                groups[name] = []
                order.append(name)
            groups[name].append(action)

        # Index by identity: two actions may compare equal field-by-field but
        # the row must point at the exact object the provider returned.
        positions = {id(action): index for index, action in enumerate(self._actions)}
        for name in order:
            header = QListWidgetItem(name)
            header.setFlags(Qt.ItemFlag.NoItemFlags)
            header.setData(KIND_ROLE, KIND_SECTION)
            header.setData(Qt.ItemDataRole.AccessibleTextRole, name)
            self.results.addItem(header)
            for action in groups[name]:
                row = QListWidgetItem(action.label)
                row.setData(KIND_ROLE, KIND_ACTION)
                row.setData(INDEX_ROLE, positions[id(action)])
                row.setData(HINT_ROLE, action.hint)
                row.setData(Qt.ItemDataRole.AccessibleTextRole, action.label)
                if action.hint:
                    row.setData(Qt.ItemDataRole.AccessibleDescriptionRole, action.hint)
                row.setToolTip(action.hint or action.label)
                self.results.addItem(row)

        has_rows = bool(ranked)
        self.empty.setVisible(not has_rows)
        rows = self.action_rows()
        if rows:
            self.results.setCurrentRow(rows[0])
        self._fit()

    # -- sizing / placement -------------------------------------------------

    def _fit(self) -> None:
        rows = sum(
            max(1, self.results.sizeHintForRow(i)) for i in range(self.results.count())
        )
        # +14: the list's own 6 px top/bottom padding plus a hairline, so the
        # vertical scrollbar only appears when the cap is actually reached.
        list_height = min(MAX_LIST_HEIGHT, rows + 14) if rows else 0
        self.results.setFixedHeight(max(0, list_height))
        self.card.layout().activate()
        width = PREFERRED_WIDTH
        parent = self.parentWidget()
        if parent is not None:
            width = max(320, min(PREFERRED_WIDTH, parent.window().width() - 2 * EDGE_GAP))
        self.setFixedWidth(width)
        height = min(MAX_HEIGHT, max(150, self.card.sizeHint().height()))
        # Fixed, not resized: a QDialog's layout otherwise freezes the height it
        # first showed at, leaving a gap when a later filter has fewer rows.
        self.setFixedHeight(height)

    def _place_over_parent(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        top = parent.window()
        geo: QRect = top.frameGeometry()
        if geo.width() <= 0 or geo.height() <= 0:
            return
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + max(EDGE_GAP, int(geo.height() * TOP_FRACTION))
        # Keep the whole card on screen even in a short window.
        lowest = max(geo.y() + EDGE_GAP, geo.y() + geo.height() - self.height() - EDGE_GAP)
        y = min(y, lowest)
        self.move(QPoint(x, y))

    # -- activation ---------------------------------------------------------

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        self._activate(item)

    def activate_current(self) -> bool:
        item = self.results.currentItem()
        if item is None:
            return False
        return self._activate(item)

    def _activate(self, item: QListWidgetItem | None) -> bool:
        if item is None or item.data(KIND_ROLE) != KIND_ACTION:
            return False
        index = item.data(INDEX_ROLE)
        if not isinstance(index, int) or not (0 <= index < len(self._actions)):
            return False
        if self._in_flight:
            return False
        action = self._actions[index]
        self._in_flight = True
        try:
            action.run()
        except Exception as exc:  # noqa: BLE001 - shown in the card, never raised at Qt
            log.exception("palette: action %r failed", action.id)
            self._show_error(exc)
            return False
        finally:
            self._in_flight = False
        # Close first: closeEvent clears the list, so a duplicate Enter/click
        # finds no action and cannot run anything twice.
        self.close()
        return True

    def _show_error(self, exc: BaseException) -> None:
        self.error_row.setText(_one_line(exc))
        self.error_row.setToolTip(_one_line(exc))
        self.error_row.show()

    # -- keyboard / lifecycle ----------------------------------------------

    def _move(self, delta: int) -> None:
        rows = self.action_rows()
        if not rows:
            return
        current = self.results.currentRow()
        position = rows.index(current) if current in rows else 0
        position = max(0, min(len(rows) - 1, position + delta))
        self.results.setCurrentRow(rows[position])

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        if obj is self.search and event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key == Qt.Key.Key_Escape:
                self.close()
                return True
            if key == Qt.Key.Key_Down:
                self._move(1)
                return True
            if key == Qt.Key.Key_Up:
                self._move(-1)
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.activate_current()
                return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.close()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.activate_current()
            return
        if key == Qt.Key.Key_Down:
            self._move(1)
            return
        if key == Qt.Key.Key_Up:
            self._move(-1)
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._reset()
        super().closeEvent(event)

    def _reset(self) -> None:
        self._actions = []
        self._in_flight = False
        self._set_query("")
        self.results.clear()
        self.error_row.hide()
        self.empty.hide()


# ---------------------------------------------------------------------------
# shortcut wiring
# ---------------------------------------------------------------------------


class PaletteController(QObject):
    """Owns the shortcuts for one window and the palette they open."""

    def __init__(self, window: QWidget, provider: Callable[[], Iterable[Action]],
                 parent: QObject | None = None):
        super().__init__(parent or window)
        self.window = window
        self.provider = provider
        self._shortcuts: list[QShortcut] = []
        self._palette: CommandPalette | None = None

    @property
    def palette(self) -> CommandPalette:
        if self._palette is None:
            self._palette = CommandPalette(self.window)
        return self._palette

    def install(self) -> "PaletteController":
        if self._shortcuts:
            return self
        for sequence in SHORTCUTS:
            shortcut = QShortcut(QKeySequence(sequence), self.window)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(self.open)
            self._shortcuts.append(shortcut)
        return self

    def open(self) -> None:
        self.palette.open_with(self.provider)

    def uninstall(self) -> None:
        for shortcut in self._shortcuts:
            try:
                shortcut.setEnabled(False)
                shortcut.activated.disconnect(self.open)
            except (RuntimeError, TypeError):  # already gone
                pass
            # Detach now so the window has no stale child while deletion is queued.
            shortcut.setParent(None)
            shortcut.deleteLater()
        self._shortcuts.clear()
        if self._palette is not None:
            self._palette.close()
            self._palette.deleteLater()
            self._palette = None


def attach(window: QWidget, provider: Callable[[], Iterable[Action]]) -> PaletteController:
    """Install Ctrl+K / Meta+K on ``window``; returns the handle to uninstall."""
    existing = getattr(window, "_palette_controller", None)
    if isinstance(existing, PaletteController):
        try:
            existing.uninstall()
        except RuntimeError:  # window already going away
            pass
    controller = PaletteController(window, provider).install()
    window._palette_controller = controller  # keep it alive with the window
    return controller


__all__ = [
    "Action",
    "CommandPalette",
    "PaletteController",
    "attach",
    "fuzzy_score",
    "score_action",
    "rank_actions",
    "palette_qss",
    "MAX_RESULTS",
    "SHORTCUTS",
]
