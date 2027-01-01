"""One search field for every HUD screen (row 2502).

The Command Center mockup gives each page its own layout, but filtering always
looks and behaves the same: a rounded HUD input with a painted magnifier, a
clear affordance that appears only while there is text, and a short debounce so
a keystroke never rebuilds a list more than once.

Two pieces live here, deliberately Qt-light at the top:

* :class:`SearchBar` - the widget. It owns no data and knows no page: the
  consumer injects ``on_change`` (debounced, trimmed text; ``""`` means "show
  everything") and ``on_submit`` (Enter). Programmatic :meth:`SearchBar.set_text`
  is quiet by default, so a page can mirror state without feeding its own
  callback back into the field.
* :func:`normalize`, :func:`matches` and :func:`rank` - the matching contract.
  Case-insensitive *subsequence* matching, so "jrvs" finds "Jarvis" and
  "k8s" finds "Kubernetes (k8s)". A word-start bonus only affects ordering:
  "jar" ranks "Jarvis" above "the jaguar". Both inputs are NFKC-normalised and
  casefolded, so Hinglish, accented Latin and Devanagari behave like ASCII.

No colour literal is used: the field's own rules come from :func:`search_qss`,
which names HUD roles through :func:`jarvis.ui.hud.qss_colour` and sizes from
:mod:`jarvis.ui.design`, exactly like ``hud.hud_qss`` does for labels.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QPainter, QPalette, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLineEdit,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from . import a11y, design
from .hud import _safe_paint, hud_colour, paint_theme_of, qss_colour

#: Milliseconds of quiet before ``on_change`` sees the typed text.
DEBOUNCE_MS = 150

#: A HUD field narrower than this cannot show both the glyph and a word.
MIN_WIDTH = 180

#: The placeholder every screen shows (pages may pass their own).
PLACEHOLDER = "Search\u2026"

#: Glyphs are text here, not assets: both ship in the system UI fonts.
MAGNIFIER_SIZE = 16
CLEAR_GLYPH = "\u00d7"

# Ranking weights. They are an ordering contract, not a measurement: a match
# on a word boundary outranks a match in the middle of a word, adjacent
# characters outrank a scattered subsequence, and a literal substring wins.
WORD_START_BONUS = 8
ADJACENT_BONUS = 2
PREFIX_BONUS = 3
SUBSTRING_BONUS = 12


# ---------------------------------------------------------------------------
# matching
# ---------------------------------------------------------------------------


def normalize(text: object) -> str:
    """The comparison form of ``text``: NFKC, casefolded, single-spaced, trimmed.

    ``None`` and non-strings are stringified, so a provider that hands back a
    number still matches. Casefolding (not ``lower``) keeps "Straße" equal to
    "STRASSE"; NFKC folds full-width forms; Devanagari and Hinglish pass
    through unchanged.
    """
    if text is None:
        return ""
    folded = unicodedata.normalize("NFKC", str(text)).casefold()
    return " ".join(folded.split())


def _token_score(field: str, token: str) -> int | None:
    """Score one query token inside one normalized field, or ``None``.

    Greedy left-to-right subsequence: every token character must appear in
    order, not necessarily together. The score rewards a match that starts on a
    word boundary, characters that sit next to each other, and a token that
    begins the field.
    """
    score = 0
    position = 0
    previous = -2
    for offset, character in enumerate(token):
        index = field.find(character, position)
        if index < 0:
            return None
        if index == 0 or not field[index - 1].isalnum():
            score += WORD_START_BONUS
            if offset == 0 and index == 0:
                score += PREFIX_BONUS
        if index == previous + 1:
            score += ADJACENT_BONUS
        previous = index
        position = index + 1
    return score


def _field_score(field: str, query: str) -> int | None:
    """Best score for one normalized field, or ``None`` when it does not match.

    Every token in a multi-word query must match. A literal phrase hit (the
    whole query, or the single token) earns :data:`SUBSTRING_BONUS`, so "dost
    kahan" prefers the row that actually contains that phrase over one that
    merely has both words somewhere.
    """
    tokens = query.split()
    if not tokens:
        return 0
    total = 0
    for token in tokens:
        score = _token_score(field, token)
        if score is None:
            return None
        total += score
    # A literal hit, not merely the same characters in order: the whole query
    # for a phrase, the token when there is only one. Comparing space-stripped
    # strings here would invent hits across a word gap ("business town" would
    # "contain" st).
    if (len(tokens) == 1 and tokens[0] in field) or (len(tokens) > 1 and query in field):
        total += SUBSTRING_BONUS
    return total


def matches(query: object, *fields: object) -> bool:
    """True when ``query`` matches any of ``fields``.

    The empty (or whitespace-only) query matches everything: an empty field
    clears filtering. With no fields, only the empty query matches.
    """
    wanted = normalize(query)
    if not wanted:
        return True
    for field in fields:
        if _field_score(normalize(field), wanted) is not None:
            return True
    return False


def _fields_of(item: Any, key: Any) -> tuple[str, ...]:
    """The strings a ranking key exposes for one item."""
    if key is None:
        value = item
    elif callable(key):
        value = key(item)
    elif isinstance(item, Mapping):
        value = item.get(key)
    else:
        value = getattr(item, str(key), "")
    if value is None:
        return ("",)
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Iterable):
        return tuple("" if part is None else str(part) for part in value)
    return (str(value),)


def rank(
    items: Sequence[Any],
    query: object,
    key: Callable[[Any], Any] | str | None = None,
) -> list[Any]:
    """Matching items, best first; ties keep their original order.

    ``key`` follows ``sorted``: a callable returning a string (or a sequence of
    strings), or a string field name for mapping/attribute rows. The empty
    query returns a shallow copy of ``items`` untouched, which is what "cleared
    filtering" means for every HUD list.
    """
    ordered = list(items)
    wanted = normalize(query)
    if not wanted:
        return ordered
    scored: list[tuple[int, int, Any]] = []
    for position, item in enumerate(ordered):
        best: int | None = None
        for field in _fields_of(item, key):
            score = _field_score(normalize(field), wanted)
            if score is not None and (best is None or score > best):
                best = score
        if best is not None:
            scored.append((position, -best, item))
    scored.sort(key=lambda row: (row[1], row[0]))
    return [item for _position, _score, item in scored]


# ---------------------------------------------------------------------------
# the field
# ---------------------------------------------------------------------------


def search_qss(theme: str | None = None, *, scale: float = 1.0) -> str:
    """The HUD rules for the field, built from roles (never a colour literal)."""
    from .theme import finalize_qss

    c = lambda role: qss_colour(role, theme)  # noqa: E731 - terse by design
    radius = design.radius("chip")
    sheet = f"""
    QWidget#hudSearch {{
        background: {c('panel_bottom')};
        border: 1px solid {c('line_soft')};
        border-radius: {radius}px;
    }}
    QWidget#hudSearch[focused="true"] {{ border-color: {c('cyan')}; }}
    QLineEdit#hudSearchInput {{
        background: transparent; border: none;
        color: {c('text')};
        placeholder-text-color: {c('dim')};
        selection-background-color: {c('cyan')};
        selection-color: {c('bg')};
        font-size: {design.type_px('body')}px;
        padding: 0px;
    }}
    QToolButton#hudSearchClear {{
        background: transparent; border: none;
        border-radius: {design.radius('input')}px;
        color: {c('dim')};
        font-size: {design.type_px('lead')}px;
        padding: 0px;
    }}
    QToolButton#hudSearchClear:hover {{
        color: {c('cyan')}; background: {c('line_soft')};
    }}
    QToolButton#hudSearchClear:pressed {{ color: {c('text_hi')}; }}
    QToolButton#hudSearchClear:focus {{ border: 1px solid {c('cyan')}; }}
    """
    return finalize_qss(sheet, scale=scale)


class _Magnifier(QWidget):
    """A painted magnifier: an optional ring plus a handle, in a HUD role."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._active = False
        self.setFixedSize(MAGNIFIER_SIZE, MAGNIFIER_SIZE)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def set_active(self, active: bool) -> None:
        if self._active != bool(active):
            self._active = bool(active)
            self.update()

    @_safe_paint
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        theme = paint_theme_of(self)
        pen = QPen(hud_colour("cyan" if self._active else "dim", theme=theme))
        pen.setWidthF(1.6)
        painter.setPen(pen)
        painter.drawEllipse(QRectF(2.0, 2.0, 8.0, 8.0))
        painter.drawLine(QPointF(9.5, 9.5), QPointF(13.5, 13.5))
        painter.end()


class _SearchEdit(QLineEdit):
    """A QLineEdit that reports focus, so the field can paint its own ring."""

    focus_changed = Signal(bool)

    def focusInEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().focusInEvent(event)
        self.focus_changed.emit(True)

    def focusOutEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().focusOutEvent(event)
        self.focus_changed.emit(False)


class SearchBar(QWidget):
    """The shared HUD search field.

    ``on_change`` receives the debounced text with outer whitespace removed
    (``""`` for an empty/whitespace-only query); ``on_submit`` receives the same
    text when Enter is pressed. Both are optional and are never called
    re-entrantly: a callback that writes to the field cannot start a loop.
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        placeholder: str = PLACEHOLDER,
        on_change: Callable[[str], None] | None = None,
        on_submit: Callable[[str], None] | None = None,
        accessible_name: str = "Search",
        accessible_description: str = "",
        debounce_ms: int = DEBOUNCE_MS,
    ) -> None:
        super().__init__(parent)
        self._on_change = on_change
        self._on_submit = on_submit
        self._name = str(accessible_name or "Search")
        self._emitting = False
        self._quiet = False
        self._last = ""
        self._theme: str | None = None

        self.setObjectName("hudSearch")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setMinimumWidth(MIN_WIDTH)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName(self._name)

        box = QHBoxLayout(self)
        box.setContentsMargins(10, 6, 8, 6)
        box.setSpacing(6)

        self.glyph = _Magnifier(self)
        box.addWidget(self.glyph, 0)

        self.edit = _SearchEdit(self)
        self.edit.setObjectName("hudSearchInput")
        self.edit.setPlaceholderText(str(placeholder))
        self.edit.setClearButtonEnabled(False)  # the clear button is ours
        self.edit.setFrame(False)
        self.edit.setMinimumHeight(20)
        self.edit.textChanged.connect(self._on_text_changed)
        self.edit.returnPressed.connect(self._on_return)
        self.edit.focus_changed.connect(self._on_focus)
        box.addWidget(self.edit, 1)

        self.clear_button = QToolButton(self)
        self.clear_button.setObjectName("hudSearchClear")
        self.clear_button.setText(CLEAR_GLYPH)
        self.clear_button.setAutoRaise(True)
        self.clear_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_button.setFixedSize(18, 18)
        self.clear_button.setVisible(False)
        self.clear_button.clicked.connect(lambda *_args: self.clear())
        box.addWidget(self.clear_button, 0)

        self.setFocusProxy(self.edit)
        a11y.describe(self.edit, self._name, accessible_description)
        a11y.describe(self.clear_button, f"Clear {self._name}")
        self.setTabOrder(self.edit, self.clear_button)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(max(0, int(debounce_ms)))
        self._timer.timeout.connect(self._flush)

        self.apply_theme(design.active_theme())

    # -- state -------------------------------------------------------------

    def text(self) -> str:
        """The raw text, unmodified (what the user typed)."""
        return self.edit.text()

    def query(self) -> str:
        """The text in its comparison form (see :func:`normalize`)."""
        return normalize(self.edit.text())

    def set_text(self, text: object, *, notify: bool = False) -> None:
        """Replace the text without disturbing focus.

        Programmatic writes are quiet by default: pages mirror state into the
        field and must not receive their own callback back. ``notify=True``
        emits one change callback immediately instead of waiting for the
        debounce.
        """
        value = "" if text is None else str(text)
        self._timer.stop()
        self._quiet = True
        try:
            self.edit.setText(value)
        finally:
            self._quiet = False
        self._sync_clear(value)
        if notify:
            self._emit(self.edit.text().strip())

    def clear(self) -> None:
        """Empty the field and tell the consumer at once (the clear button)."""
        self._timer.stop()
        self._quiet = True
        try:
            self.edit.clear()
        finally:
            self._quiet = False
        self._sync_clear("")
        self._emit("")
        self.edit.setFocus(Qt.FocusReason.OtherFocusReason)

    def apply_theme(self, theme: str | None = None) -> None:
        """Rebuild the field's rules for a theme (call on a live switch)."""
        self._theme = design.hud_mode(theme)
        self.setStyleSheet(search_qss(self._theme))
        palette = self.edit.palette()
        palette.setColor(QPalette.ColorRole.PlaceholderText, hud_colour("dim", theme=self._theme))
        palette.setColor(QPalette.ColorRole.Text, hud_colour("text", theme=self._theme))
        self.edit.setPalette(palette)
        self.update()

    # -- callbacks ---------------------------------------------------------

    def _sync_clear(self, text: str) -> None:
        self.clear_button.setVisible(bool(text))

    def _on_text_changed(self, text: str) -> None:
        self._sync_clear(text)
        if self._quiet or self._emitting:
            return
        self._timer.start()

    def _on_return(self) -> None:
        # Enter is a submit: the consumer sees the final change first, then it
        # is told the query was committed. A debounce that already delivered
        # this exact text is not repeated.
        self._timer.stop()
        text = self.edit.text().strip()
        if text != self._last:
            self._emit(text)
        if self._on_submit is not None:
            self._on_submit(text)

    def _on_focus(self, focused: bool) -> None:
        self.setProperty("focused", bool(focused))
        self.glyph.set_active(bool(focused))
        style = self.style()
        style.unpolish(self)
        style.polish(self)
        self.update()

    def _flush(self) -> None:
        self._timer.stop()
        self._emit(self.edit.text().strip())

    def _emit(self, text: str) -> None:
        if self._emitting:
            return  # a callback wrote back into the field: never recurse
        self._last = text
        self._emitting = True
        try:
            if self._on_change is not None:
                self._on_change(text)
        finally:
            self._emitting = False

    # -- Qt ----------------------------------------------------------------

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        active = design.hud_mode()
        if active and active != self._theme:
            self.apply_theme(active)
