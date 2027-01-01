"""The right-side chat dock (row 2497).

A compact conversation surface that can sit beside any page: a ``CHAT``
header with a pin toggle and a collapse button, a voice control row (mic
toggle, live level wave and a Listening / Thinking / Speaking / Idle pill), a
scrolling list of message bubbles (the user on the right, JARVIS on the left,
a monospaced timestamp under each), and a one-line composer at the foot.

The dock owns no data source. The host injects the send path
(:meth:`ChatDock.set_sender`), the microphone start/stop
(:meth:`ChatDock.set_voice_controller`) and appends replies with
:meth:`ChatDock.append`; the pipeline reports its state through
:meth:`ChatDock.set_voice_state` and its live peak through
:meth:`ChatDock.set_voice_level`. A raise inside the sender becomes a one-line
error bubble, never an exception up the Qt stack. Pin state is likewise
injected (``get_pinned`` / ``set_pinned``) so the window can persist it in its
own settings, and ``on_pin_changed`` tells the window when the user toggles it.

Row 2597 (typed chat): the window runs one agent brain - tools, confirm and
memory - and streams the reply through :meth:`ChatDock.begin_stream`,
:meth:`ChatDock.append_stream` and :meth:`ChatDock.end_stream`. While a turn
runs the dock shows Thinking plus a Stop button (:meth:`ChatDock.set_stopper`)
and queues drafts instead of dropping them
(:meth:`ChatDock.queue` / :meth:`ChatDock.take_queued`). Assistant bubbles render
Markdown (:mod:`jarvis.ui.markdown`) with a Copy action; user bubbles stay
plain. The voice lane can paint degraded states through the extra
:meth:`ChatDock.set_voice_state` names (``offline``, ``mic_unavailable``,
``interrupted``) and a notice through :meth:`ChatDock.set_voice_notice`.

Two states, one boolean: pinned means the dock is expanded; unpinned means it
is the thin rail with the chat glyph, and clicking the rail expands it again
(which pins it, so the window can remember the choice).

Every colour comes from :func:`chat_dock_qss`, built from
:func:`jarvis.ui.design.hud_role`; this module holds no colour literal, the
same rule the rest of the HUD follows. The stylesheet is applied to the dock
itself, so the widget is self-contained wherever it is mounted.

All methods are UI-thread only. A worker thread should hand its reply to the
window's own Qt signal and let the window call :meth:`append`.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from datetime import datetime

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QFont,
    QFontDatabase,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QAbstractSlider,
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .. import i18n
from ..text_redact import scrub
from . import design
from .hud import hud_colour, qss_colour
from .markdown import markdown_to_html
from .notice import classify

log = logging.getLogger(__name__)

CAP = 200  # messages kept; older rows are dropped so a long session stays light
WIDTH = 340  # expanded dock
RAIL_WIDTH = 44  # collapsed rail

HINT = "Type or talk to your assistant"
ROLES: tuple[str, ...] = ("user", "assistant")
SOURCES: tuple[str, ...] = ("text", "voice")
VOICE_LABELS: dict[str, str] = {
    "idle": "Idle",
    "listening": "Listening",
    "thinking": "Thinking",
    "speaking": "Speaking",
    # Row 2597: the dock also paints the degraded states the voice lane can
    # reach, so a dead mic or a barge-in interrupt is visible instead of a
    # silent "Idle". The voice lane calls set_voice_state() through a
    # getattr-guarded hook, so an older dock still tolerates the call.
    "offline": "Offline",
    "mic_unavailable": "Mic unavailable",
    "interrupted": "Interrupted",
}
VOICE_STATES: tuple[str, ...] = tuple(VOICE_LABELS)


# ---------------------------------------------------------------------------
# text helpers
# ---------------------------------------------------------------------------


def stamp_text(moment: datetime | None = None) -> str:
    """The timestamp under a bubble: 24 h clock, monospaced by the label font."""
    return (moment or datetime.now()).strftime("%H:%M")


def error_text(exc: BaseException, language: str | None = None) -> str:
    """The plain problem message for a failed send; the detail goes to the log only."""
    log.warning("chat dock send failed: %s: %s", type(exc).__name__, scrub(str(exc)))
    return i18n.t(f"problem.{classify(str(exc), 'chat')}", language)


def _mono_font() -> QFont:
    """The system fixed-pitch font at the caption size (no stylesheet needed)."""
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPixelSize(design.type_px("caption"))
    font.setFixedPitch(True)
    return font


def _repolish(widget: QWidget) -> None:
    """Re-evaluate property selectors (``voice="listening"``) on a widget."""
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def _paint_mic(painter: QPainter, rect: QRectF, colour) -> None:
    """Draw a small microphone: capsule, cradle arc, stem and base."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(colour, 1.25))
    centre = rect.center().x()
    capsule = QRectF(centre - 2.6, rect.top() + 1.0, 5.2, rect.height() * 0.48)
    painter.drawRoundedRect(capsule, 2.6, 2.6)
    cradle = QRectF(centre - 4.8, rect.top() + rect.height() * 0.26,
                    9.6, rect.height() * 0.42)
    painter.drawArc(cradle, 200 * 16, 140 * 16)
    stem_top = rect.top() + rect.height() * 0.68
    painter.drawLine(QPointF(centre, stem_top), QPointF(centre, rect.bottom() - 1.0))
    painter.drawLine(
        QPointF(centre - 2.6, rect.bottom() - 1.0),
        QPointF(centre + 2.6, rect.bottom() - 1.0),
    )
    painter.restore()


# ---------------------------------------------------------------------------
# the stylesheet, from HUD roles only
# ---------------------------------------------------------------------------


def chat_dock_qss(theme: str | None = None) -> str:
    """The dock's own rules, built from the HUD palette (never a literal).

    Same contract as :func:`jarvis.ui.hud.hud_qss`: every colour is a role
    from :data:`jarvis.ui.design.HUD` / ``HUD_LIGHT``, so a theme switch and a
    light-mode dock happen in the design table only.
    """

    c = lambda role: qss_colour(role, theme)  # noqa: E731 - terse by design
    return f"""
    QWidget#chatDock {{
        background: {c('panel_bottom')};
        border: 1px solid {c('line_soft')};
        border-radius: 12px;
    }}
    QWidget#chatDockBody, QWidget#chatDockRail {{
        background: transparent; border: none;
    }}
    QLabel#chatDockTitle {{
        color: {c('cyan')}; font-size: 12px; font-weight: 700; letter-spacing: 3px;
    }}
    QLabel#chatDockRailLabel {{ color: {c('dim')}; font-size: 12px; }}
    QLabel#chatDockHint {{ color: {c('dim')}; font-size: 12px; }}
    QLabel#chatDockStamp {{ color: {c('dim')}; font-size: 12px; }}
    QLabel#chatDockText {{ color: {c('text')}; font-size: 12px; }}
    QLabel#chatDockErrorText {{ color: {c('amber')}; font-size: 12px; }}
    QFrame#chatDockUser {{
        background: {c('teal_soft')}; border: 1px solid {c('line')}; border-radius: 10px;
    }}
    QFrame#chatDockAssistant {{
        background: {c('panel')}; border: 1px solid {c('line_soft')}; border-radius: 10px;
    }}
    QFrame#chatDockError {{
        background: transparent; border: 1px solid {c('amber')}; border-radius: 10px;
    }}
    QLineEdit#chatDockInput {{
        background: {c('panel')}; color: {c('text')};
        border: 1px solid {c('line_soft')}; border-radius: 8px;
        padding: 6px 8px; font-size: 12px;
    }}
    QLineEdit#chatDockInput:focus {{ border-color: {c('cyan')}; }}
    QPushButton#chatDockPin, QPushButton#chatDockCollapse,
    QPushButton#chatDockSend, QPushButton#chatDockRailButton {{
        background: transparent; color: {c('cyan')};
        border: 1px solid {c('line_soft')}; border-radius: 6px;
        padding: 2px 8px; font-size: 12px;
    }}
    QPushButton#chatDockPin:hover, QPushButton#chatDockCollapse:hover,
    QPushButton#chatDockSend:hover, QPushButton#chatDockRailButton:hover {{
        border-color: {c('cyan')};
    }}
    QPushButton#chatDockPin:checked {{
        background: {c('teal_soft')}; border-color: {c('teal')}; color: {c('teal')};
    }}
    QPushButton#chatDockMic {{
        background: transparent; color: {c('cyan')};
        border: 1px solid {c('line_soft')}; border-radius: 6px;
        padding: 0px; font-size: 13px;
    }}
    QPushButton#chatDockMic:hover {{ border-color: {c('cyan')}; }}
    QPushButton#chatDockMic:checked {{
        background: {c('teal_soft')}; border-color: {c('teal')}; color: {c('teal')};
    }}
    QPushButton#chatDockMic:disabled {{ color: {c('dim')}; border-color: {c('line_soft')}; }}
    QLabel#chatDockVoicePill {{
        color: {c('dim')}; border: 1px solid {c('line_soft')};
        border-radius: 9px; padding: 1px 8px; font-size: 12px;
    }}
    QLabel#chatDockVoicePill[voice="listening"] {{
        color: {c('cyan')}; border-color: {c('cyan')};
    }}
    QLabel#chatDockVoicePill[voice="thinking"] {{
        color: {c('amber')}; border-color: {c('amber')};
    }}
    QLabel#chatDockVoicePill[voice="speaking"] {{
        color: {c('teal')}; border-color: {c('teal')};
    }}
    QLabel#chatDockVoicePill[voice="offline"] {{
        color: {c('amber')}; border-color: {c('amber')};
    }}
    QLabel#chatDockVoicePill[voice="mic_unavailable"] {{
        color: {c('amber')}; border-color: {c('amber')};
    }}
    QLabel#chatDockVoicePill[voice="interrupted"] {{
        color: {c('amber')}; border-color: {c('amber')};
    }}
    QLabel#chatDockNotice {{
        color: {c('amber')}; font-size: 12px;
    }}
    QLabel#chatDockBusy {{
        color: {c('amber')}; font-size: 12px;
    }}
    QPushButton#chatDockStop {{
        background: transparent; color: {c('amber')};
        border: 1px solid {c('amber')}; border-radius: 6px;
        padding: 2px 8px; font-size: 12px;
    }}
    QPushButton#chatDockStop:hover {{
        background: {c('line_soft')}; border-color: {c('amber')};
    }}
    QPushButton#chatDockCopy {{
        background: transparent; color: {c('dim')};
        border: none; padding: 0px 4px; font-size: 11px;
    }}
    QPushButton#chatDockCopy:hover {{
        color: {c('cyan')};
    }}
    QScrollArea#chatDockScroll {{ background: transparent; border: none; }}
    QScrollArea#chatDockScroll > QWidget > QWidget {{ background: transparent; }}
    QWidget#chatDockMessages {{ background: transparent; }}
    """


# ---------------------------------------------------------------------------
# the collapsed rail
# ---------------------------------------------------------------------------


class _RailButton(QPushButton):
    """The rail's chat glyph, painted from the HUD accent (no icon asset)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._theme: str | None = None
        self._paint_error = False

    def set_theme(self, theme: str | None) -> None:
        self._theme = theme
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().paintEvent(event)  # the QSS border beneath the glyph
        try:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            colour = hud_colour("cyan", theme=self._theme)
            body = QRectF(self.rect()).adjusted(8.0, 8.0, -8.0, -11.0)
            path = QPainterPath()
            path.addRoundedRect(body, 4.0, 4.0)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(colour, 1.4))
            painter.drawPath(path)
            tail = QPolygonF(
                [
                    QPointF(body.left() + 4.0, body.bottom() - 0.5),
                    QPointF(body.left() + 4.0, body.bottom() + 4.0),
                    QPointF(body.left() + 9.0, body.bottom() - 0.5),
                ]
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(colour)
            painter.drawPolygon(tail)
            # Three dots: the glyph reads as a conversation, not a plain tab.
            dot_y = body.center().y() - 0.5
            for step in (-3.5, 0.0, 3.5):
                painter.drawEllipse(QPointF(body.center().x() + step, dot_y), 1.1, 1.1)
            painter.end()
        except Exception as exc:  # noqa: BLE001 - a paint bug must not crash the app
            if not self._paint_error:
                self._paint_error = True
                log.warning("chat dock rail paint error: %s", exc)


class _Rail(QWidget):
    """The thin rail: clicking anywhere on it opens (pins) the dock."""

    def __init__(self, on_open: Callable[[], None], parent=None):
        super().__init__(parent)
        self._on_open = on_open
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_open()
            event.accept()
            return
        super().mousePressEvent(event)


class _MicButton(QPushButton):
    """The dock's Talk button, with a painted microphone instead of an emoji."""

    def __init__(self, parent=None):
        super().__init__("", parent)
        self.setObjectName("chatDockMic")
        self._theme: str | None = None
        self._paint_error = False

    def set_theme(self, theme: str | None) -> None:
        self._theme = theme
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().paintEvent(event)  # the QSS background/border beneath the glyph
        try:
            painter = QPainter(self)
            colour = hud_colour("teal" if self.isChecked() else "cyan", theme=self._theme)
            _paint_mic(painter, QRectF(self.rect()).adjusted(6.0, 3.0, -6.0, -3.0), colour)
            painter.end()
        except Exception as exc:  # noqa: BLE001 - a paint bug must not crash the dock
            if not self._paint_error:
                self._paint_error = True
                log.warning("chat dock mic paint error: %s", exc)


class _MicGlyph(QWidget):
    """The little microphone tagged on a spoken bubble."""

    def __init__(self, theme: str | None = None, parent=None):
        super().__init__(parent)
        self.setObjectName("chatDockVoiceGlyph")
        self.setAccessibleName("Voice turn")
        self.setToolTip("Voice turn")
        self.setFixedSize(12, 12)
        self._theme = theme
        self._paint_error = False

    def set_theme(self, theme: str | None) -> None:
        self._theme = theme
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        try:
            painter = QPainter(self)
            _paint_mic(
                painter,
                QRectF(self.rect()).adjusted(1.0, 0.5, -1.0, -0.5),
                hud_colour("dim", theme=self._theme),
            )
            painter.end()
        except Exception as exc:  # noqa: BLE001 - a paint bug must not crash the dock
            if not self._paint_error:
                self._paint_error = True
                log.warning("chat dock voice glyph paint error: %s", exc)


class _VoiceWave(QWidget):
    """A small live level wave, painted from the HUD accent (no asset, no colour).

    It is only shown while the voice state is ``listening``; a gentle pulse
    keeps it alive even in a quiet room, and :meth:`set_level` lets the window
    push the real microphone peak in so the bars answer the user's voice.
    """

    BARS = 20
    INTERVAL_MS = 60

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("chatDockVoiceWave")
        self.setAccessibleName("Voice level")
        self.setAccessibleDescription("Live microphone level while your assistant listens.")
        self.setToolTip("Live microphone level")
        self.setFixedHeight(18)
        self.setMinimumWidth(48)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._theme: str | None = None
        self._peak = 0.0
        self._db = -120.0
        self._phase = 0.0
        self._paint_error = False
        self._timer = QTimer(self)
        self._timer.setInterval(self.INTERVAL_MS)
        self._timer.timeout.connect(self._advance)
        self.hide()

    def set_theme(self, theme: str | None) -> None:
        self._theme = theme
        self.update()

    def set_level(self, peak: float, db: float = -120.0) -> None:
        self._peak = max(0.0, min(1.0, float(peak)))
        self._db = float(db)
        self.update()

    @property
    def peak(self) -> float:
        return self._peak

    @property
    def db(self) -> float:
        return self._db

    def is_running(self) -> bool:
        return self._timer.isActive()

    def start(self) -> None:
        if not self._timer.isActive():
            self._timer.start()

    def stop(self) -> None:
        self._timer.stop()
        self._phase = 0.0
        self.update()

    def _advance(self) -> None:
        self._phase = (self._phase + 0.55) % (2.0 * math.pi)
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        try:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            bright = hud_colour("cyan", theme=self._theme)
            faint = hud_colour("cyan", alpha=80, theme=self._theme)
            width = float(self.width())
            height = float(self.height())
            bar_width = 2.6
            step = (width - bar_width) / max(1, self.BARS - 1)
            centre = height / 2.0
            energy = min(1.0, 0.16 + self._peak * 1.2)
            for index in range(self.BARS):
                wave = 0.5 + 0.5 * math.sin(self._phase + index * 0.62)
                span = max(2.0, (height - 2.0) * energy * (0.28 + 0.72 * wave))
                left = index * step
                top = centre - span / 2.0
                painter.setBrush(bright if span >= height * 0.30 else faint)
                painter.drawRoundedRect(QRectF(left, top, bar_width, span), 1.2, 1.2)
            painter.end()
        except Exception as exc:  # noqa: BLE001 - a paint bug must not crash the dock
            if not self._paint_error:
                self._paint_error = True
                log.warning("chat dock voice wave paint error: %s", exc)


# ---------------------------------------------------------------------------
# the dock
# ---------------------------------------------------------------------------


class ChatDock(QWidget):
    """A right-edge chat panel with a pinned (expanded) and rail (collapsed) state.

    Parameters
    ----------
    sender:
        ``callable(text)``; called once per accepted send. A raise is shown as
        one error bubble. Passing a sender later via :meth:`set_sender`.
    on_pin_changed:
        ``callable(bool)``; told whenever the pin state actually changes.
    get_pinned / set_pinned:
        persistence hooks. The getter seeds the initial state (a raise means
        "pinned"); the setter receives every change so the window can store it.
    now:
        clock used for bubble timestamps (tests inject a fixed datetime).
    """

    #: The voice state, the busy flag or the last-turn result changed.
    state_changed = Signal()

    def __init__(
        self,
        parent=None,
        *,
        sender: Callable[[str], object] | None = None,
        on_pin_changed: Callable[[bool], None] | None = None,
        get_pinned: Callable[[], bool] | None = None,
        set_pinned: Callable[[bool], None] | None = None,
        now: Callable[[], datetime] | None = None,
        name: str | None = None,
    ):
        super().__init__(parent)
        self._name = str(name or "AI assistant").strip() or "AI assistant"
        self.setObjectName("chatDock")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        self.setAccessibleName("Chat dock")
        self.setAccessibleDescription(
            f"Conversation with {self._name}, pinned to the right edge."
        )

        self._sender = sender
        self._on_pin_changed = on_pin_changed
        self._persist_pin = set_pinned
        self._clock = now or datetime.now
        self._theme: str | None = None
        self._messages: list[dict] = []
        self._rows: list[QWidget] = []
        self._conversation_title = ""
        self._stick = True  # follow new messages until the user scrolls up
        self._pinned = self._read_pinned(get_pinned)
        # Row 2597: typed chat runs one agent brain. While a turn runs the dock
        # shows Thinking + Stop and keeps the drafts the user sent meanwhile;
        # the window drives this with set_busy()/queue()/take_queued().
        self._busy = False
        self._failed = False
        self._queued_list: list[str] = []
        self._stopper: Callable[[], object] | None = None
        self._stream: dict | None = None
        self._dock_send_pending: str | None = None
        # Voice control (row 2509). The window owns the microphone; the dock
        # only toggles it and paints the state the pipeline reports back.
        self._voice_start: Callable[[], object] | None = None
        self._voice_stop: Callable[[], object] | None = None
        self._voice_ready = False
        self._voice_name = "idle"
        self._mic_on = False
        self._mic_busy = False
        self._scroll_timer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.setInterval(0)
        self._scroll_timer.timeout.connect(self._scroll_tick)

        self._build()
        self.apply_theme()
        self._apply_pinned(scroll=False)
        self.input.installEventFilter(self)  # Esc stops a typed turn

    # -- construction ------------------------------------------------------

    @staticmethod
    def _read_pinned(getter: Callable[[], bool] | None) -> bool:
        if getter is None:
            return True  # a dock that was just opened is open, not a rail
        try:
            return bool(getter())
        except Exception as exc:  # noqa: BLE001 - a broken store means "open"
            log.warning("chat dock pin state could not be read: %s", exc)
            return True

    def _build(self) -> None:
        self.expanded = QWidget(self)
        self.expanded.setObjectName("chatDockBody")
        body = QVBoxLayout(self.expanded)
        body.setContentsMargins(10, 10, 10, 10)
        body.setSpacing(8)
        body.addLayout(self._build_header())
        body.addLayout(self._build_voice_row())

        # Row 2597: a voice-lane notice (mic unavailable, offline, interrupt)
        # lives above the transcript; empty text hides it.
        self.notice = QLabel("")
        self.notice.setObjectName("chatDockNotice")
        self.notice.setWordWrap(True)
        self.notice.setVisible(False)
        self.notice.setAccessibleName("Voice notice")
        body.addWidget(self.notice)

        self.messages_host = QWidget()
        self.messages_host.setObjectName("chatDockMessages")
        self.messages_host.setAccessibleName("Messages")
        self._messages_layout = QVBoxLayout(self.messages_host)
        self._messages_layout.setContentsMargins(4, 4, 6, 4)
        self._messages_layout.setSpacing(8)
        self.empty_hint = QLabel(f"Type or talk to {self._name}")
        self.empty_hint.setObjectName("chatDockHint")
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_hint.setWordWrap(True)
        self._messages_layout.addWidget(self.empty_hint)
        self._messages_layout.addStretch(1)

        self.scroll = QScrollArea()
        self.scroll.setObjectName("chatDockScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setWidget(self.messages_host)
        self.scroll.setAccessibleName("Messages")
        bar = self.scroll.verticalScrollBar()
        # A new row grows the range only after the layout pass, which can be
        # later than the append call; follow the range while we are "stuck" to
        # the bottom. Dragging or paging the bar releases the stick.
        bar.rangeChanged.connect(self._on_range_changed)
        bar.actionTriggered.connect(self._on_scroll_action)
        body.addWidget(self.scroll, 1)
        body.addLayout(self._build_footer())

        self.rail = _Rail(self.expand, self)
        self.rail.setObjectName("chatDockRail")
        self.rail.setAccessibleName("Chat rail")
        self.rail.setToolTip("Open chat")
        rail = QVBoxLayout(self.rail)
        rail.setContentsMargins(4, 8, 4, 8)
        rail.setSpacing(8)
        self.rail_button = _RailButton()
        self.rail_button.setObjectName("chatDockRailButton")
        self.rail_button.setToolTip("Open chat")
        self.rail_button.setAccessibleName("Open chat dock")
        self.rail_button.setFixedSize(32, 32)
        self.rail_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rail_button.clicked.connect(lambda *_args: self.expand())
        rail.addWidget(self.rail_button, 0, Qt.AlignmentFlag.AlignHCenter)
        self.rail_label = QLabel("C\nH\nA\nT")
        self.rail_label.setObjectName("chatDockRailLabel")
        self.rail_label.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        rail.addWidget(self.rail_label)
        rail.addStretch(1)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self.expanded)
        root.addWidget(self.rail)

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        self.title = QLabel("CHAT")
        self.title.setObjectName("chatDockTitle")
        header.addWidget(self.title)

        # Row 2597: "Thinking…" appears while a typed turn runs.
        self.busy_label = QLabel("Thinking\u2026")
        self.busy_label.setObjectName("chatDockBusy")
        self.busy_label.setVisible(False)
        header.addWidget(self.busy_label)
        header.addStretch(1)

        self.pin_button = QPushButton("Pin")
        self.pin_button.setObjectName("chatDockPin")
        self.pin_button.setCheckable(True)
        self.pin_button.setToolTip("Pin")
        self.pin_button.setAccessibleName("Pin chat dock")
        self.pin_button.setFixedHeight(22)
        self.pin_button.setCursor(Qt.CursorShape.PointingHandCursor)
        # clicked(bool) carries the button's new checked state; set_pinned
        # accepts it directly and syncs the button without re-emitting.
        self.pin_button.clicked.connect(self.set_pinned)
        header.addWidget(self.pin_button)

        self.collapse_button = QPushButton("\u203a")
        self.collapse_button.setObjectName("chatDockCollapse")
        self.collapse_button.setToolTip("Collapse")
        self.collapse_button.setAccessibleName("Collapse chat dock")
        self.collapse_button.setFixedSize(24, 22)
        self.collapse_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.collapse_button.clicked.connect(lambda *_args: self.collapse())
        header.addWidget(self.collapse_button)
        return header

    def _build_voice_row(self) -> QHBoxLayout:
        """Mic toggle, live level wave and the voice-state pill (row 2509)."""
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        self.mic_button = _MicButton()
        self.mic_button.setCheckable(True)
        self.mic_button.setToolTip("Talk")
        self.mic_button.setAccessibleName("Talk")
        self.mic_button.setAccessibleDescription(
            "Starts listening. Press again to stop and send the turn."
        )
        self.mic_button.setFixedSize(28, 24)
        self.mic_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mic_button.setEnabled(False)  # until the window injects a controller
        self.mic_button.clicked.connect(self._on_mic_clicked)
        row.addWidget(self.mic_button, 0)

        self.wave = _VoiceWave()
        row.addWidget(self.wave, 1)

        self.voice_pill = QLabel(VOICE_LABELS["idle"])
        self.voice_pill.setObjectName("chatDockVoicePill")
        self.voice_pill.setProperty("voice", "idle")
        self.voice_pill.setAccessibleName("Voice state")
        self.voice_pill.setAccessibleDescription(
            "Shows whether your assistant is listening, thinking or speaking."
        )
        self.voice_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.voice_pill.setToolTip("Voice state")
        row.addWidget(self.voice_pill, 0)
        return row

    def _build_footer(self) -> QHBoxLayout:
        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(6)
        self.input = QLineEdit()
        self.input.setObjectName("chatDockInput")
        self.input.setPlaceholderText(f"Message {self._name}")
        self.input.setAccessibleName(f"Message {self._name}")
        self.input.returnPressed.connect(self._send)  # Enter sends
        footer.addWidget(self.input, 1)
        self.send_button = QPushButton("Send")
        self.send_button.setObjectName("chatDockSend")
        self.send_button.setAccessibleName("Send")
        self.send_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_button.clicked.connect(self._send)
        footer.addWidget(self.send_button)

        # Row 2597: Stop cancels the running turn (injected by the window).
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("chatDockStop")
        self.stop_button.setToolTip("Cancel this turn")
        self.stop_button.setAccessibleName("Stop turn")
        self.stop_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_button.setVisible(False)
        self.stop_button.clicked.connect(self._on_stop_clicked)
        footer.addWidget(self.stop_button)
        return footer

    def _on_stop_clicked(self, *_args) -> None:
        """The Stop button: ask the window to cancel the running turn."""
        stopper = self._stopper
        if stopper is None:
            return
        try:
            stopper()
        except Exception as exc:  # noqa: BLE001 - a broken hook must not raise in Qt
            log.warning("chat dock stop failed: %s", exc)

    # -- state for other screens -------------------------------------------

    def is_busy(self) -> bool:
        """True while a typed turn runs."""
        return self._busy

    def last_failed(self) -> bool:
        """True when the newest thing in the chat is a failure."""
        return self._failed

    def clear_failed(self) -> None:
        """The user dealt with the failure; the chat keeps its bubble."""
        if self._failed:
            self._failed = False
            self.state_changed.emit()

    def stop_current(self) -> None:
        """Stop whatever runs now: the voice, a typed turn or both."""
        if self._voice_name in ("listening", "thinking", "speaking"):
            self._call_voice(self._voice_stop, "stop")
        if self._busy:
            self._on_stop_clicked()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        # The window's Esc shortcut only knows the voice; a typed turn is the dock's.
        if (
            watched is self.input
            and self._busy
            and self._voice_name == "idle"
            and event.type() in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress)
            and event.key() == Qt.Key.Key_Escape
        ):
            if event.type() == QEvent.Type.KeyPress:
                self._on_stop_clicked()
            event.accept()
            return True
        return super().eventFilter(watched, event)

    # -- pin state ---------------------------------------------------------

    def is_pinned(self) -> bool:
        return self._pinned

    def set_pinned(self, pinned: bool) -> None:
        """Expand (pinned) or collapse to the rail; persists and notifies once."""
        value = bool(pinned)
        changed = value != self._pinned
        self._pinned = value
        self._apply_pinned()
        if not changed:
            return
        persist = self._persist_pin
        if persist is not None:
            try:
                persist(value)
            except Exception as exc:  # noqa: BLE001 - a store must not block the UI
                log.warning("chat dock pin state could not be saved: %s", exc)
        callback = self._on_pin_changed
        if callback is not None:
            try:
                callback(value)
            except Exception as exc:  # noqa: BLE001 - a listener must not block the UI
                log.warning("chat dock pin listener failed: %s", exc)

    def expand(self) -> None:
        self.set_pinned(True)

    def collapse(self) -> None:
        self.set_pinned(False)

    def toggle_pinned(self) -> None:
        self.set_pinned(not self._pinned)

    def _apply_pinned(self, *, scroll: bool = True) -> None:
        pinned = self._pinned
        self.pin_button.blockSignals(True)
        self.pin_button.setChecked(pinned)
        self.pin_button.blockSignals(False)
        self.pin_button.setToolTip("Unpin" if pinned else "Pin")
        self.pin_button.setAccessibleName("Unpin chat dock" if pinned else "Pin chat dock")
        self.expanded.setVisible(pinned)
        self.rail.setVisible(not pinned)
        self.setFixedWidth(WIDTH if pinned else RAIL_WIDTH)
        if pinned and scroll:
            self._scroll_to_bottom()

    # -- voice control (row 2509) ------------------------------------------

    def set_voice_controller(
        self,
        start: Callable[[], object] | None = None,
        stop: Callable[[], object] | None = None,
    ) -> None:
        """Inject the window's mic start/stop; without both the mic is disabled.

        The dock never starts or stops a capture on a state update: the two
        callables fire only from the user's own press, once per press.
        """
        self._voice_start = start if callable(start) else None
        self._voice_stop = stop if callable(stop) else None
        self._voice_ready = self._voice_start is not None and self._voice_stop is not None
        self.mic_button.setEnabled(self._voice_ready)
        if not self._voice_ready and self._mic_on:
            self.set_voice_state("idle")

    def voice_state(self) -> str:
        """The painted voice state: idle, listening, thinking or speaking."""
        return self._voice_name

    def set_voice_state(self, state: str | None) -> None:
        """Paint one voice state from the pipeline; never calls the controller."""
        name = str(state or "").strip().lower()
        if name not in VOICE_STATES:
            name = "idle"
        self._voice_name = name
        self.voice_pill.setText(VOICE_LABELS[name])
        self.voice_pill.setProperty("voice", name)
        _repolish(self.voice_pill)
        self._mic_on = name == "listening"
        self.mic_button.blockSignals(True)
        self.mic_button.setChecked(self._mic_on)
        self.mic_button.blockSignals(False)
        self.wave.setVisible(name == "listening")
        if name == "listening":
            self.wave.start()
        else:
            self.wave.stop()
            self.wave.set_level(0.0, -120.0)
        if name != "idle":
            self._failed = False
        self.state_changed.emit()

    def set_voice_level(self, peak: float, db: float = -120.0) -> None:
        """Feed the live microphone peak (0..1) to the wave indicator."""
        self.wave.set_level(peak, db)

    def _on_mic_clicked(self, *_args) -> None:
        if not self._voice_ready or self._mic_busy:
            self.mic_button.blockSignals(True)
            self.mic_button.setChecked(self._mic_on)
            self.mic_button.blockSignals(False)
            return
        self._mic_busy = True
        try:
            if self._mic_on:
                self.set_voice_state("idle")
                self._call_voice(self._voice_stop, "stop")
            elif self._voice_name == "thinking":
                # The window refuses a new turn while it thinks; do not paint
                # "listening" over a state the pipeline did not enter.
                return
            else:
                self.set_voice_state("listening")
                if not self._call_voice(self._voice_start, "start"):
                    self.set_voice_state("idle")
        finally:
            self._mic_busy = False

    @staticmethod
    def _call_voice(callback: Callable[[], object] | None, name: str) -> bool:
        if callback is None:
            return False
        try:
            callback()
            return True
        except Exception as exc:  # noqa: BLE001 - the dock must survive a bad hook
            log.warning("chat dock voice %s failed: %s", name, exc)
            return False

    # -- messages ----------------------------------------------------------

    def set_agent_name(self, name: str | None) -> None:
        """Rename the assistant in the hint, composer and accessible text."""
        text = str(name or "").strip() or "AI assistant"
        if text == self._name:
            return
        self._name = text
        self.empty_hint.setText(f"Type or talk to {self._name}")
        self.input.setPlaceholderText(f"Message {self._name}")
        self.input.setAccessibleName(f"Message {self._name}")
        self.setAccessibleDescription(
            f"Conversation with {self._name}, pinned to the right edge."
        )

    def set_sender(self, sender: Callable[[str], object] | None) -> None:
        """Install (or clear, with None) the callable that delivers a message."""
        self._sender = sender

    def set_conversation_title(self, title: str | None) -> None:
        """Name the conversation the dock currently mirrors in the header tooltip.

        Row 2515: the header stays ``CHAT``, but hovering it shows the resumed
        conversation's title, so a restart visibly restored context instead of
        opening a blank chat. A blank title clears the tooltip.
        """
        text = " ".join(str(title or "").split())
        self._conversation_title = text
        self.title.setToolTip(text)
        self.title.setAccessibleName(f"Chat: {text}" if text else "Chat")

    def append(self, text, who: str = "assistant", source: str = "text") -> None:
        """Add one message; role is ``user`` or ``assistant`` (default assistant).

        ``source`` is ``text`` for a typed turn or ``voice`` for a spoken one;
        a voice bubble carries a small mic glyph beside its timestamp.
        """
        body = "" if text is None else str(text).strip()
        if not body:
            return
        role = str(who).strip().lower()
        if role not in ROLES:
            role = "assistant"
        origin = str(source or "").strip().lower()
        if origin not in SOURCES:
            origin = "text"
        self._add(role, body, source=origin)

    def messages(self) -> list[dict]:
        """A snapshot of the list: ``who``, ``text``, ``time``, ``source``, ``error``."""
        return [dict(item) for item in self._messages]

    def clear(self) -> None:
        """Drop every bubble (the pinned state and the composer text are kept)."""
        if self._stream is not None:
            # The stream row is in _rows; drop the handle before the loop deletes it.
            self._stream = None
        self._queued_list.clear()
        self._busy = False
        self.busy_label.setVisible(False)
        self.stop_button.setVisible(False)
        for row in self._rows:
            row.hide()
            row.setParent(None)
            row.deleteLater()
        self._rows.clear()
        self._messages.clear()
        self.empty_hint.setVisible(True)
        self._stick = True
        self.scroll.verticalScrollBar().setValue(0)
        self._failed = False
        self.state_changed.emit()

    def restore(self, messages) -> None:
        """Replace every bubble with ``messages`` (row 2515).

        Each item is a mapping with ``who`` (or ``role``), ``text`` and an
        optional ``source``; anything else is skipped, never raised. The dock
        mirrors one conversation at a time, so restore clears first: a turn
        from the conversation that was open before must never survive. Only
        the last :data:`CAP` turns are painted, the same bound the live dock
        enforces, so reopening a long thread stays cheap.
        """
        items = [item for item in list(messages or [])[-CAP:] if isinstance(item, dict)]
        self.clear()
        for item in items:
            self.append(
                item.get("text", ""),
                item.get("who", item.get("role", "assistant")),
                source=item.get("source", "text"),
            )

    def _add(self, who: str, text: str, *, error: bool = False, source: str = "text") -> None:
        stamp = stamp_text(self._clock())
        row = self._bubble_row(who, text, stamp, error=error, source=source)
        self._messages_layout.insertWidget(self._messages_layout.count() - 1, row)
        self._rows.append(row)
        self._messages.append(
            {"who": who, "text": text, "time": stamp, "source": source, "error": error}
        )
        self.empty_hint.setVisible(False)
        self._trim()
        self._scroll_to_bottom()
        if error or who == "user":
            self._failed = error
            self.state_changed.emit()

    def _trim(self) -> None:
        while len(self._messages) > CAP:
            self._messages.pop(0)
            row = self._rows.pop(0)
            row.hide()
            row.setParent(None)
            row.deleteLater()

    def _fill_bubble(
        self, bubble: QFrame, who: str, text: str, stamp: str, *,
        error: bool = False, source: str = "text", allow_copy: bool | None = None,
    ) -> tuple[QLabel, QPushButton | None]:
        """Fill a bubble frame: body + meta line (+ a Copy button for replies).

        Row 2597: assistant bubbles render Markdown (bold, italics, lists,
        inline code, code blocks, links) after escaping the raw text, so a
        model cannot inject markup. User bubbles stay plain text, exactly as
        typed. Errors stay plain amber text.

        Returns ``(body, copy_button)``; the copy button is None for user
        bubbles, errors, or when ``allow_copy`` is False.
        """
        box = bubble.layout()
        if error or who == "user":
            # Row 2597: user bubbles (and errors) stay plain text, exactly as
            # typed - no Markdown is interpreted for what the user wrote.
            body = QLabel(text)
            body.setObjectName("chatDockErrorText" if error else "chatDockText")
            body.setTextFormat(Qt.TextFormat.PlainText)
        else:
            body = QLabel(markdown_to_html(text))
            body.setObjectName("chatDockText")
            # RichText renders the subset ui/markdown.py emits; anchors are
            # http/https only (see that module), so a click can never carry
            # another scheme.
            body.setTextFormat(Qt.TextFormat.RichText)
        body.setWordWrap(True)
        body.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextBrowserInteraction
        )
        body.setMaximumWidth(WIDTH - 70)
        box.addWidget(body)

        meta_line = QHBoxLayout()
        meta_line.setContentsMargins(0, 0, 0, 0)
        meta_line.setSpacing(4)
        if who == "user":
            meta_line.addStretch(1)
        if source == "voice":
            glyph = _MicGlyph(self._theme)
            meta_line.addWidget(glyph)
        copy_button: QPushButton | None = None
        show_copy = who != "user" and not error and str(text or "").strip()
        if allow_copy is not None:
            show_copy = bool(allow_copy)
        if show_copy:
            copy_button = QPushButton("Copy")
            copy_button.setObjectName("chatDockCopy")
            copy_button.setToolTip("Copy reply")
            copy_button.setAccessibleName("Copy reply")
            copy_button.setCursor(Qt.CursorShape.PointingHandCursor)

            def _copy(_checked=False, _text=text, _button=copy_button) -> None:
                QApplication.clipboard().setText(_text)
                _button.setText("Copied")
                QTimer.singleShot(1200, lambda: _button.setText("Copy"))

            copy_button.clicked.connect(_copy)
            meta_line.addWidget(copy_button)
        meta = QLabel(stamp)
        meta.setObjectName("chatDockStamp")
        meta.setFont(_mono_font())
        meta_line.addWidget(meta)
        if who != "user":
            meta_line.addStretch(1)
        box.addLayout(meta_line)
        return body, copy_button

    def _bubble_row(
        self, who: str, text: str, stamp: str, *, error: bool, source: str = "text"
    ) -> QWidget:
        if error:
            name = "chatDockError"
        else:
            name = "chatDockUser" if who == "user" else "chatDockAssistant"
        bubble = QFrame()
        bubble.setObjectName(name)
        bubble.setProperty("source", source)
        bubble.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Minimum)
        bubble.setMaximumWidth(WIDTH - 38)
        box = QVBoxLayout(bubble)
        box.setContentsMargins(10, 7, 10, 6)
        box.setSpacing(2)
        self._fill_bubble(bubble, who, text, stamp, error=error, source=source)

        row = QWidget()
        row.setObjectName("chatDockRow")
        row.setProperty("source", source)
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(0)
        if who == "user":
            line.addStretch(1)
            line.addWidget(bubble)
        else:
            line.addWidget(bubble)
            line.addStretch(1)
        return row

    # -- sending -----------------------------------------------------------

    # -- sending / busy / queueing (row 2597) ------------------------------

    def set_stopper(self, stopper: Callable[[], object] | None) -> None:
        """Inject the callback the Stop button calls (the window cancels the turn)."""
        self._stopper = stopper if callable(stopper) else None

    def set_busy(self, busy: bool) -> None:
        """Show Thinking + Stop while a turn runs; hide them when it ends."""
        self._busy = bool(busy)
        self.busy_label.setVisible(self._busy)
        self.stop_button.setVisible(self._busy)
        if not self._busy and not self._queued_list:
            self.busy_label.setText("Thinking\u2026")
        self.state_changed.emit()

    def _refresh_busy_label(self) -> None:
        if self._busy:
            self.busy_label.setText(
                "Thinking\u2026"
                if not self._queued_list
                else f"Thinking\u2026 \u00b7 {len(self._queued_list)} queued"
            )

    def queue(self, text: str) -> bool:
        """Keep one message while a turn runs instead of dropping it.

        Returns False when the dock already holds five drafts (a flood cannot grow
        memory unbounded; the host can resend).
        """
        value = " ".join(str(text or "").split())
        if not value:
            return False
        if len(self._queued_list) >= 5:
            return False
        self._queued_list.append(value)
        self._refresh_busy_label()
        return True

    def take_queued(self) -> str:
        """Return and clear the queued message (the window starts the next turn)."""
        value = self._queued_list.pop(0) if self._queued_list else ""
        self._refresh_busy_label()
        return value

    def begin_stream(self) -> dict | None:
        """Start one assistant bubble that :meth:`append_stream` grows.

        Row 2597: the typed path streams a reply into a single bubble instead
        of painting a finished message per chunk. The returned handle is also
        stored as ``self._stream``; :meth:`end_stream` finalizes (or removes)
        it. Safe to call twice: the second call is a no-op.
        """
        if self._stream is not None:
            return self._stream
        stamp = stamp_text(self._clock())
        bubble = QFrame()
        bubble.setObjectName("chatDockAssistant")
        bubble.setProperty("source", "text")
        bubble.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Minimum)
        bubble.setMaximumWidth(WIDTH - 38)
        box = QVBoxLayout(bubble)
        box.setContentsMargins(10, 7, 10, 6)
        box.setSpacing(2)
        body, copy_button = self._fill_bubble(
            bubble, "assistant", "", stamp, source="text", allow_copy=True
        )
        if copy_button is not None:
            copy_button.setEnabled(False)
        row = QWidget()
        row.setObjectName("chatDockRow")
        row.setProperty("source", "text")
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(0)
        line.addWidget(bubble)
        line.addStretch(1)
        self._messages_layout.insertWidget(self._messages_layout.count() - 1, row)
        self._rows.append(row)
        self.empty_hint.setVisible(False)
        self._stream = {
            "row": row,
            "body": body,
            "copy": copy_button,
            "text": "",
            "stamp": stamp,
            "index": None,
        }
        return self._stream

    def append_stream(self, delta: str) -> None:
        """Grow the streaming bubble with ``delta`` (Markdown is applied whole)."""
        stream = self._stream
        if stream is None:
            return
        piece = str(delta or "")
        if not piece:
            return
        stream["text"] += piece
        text = stream["text"]
        stream["body"].setText(markdown_to_html(text))
        copy_button = stream.get("copy")
        if copy_button is not None:
            copy_button.setEnabled(True)
        index = stream["index"]
        if index is None:
            self._messages.append(
                {"who": "assistant", "text": text, "time": stream["stamp"],
                 "source": "text", "error": False}
            )
            stream["index"] = len(self._messages) - 1
        else:
            self._messages[index]["text"] = text
        self._scroll_to_bottom()

    def end_stream(self) -> None:
        """Finish the streaming bubble: render it, or drop it if it stayed empty."""
        stream = self._stream
        if stream is None:
            return
        self._stream = None
        text = stream["text"]
        if not text.strip():
            row = stream["row"]
            if row in self._rows:
                self._rows.remove(row)
            row.hide()
            row.setParent(None)
            row.deleteLater()
            return
        stream["body"].setText(markdown_to_html(text))
        copy_button = stream.get("copy")
        if copy_button is not None:
            copy_button.setEnabled(True)
        # A finished turn frees the dock unless the host queued more, so the
        # composer stays locked for exactly as long as work is pending.
        if not self._queued_list:
            self.set_busy(False)

    def _send(self) -> None:
        text = self.input.text().strip()
        if not text:
            self.input.setFocus()  # empty/whitespace is refused, never sent
            return
        if self._busy:
            # Row 2597: a turn is running, so show the draft and keep one of
            # them instead of dropping it.
            self.append(text, "user")
            self.queue(text)
            return
        self.input.clear()
        self._dock_send_pending = text
        self.append(text, "user")  # the dock owns the bubble; the host mirrors it
        sender = self._sender
        if sender is None:
            self._dock_send_pending = None
            # No host wired: the local bubble is the whole story.
            return
        self.set_busy(True)
        try:
            accepted = bool(sender(text))
        except Exception as exc:  # noqa: BLE001 - a failed send is one bubble
            self._dock_send_pending = None
            self.set_busy(False)
            self._add("assistant", error_text(exc, getattr(self, "language", None)), error=True)
            return
        self._dock_send_pending = None
        if not accepted:
            # The host refused (should not happen when not busy): give it back.
            self.set_busy(False)
            if self.queue(text):
                self.input.clear()
            else:
                self.input.setText(text)

    @property
    def pending_dock_text(self) -> str | None:
        """The text the dock is currently delivering to the host (or None).

        The window uses this to avoid painting the user bubble twice: the dock
        already appended it, so the window mirrors it to the transcript only.
        """
        return getattr(self, "_dock_send_pending", None)

    def set_voice_notice(self, text: str) -> None:
        """Show a voice-lane notice (mic unavailable, offline, interrupt).

        Empty text hides it, so the voice lane can clear the previous notice
        without knowing whether one is shown.
        """
        value = " ".join(str(text or "").split())
        self.notice.setText(value)
        self.notice.setVisible(bool(value))

    # -- scrolling ---------------------------------------------------------

    def _scroll_now(self) -> None:
        try:
            bar = self.scroll.verticalScrollBar()
            bar.setValue(bar.maximum())
        except RuntimeError:  # the dock was deleted while a timer was queued
            pass

    def _on_range_changed(self, _minimum: int, maximum: int) -> None:
        if self._stick:
            self.scroll.verticalScrollBar().setValue(maximum)

    def _on_scroll_action(self, action: int) -> None:
        # Programmatic setValue never emits actionTriggered; only the user does.
        self._stick = action == QAbstractSlider.SliderAction.SliderToMaximum

    def _scroll_tick(self) -> None:
        self._scroll_now()

    def _scroll_to_bottom(self) -> None:
        self._stick = True
        self._scroll_now()
        if not self._scroll_timer.isActive():
            self._scroll_timer.start()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._scroll_to_bottom()

    # -- theme -------------------------------------------------------------

    def apply_theme(self, theme: str | None = None) -> None:
        """Rebuild the dock sheet for a theme (roles only, same as ``hud_qss``)."""
        self._theme = theme
        self.setStyleSheet(chat_dock_qss(theme))
        self.rail_button.set_theme(theme)
        self.mic_button.set_theme(theme)
        self.wave.set_theme(theme)
        for glyph in self.findChildren(_MicGlyph):
            try:
                glyph.set_theme(theme)
            except RuntimeError:  # a bubble was deleted while the theme changed
                continue
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(WIDTH, 520)
