"""HUD widgets for the Command Center (row 2483).

The mockup (``docs/ui/hud-mockup.html``) is the source of truth for the look:
a navy canvas, translucent bordered cards with a cyan notch, a painted core
orb with concentric rings, animated bars and sparklines.

Every colour comes from :data:`jarvis.ui.design.HUD` (dark) or
:data:`~jarvis.ui.design.HUD_LIGHT`; this module holds no colour literal, so a
theme switch and the light parity of the HUD happen in the design module only.
Painted widgets read the *active* theme at paint time, which is what makes a
live switch follow without rebuilding the page.

Animation rules, the same ones the rest of the UI uses:

* one QTimer per animated widget, 30 fps (33 ms);
* a timer runs only while the widget is visible and motion is allowed, so a
  hidden page costs nothing;
* ``set_reduced_motion(True)`` freezes at a static frame (macOS
  "Reduce motion", or the user's own setting in Settings).
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Sequence

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from . import design
from .a11y import is_activation

log = logging.getLogger(__name__)

FRAME_MS = 33  # ~30 fps
DASH = "\u2014"  # an unavailable value is one em dash, never an invented number

# ``design.HUD`` keeps alpha values as CSS rgba() strings (they are shared with
# the stylesheet). Painted widgets need a QColor, so parse them here - once, in
# one place - instead of duplicating a second palette.
_RGBA = re.compile(
    r"rgba?\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*(?:,\s*([0-9]*\.?[0-9]+)\s*)?\)\s*$"
)


def hud_colour(role: str, alpha: int | None = None, theme: str | None = None) -> QColor:
    """The QColor for a HUD role, with an optional 0..255 alpha override."""
    raw = design.hud_role(role, theme).strip()
    match = _RGBA.match(raw)
    if match:
        colour = QColor(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        fraction = float(match.group(4)) if match.group(4) else 1.0
        colour.setAlphaF(max(0.0, min(1.0, fraction)))
    else:
        colour = QColor(raw)
    if alpha is not None:
        colour.setAlpha(max(0, min(255, int(alpha))))
    return colour


def qss_colour(role: str, theme: str | None = None) -> str:
    """A HUD role as a Qt stylesheet colour (rgba alpha written as a percent)."""
    raw = design.hud_role(role, theme).strip()
    match = _RGBA.match(raw)
    if not match:
        return raw
    fraction = float(match.group(4)) if match.group(4) else 1.0
    return (
        f"rgba({int(match.group(1))}, {int(match.group(2))}, {int(match.group(3))},"
        f" {int(round(fraction * 100))}%)"
    )


def page_theme(window=None, theme: str | None = None) -> str:
    """The resolved dark/light theme a HUD page paints in (row 2507).

    Order: the name the caller passed (``system``/empty follows the running
    theme), then the host window's own resolved ``_theme_name`` (the hook
    ``desktop_qt`` keeps current), then ``design.active_theme()``. A page
    built before the host applied a theme therefore starts from the live
    theme instead of a hard-coded dark default.
    """
    if theme in ("dark", "light"):
        return str(theme)
    name = getattr(window, "_theme_name", None)
    if name in ("dark", "light"):
        return str(name)
    return design.hud_mode(theme)


def paint_theme_of(widget) -> str:
    """The theme a painted HUD widget should use right now.

    Painted children read the theme the page recorded, so a page created
    before a switch and rows created after it both follow without each
    widget growing a constructor argument. Falls back to the active theme.
    """
    node = widget
    while node is not None:
        theme = getattr(node, "_theme", None)
        if theme in ("dark", "light"):
            return str(theme)
        parent = getattr(node, "parentWidget", None)
        node = parent() if callable(parent) else None
    return design.active_theme()


def paint_backdrop(painter: QPainter, rect: QRectF, theme: str | None = None) -> None:
    """The mockup canvas: base fill, radial glow and a faint 48 px grid.

    One helper for every HUD page, so the light table reaches the backdrop
    from the same place the cards and text do (row 2507).
    """
    painter.fillRect(rect, hud_colour("bg", theme=theme))
    glow = QRadialGradient(rect.center(), max(rect.width(), rect.height()) * 0.75)
    glow.setColorAt(0.0, hud_colour("bg_mid", theme=theme))
    glow.setColorAt(0.55, hud_colour("bg", theme=theme))
    glow.setColorAt(1.0, hud_colour("bg_deep", theme=theme))
    painter.fillRect(rect, glow)
    painter.setPen(QPen(hud_colour("grid", theme=theme), 1.0))
    for x in range(0, int(rect.width()) + 1, 48):
        painter.drawLine(x, 0, x, int(rect.height()))
    for y in range(0, int(rect.height()) + 1, 48):
        painter.drawLine(0, y, int(rect.width()), y)


# ---------------------------------------------------------------------------
# identity: the configured assistant name and wake phrase (row 2511)
# ---------------------------------------------------------------------------

#: What a page calls the assistant when the host carries no configuration yet.
#: The shipped config says "Jarvis"; a user who renames it in Settings gets
#: their own name on every HUD page, the wake subtitle and the chat field.
AGENT_NAME = "AI assistant"

#: The shipped wake phrase, used only when the config names none at all.
WAKE_WORD = "hey jarvis"

MAX_NAME = 40  # config.assistant_name rejects anything longer


def _one_line(value: object) -> str:
    """Trimmed, single-spaced, single-line text (a name is never two lines)."""
    return " ".join(str(value).split())


def _as_mapping(value) -> dict:
    """A plain dict from a config mapping, a ``JarvisConfig`` or a store.

    Accepts the shapes a host can hand a page: a mapping, an object with a
    ``raw``/``merged`` mapping, or a callable returning one. Anything else is
    an empty config, never an exception on the UI thread.
    """
    if value is None or isinstance(value, str):
        return {}
    if callable(value) and not hasattr(value, "keys"):
        try:
            value = value()
        except Exception:  # noqa: BLE001 - a broken host must not kill a page
            return {}
    if isinstance(value, dict):
        return value
    for attribute in ("raw", "merged", "config"):
        nested = getattr(value, attribute, None)
        if nested is None:
            continue
        if callable(nested):
            try:
                nested = nested()
            except Exception:  # noqa: BLE001 - same rule: no config, no crash
                continue
        if isinstance(nested, dict):
            return nested
    return {}


def _dig(mapping: dict, *path: str):
    """The value at a dotted path inside nested mappings, or None."""
    node = mapping
    for key in path:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node


def window_cfg(window=None) -> dict:
    """The host's merged config as a dict (``window.cfg`` or its store)."""
    cfg = _as_mapping(getattr(window, "cfg", None))
    if cfg:
        return cfg
    return _as_mapping(getattr(window, "store", None))


def agent_name(window=None, name: str | None = None, default: str = AGENT_NAME) -> str:
    """The configured assistant name: ``app.name`` behind the host window.

    Order: an explicitly injected ``name``, then a name the host exposes as a
    string or callable (``agent_name``/``assistant_name``/``window.name``,
    which ``desktop_qt`` keeps live), then ``app.name`` in ``window.cfg``. The
    default is a neutral :data:`AGENT_NAME`, never a product name: a HUD page
    that has no host must not invent one (row 2511).
    """
    candidates = [name]
    for attribute in ("agent_name", "assistant_name", "name"):
        value = getattr(window, attribute, None)
        if callable(value):
            try:
                value = value()
            except Exception:  # noqa: BLE001 - fall through to the config
                value = None
        candidates.append(value)
    candidates.append(_dig(window_cfg(window), "app", "name"))
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return _one_line(candidate)[:MAX_NAME]
    return default


def _model_phrase(model: object) -> str:
    """An openWakeWord model stem as the phrase it listens for.

    ``hey_jarvis_v0.1`` -> ``hey jarvis``; the version suffix is a file name
    detail, not something the user says.
    """
    text = _one_line(model).replace("_", " ").replace("-", " ")
    words = [word for word in text.split() if not re.fullmatch(r"v?\d+(\.\d+)*", word)]
    return " ".join(words)


def wake_phrase(window=None, name: str | None = None, default: str | None = None) -> str:
    """The phrase that wakes the app, read from config instead of hard-coded.

    Name-wake wakes on the configured name, the openWakeWord mode wakes on its
    configured model (``hey_jarvis_v0.1`` -> ``hey jarvis``), and push-to-talk
    has no phrase at all - an empty string, which a page renders as the mic
    hint rather than a made-up wake word. ``wake.name.alternate_wake_word`` is
    the *secondary* phrase name-wake also accepts, so it never replaces the
    name in the subtitle (row 2511).
    """
    cfg = window_cfg(window)
    mode = _one_line(_dig(cfg, "wake", "mode") or "").lower()
    if mode == "push_to_talk":
        return ""
    if mode == "name":
        return agent_name(window, name)
    model = _dig(cfg, "wake", "wake_word", "model")
    if isinstance(model, str) and model.strip():
        return _model_phrase(model)
    alternate = _dig(cfg, "wake", "name", "alternate_wake_word")
    if isinstance(alternate, str) and alternate.strip():
        return _one_line(alternate)
    if default is not None:
        return _one_line(default)
    # No wake word configured: fall back to the configured agent name rather
    # than a hard-coded phrase (QA sweep D7).
    return agent_name(window, name)


def wake_label(window=None, name: str | None = None) -> str:
    """The listening subtitle: the phrase the user says, or the mic hint."""
    phrase = wake_phrase(window, name)
    if not phrase:
        return "MIC \u00b7 PUSH TO TALK"
    return f'WAKE WORD \u00b7 "{phrase.upper()}"'


def _safe_paint(method):
    """Never let a paint bug escape a C++ virtual (same rule as ui.orb)."""

    def wrapper(self, event):
        try:
            return method(self, event)
        except Exception as exc:  # noqa: BLE001 - a HUD must not crash the app
            key = f"{type(exc).__name__}: {exc}"
            errors = getattr(self, "_paint_errors", None)
            if errors is None:
                errors = self._paint_errors = set()
            if key not in errors:  # log once per distinct error, not at 30 fps
                errors.add(key)
                log.warning("hud paint error in %s: %s", type(self).__name__, key)
            return None

    return wrapper


# ---------------------------------------------------------------------------
# cards and meters
# ---------------------------------------------------------------------------


class HudCard(QFrame):
    """A mockup card: translucent gradient body, 1 px cyan border, left notch."""

    RADIUS = 14.0
    NOTCH_TOP = 14.0
    NOTCH_HEIGHT = 26.0

    def __init__(self, parent=None, *, notch: bool = True):
        super().__init__(parent)
        self.setObjectName("hudCard")
        self._notch = bool(notch)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(14, 12, 14, 12)
        self.body.setSpacing(6)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

    def set_notch(self, on: bool) -> None:
        self._notch = bool(on)
        self.update()

    @_safe_paint
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        if rect.width() <= 2 or rect.height() <= 2:
            painter.end()
            return
        path = QPainterPath()
        path.addRoundedRect(rect, self.RADIUS, self.RADIUS)
        theme = paint_theme_of(self)
        fill = QLinearGradient(rect.topLeft(), rect.bottomRight())
        fill.setColorAt(0.0, hud_colour("panel_top", theme=theme))
        fill.setColorAt(1.0, hud_colour("panel_bottom", theme=theme))
        painter.fillPath(path, fill)
        painter.setPen(QPen(hud_colour("line", theme=theme), 1.0))
        painter.drawPath(path)
        # A faint inner top highlight: the bevel that keeps the card from
        # reading as a flat rectangle on a dark backdrop.
        inner = rect.adjusted(1.0, 1.0, -1.0, -1.0)
        top = QPainterPath()
        top.moveTo(inner.left() + self.RADIUS, inner.top())
        top.lineTo(inner.right() - self.RADIUS, inner.top())
        painter.setPen(QPen(hud_colour("line_soft", theme=theme), 1.0))
        painter.drawPath(top)
        if self._notch:
            notch = QRectF(
                rect.left(), rect.top() + self.NOTCH_TOP, 3.0, self.NOTCH_HEIGHT
            )
            glow = QLinearGradient(notch.topLeft(), notch.bottomLeft())
            glow.setColorAt(0.0, hud_colour("cyan", theme=theme))
            glow.setColorAt(1.0, hud_colour("cyan", 0, theme=theme))
            painter.fillRect(notch, glow)
        painter.end()


class HudMeter(QWidget):
    """A thin progress rail (track + teal-to-cyan fill), as on the mockup cards."""

    HEIGHT = 6

    def __init__(self, parent=None):
        super().__init__(parent)
        self._fraction = 0.0
        self.setFixedHeight(self.HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_fraction(self, value: float | None) -> None:
        """0..1, or None for "unknown" (the rail shows track only)."""
        try:
            number = None if value is None else float(value)
        except (TypeError, ValueError):
            number = None
        self._fraction = 0.0 if number is None else max(0.0, min(1.0, number))
        self.update()

    def fraction(self) -> float:
        return self._fraction

    @_safe_paint
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.0, 1.0, 0.0, -1.0)
        theme = paint_theme_of(self)
        radius = rect.height() / 2.0
        track = QPainterPath()
        track.addRoundedRect(rect, radius, radius)
        painter.fillPath(track, hud_colour("line_soft", theme=theme))
        if self._fraction > 0.0:
            fill_rect = QRectF(rect.left(), rect.top(), rect.width() * self._fraction, rect.height())
            fill = QPainterPath()
            fill.addRoundedRect(fill_rect, radius, radius)
            gradient = QLinearGradient(fill_rect.topLeft(), fill_rect.topRight())
            gradient.setColorAt(0.0, hud_colour("teal", theme=theme))
            gradient.setColorAt(1.0, hud_colour("cyan", theme=theme))
            painter.fillPath(fill, gradient)
        painter.end()


# ---------------------------------------------------------------------------
# orb + wave
# ---------------------------------------------------------------------------


class HudOrb(QWidget):
    """The mockup's core: concentric rings, ticks and a rotating arc.

    The arc steps ~1.2 degrees per 30 fps frame. The timer starts only while
    the orb is visible and motion is allowed, so a hidden page (or an app with
    Reduce motion on) never burns a frame.
    """

    MIN_SIDE = 180

    def __init__(self, diameter: int = 320, parent=None):
        super().__init__(parent)
        self._on_click = None
        self._angle = 0.0
        self._reduced = False
        self._timer = QTimer(self)
        self._timer.setInterval(FRAME_MS)
        self._timer.timeout.connect(self._advance)
        self._preferred = max(self.MIN_SIDE, int(diameter))
        self.setMinimumSize(self.MIN_SIDE, self.MIN_SIDE)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName("Assistant core")
        self.setAccessibleDescription("A rotating core that shows the assistant is listening.")

    # -- click to talk -----------------------------------------------------

    def set_clickable(self, on_click) -> None:
        """Make the orb a button: mouse, Return and Space all call ``on_click``."""
        self._on_click = on_click
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setAccessibleName("Talk")
        self.setAccessibleDescription("Starts listening. Press again to send what you said.")
        self.setToolTip("Talk")

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._on_click is None or event.button() != Qt.MouseButton.LeftButton:
            return super().mouseReleaseEvent(event)
        offset = event.position() - QPointF(self.width() / 2.0, self.height() / 2.0)
        if math.hypot(offset.x(), offset.y()) <= min(self.width(), self.height()) / 2.0:
            self._on_click()
        return None

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._on_click is None or not is_activation(event):
            return super().keyPressEvent(event)
        self._on_click()
        return None

    # -- animation ---------------------------------------------------------

    def set_reduced_motion(self, on: bool) -> None:
        self._reduced = bool(on)
        self._sync_timer()
        self.update()

    def reduced_motion(self) -> bool:
        return self._reduced

    def is_animating(self) -> bool:
        return self._timer.isActive()

    def timer(self) -> QTimer:
        """The animation timer (tests read it; nothing else should start it)."""
        return self._timer

    def _advance(self) -> None:
        if self._reduced or not self.isVisible():
            self._sync_timer()
            return
        self._angle = (self._angle + 1.2) % 360.0
        self.update()

    def _sync_timer(self) -> None:
        want = (not self._reduced) and self.isVisible()
        if want and not self._timer.isActive():
            self._timer.start()
        elif not want and self._timer.isActive():
            self._timer.stop()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._sync_timer()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._sync_timer()
        super().hideEvent(event)

    # -- geometry ----------------------------------------------------------

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(self._preferred, self._preferred)

    @_safe_paint
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        side = float(min(self.width(), self.height()))
        if side <= 4:
            painter.end()
            return
        cx, cy = self.width() / 2.0, self.height() / 2.0
        radius = side / 2.0 - 6.0
        pulse = 0.5 + 0.5 * math.sin(math.radians(self._angle * 2.0))
        theme = paint_theme_of(self)

        halo = QRadialGradient(cx, cy, radius)
        halo.setColorAt(0.0, hud_colour("cyan", int(28 + 18 * pulse), theme=theme))
        halo.setColorAt(0.55, hud_colour("cyan", int(12 + 8 * pulse), theme=theme))
        halo.setColorAt(1.0, hud_colour("cyan", 0, theme=theme))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(halo)
        painter.drawEllipse(QRectF(cx - radius, cy - radius, radius * 2, radius * 2))

        # Outer ring + the rotating cyan arc.
        outer = QRectF(cx - radius, cy - radius, radius * 2, radius * 2)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(hud_colour("line", theme=theme), 1.0))
        painter.drawEllipse(outer)
        arc_rect = outer.adjusted(2.0, 2.0, -2.0, -2.0)
        painter.setPen(
            QPen(
                hud_colour("cyan", 210, theme=theme),
                max(1.6, radius * 0.012),
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
            )
        )
        painter.drawArc(arc_rect, int(self._angle * 16.0), int(86.0 * 16.0))
        painter.setPen(
            QPen(
                hud_colour("teal", 150, theme=theme),
                max(1.2, radius * 0.008),
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
            )
        )
        painter.drawArc(arc_rect, int((self._angle * -2.0 + 200.0) * 16.0), int(52.0 * 16.0))

        # Ticks: every 6 degrees, stronger every 30.
        tick_outer = radius - 2.0
        for step in range(60):
            angle = math.radians(step * 6.0)
            length = 9.0 if step % 5 == 0 else 4.0
            strength = 120 if step % 5 == 0 else 55
            painter.setPen(QPen(hud_colour("cyan", strength, theme=theme), 1.0))
            x0 = cx + math.cos(angle) * (tick_outer - length)
            y0 = cy + math.sin(angle) * (tick_outer - length)
            x1 = cx + math.cos(angle) * tick_outer
            y1 = cy + math.sin(angle) * tick_outer
            painter.drawLine(QPointF(x0, y0), QPointF(x1, y1))

        # Dashed middle ring, then the solid inner ring.
        dashed = radius * 0.86
        pen = QPen(hud_colour("line", theme=theme), 1.0, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawEllipse(QRectF(cx - dashed, cy - dashed, dashed * 2, dashed * 2))
        inner = radius * 0.74
        painter.setPen(QPen(hud_colour("line", theme=theme), 1.2))
        painter.drawEllipse(QRectF(cx - inner, cy - inner, inner * 2, inner * 2))

        # Core: a radial cyan sphere with a faint hex glyph on top.
        core_radius = radius * (0.52 + 0.015 * pulse)
        core = QRadialGradient(cx, cy - core_radius * 0.12, core_radius)
        core.setColorAt(0.0, hud_colour("text_hi", theme=theme))
        core.setColorAt(0.22, hud_colour("cyan", theme=theme).lighter(118))
        core.setColorAt(0.58, hud_colour("cyan", theme=theme).darker(165))
        core.setColorAt(1.0, hud_colour("bg_mid", theme=theme))
        if hud_colour("bg_mid", theme=theme).lightness() > 127:
            # Light theme: fading into the white page cut a white patch out of
            # the orb's lower half, so the light orb stays one solid accent.
            accent = hud_colour("cyan", theme=theme)
            core.setStops([(0.0, accent.lighter(140)), (0.7, accent), (1.0, accent.darker(115))])
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(core)
        painter.drawEllipse(QRectF(cx - core_radius, cy - core_radius, core_radius * 2, core_radius * 2))

        glyph = QPolygonF(
            [
                QPointF(
                    cx + math.cos(math.radians(60.0 * index - 90.0)) * core_radius * 0.46,
                    cy + math.sin(math.radians(60.0 * index - 90.0)) * core_radius * 0.46,
                )
                for index in range(6)
            ]
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(
            QPen(
                hud_colour("bg_deep", 220, theme=theme),
                max(1.2, core_radius * 0.02),
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
            )
        )
        if self._on_click is None:
            painter.drawPolygon(glyph)
        else:
            _paint_orb_mic(painter, cx, cy, core_radius, theme)
            if self.hasFocus():
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(hud_colour("text_hi", theme=theme), 2.0))
                painter.drawEllipse(outer.adjusted(1.0, 1.0, -1.0, -1.0))
        painter.end()


def _paint_orb_mic(painter: QPainter, cx: float, cy: float, core: float, theme) -> None:
    """A microphone on the core, so the orb reads as the thing to tap."""
    pen = QPen(hud_colour("bg_deep", 235, theme=theme), max(2.0, core * 0.07))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    width, height = core * 0.30, core * 0.48
    painter.drawRoundedRect(
        QRectF(cx - width / 2, cy - core * 0.36, width, height), width / 2, width / 2
    )
    cradle = QRectF(cx - core * 0.27, cy - core * 0.28, core * 0.54, core * 0.54)
    painter.drawArc(cradle, 180 * 16, 180 * 16)
    painter.drawLine(QPointF(cx, cradle.bottom()), QPointF(cx, cy + core * 0.40))
    painter.drawLine(QPointF(cx - core * 0.14, cy + core * 0.40), QPointF(cx + core * 0.14, cy + core * 0.40))


class HudWave(QWidget):
    """The listening bars / core-activity equalizer, painted, 30 fps."""

    BAR_WIDTH = 3
    GAP = 4

    def __init__(self, bars: int = 12, parent=None, *, colour: str = "cyan"):
        super().__init__(parent)
        self._bars = max(1, int(bars))
        self._colour = str(colour)
        self._phase = 0.0
        self._active = True
        self._reduced = False
        self.setFixedHeight(26)
        self.setMinimumWidth(self._bars * self.BAR_WIDTH + (self._bars - 1) * self.GAP)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._timer = QTimer(self)
        self._timer.setInterval(FRAME_MS)
        self._timer.timeout.connect(self._advance)
        self.setAccessibleName("Voice activity")

    # -- animation ---------------------------------------------------------

    def set_active(self, on: bool) -> None:
        self._active = bool(on)
        self._sync_timer()
        self.update()

    def set_reduced_motion(self, on: bool) -> None:
        self._reduced = bool(on)
        self._sync_timer()
        self.update()

    def is_animating(self) -> bool:
        return self._timer.isActive()

    def _advance(self) -> None:
        if not self._active or self._reduced or not self.isVisible():
            self._sync_timer()
            return
        self._phase = (self._phase + 0.11) % (math.pi * 200.0)
        self.update()

    def _sync_timer(self) -> None:
        want = self._active and (not self._reduced) and self.isVisible()
        if want and not self._timer.isActive():
            self._timer.start()
        elif not want and self._timer.isActive():
            self._timer.stop()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._sync_timer()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._sync_timer()
        super().hideEvent(event)

    # -- painting ----------------------------------------------------------

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(self.minimumWidth(), self.height())

    def _height_of(self, index: int) -> float:
        lo, hi = 5.0, float(max(8, self.height() - 2))
        if self._reduced or not self._active:
            return lo + (hi - lo) * (0.55 if index % 2 else 0.35)
        wave = 0.5 + 0.5 * math.sin(self._phase + index * 0.55)
        return lo + (hi - lo) * (0.25 + 0.75 * wave)

    @_safe_paint
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        total = self._bars * self.BAR_WIDTH + (self._bars - 1) * self.GAP
        left = (self.width() - total) / 2.0
        bottom = float(self.height()) - 1.0
        colour = hud_colour(self._colour, theme=paint_theme_of(self))
        painter.setPen(Qt.PenStyle.NoPen)
        for index in range(self._bars):
            height = self._height_of(index)
            bar = QRectF(
                left + index * (self.BAR_WIDTH + self.GAP), bottom - height,
                float(self.BAR_WIDTH), height,
            )
            painter.setBrush(colour)
            painter.drawRoundedRect(bar, 1.6, 1.6)
        painter.end()


# ---------------------------------------------------------------------------
# sparkline + stat
# ---------------------------------------------------------------------------


class HudSparkline(QWidget):
    """A filled polyline (QPolygonF) of the last N samples, mockup style."""

    def __init__(self, values: Sequence[float] | None = None, parent=None, *, colour: str = "cyan"):
        super().__init__(parent)
        self._values: list[float] = []
        self._colour = str(colour)
        self.setMinimumHeight(38)
        self.setMinimumWidth(40)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.set_values(values or [])

    def set_values(self, values: Sequence[float] | None) -> None:
        clean: list[float] = []
        for value in values or []:
            try:
                clean.append(float(value))
            except (TypeError, ValueError):
                continue
        self._values = clean[-120:]
        self.update()

    def values(self) -> tuple[float, ...]:
        return tuple(self._values)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(80, 42)

    @_safe_paint
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(1.0, 3.0, -1.0, -2.0)
        if rect.width() <= 2 or rect.height() <= 2:
            painter.end()
            return
        theme = paint_theme_of(self)
        if len(self._values) < 2:
            painter.setPen(QPen(hud_colour("line_soft", theme=theme), 1.2))
            mid = rect.top() + rect.height() / 2.0
            painter.drawLine(QPointF(rect.left(), mid), QPointF(rect.right(), mid))
            painter.end()
            return
        low, high = min(self._values), max(self._values)
        span = (high - low) or 1.0
        points: list[QPointF] = []
        count = len(self._values)
        for index, value in enumerate(self._values):
            x = rect.left() + rect.width() * (index / (count - 1))
            y = rect.bottom() - rect.height() * ((value - low) / span)
            points.append(QPointF(x, y))
        line = QPolygonF(points)
        fill_points = list(points) + [QPointF(rect.right(), rect.bottom()), QPointF(rect.left(), rect.bottom())]
        gradient = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        gradient.setColorAt(0.0, hud_colour(self._colour, 52, theme=theme))
        gradient.setColorAt(1.0, hud_colour(self._colour, 0, theme=theme))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(gradient)
        painter.drawPolygon(QPolygonF(fill_points))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(
            QPen(
                hud_colour(self._colour, 220, theme=theme),
                1.6,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.drawPolyline(line)
        painter.end()


class ElidedLabel(QLabel):
    """A one-line label that elides with '…' instead of clipping (row 2511).

    ``text()`` still returns the whole string the caller set - that is what a
    screen reader reads and what a test comparing content sees - while
    :meth:`shown_text` is what is actually painted: the same string shortened
    with a trailing ellipsis when the label is narrower than it. The full text
    is also the tooltip, so nothing is lost on hover.
    """

    def __init__(self, text: str = "", parent=None, *, mode: Qt.TextElideMode | None = None):
        super().__init__(parent)
        self._full = ""
        self._mode = mode or Qt.TextElideMode.ElideRight
        self.setMinimumWidth(0)
        self.setText(text)

    # -- text --------------------------------------------------------------

    def setText(self, text) -> None:  # noqa: N802 - Qt API
        self._full = "" if text is None else str(text)
        self.setToolTip(self._full)
        self.setAccessibleName(self._full)
        self._reflow()

    def text(self) -> str:  # noqa: N802 - Qt API
        return self._full

    def full_text(self) -> str:
        return self._full

    def shown_text(self) -> str:
        """Exactly what is painted: ``text()``, elided to the current width."""
        return super().text()

    def set_elide_mode(self, mode: Qt.TextElideMode) -> None:
        self._mode = mode
        self._reflow()

    # -- geometry ----------------------------------------------------------

    def _available(self) -> int:
        return max(0, self.contentsRect().width())

    def _padding(self) -> int:
        """The QSS padding + border the label paints inside its own rect."""
        margins = self.contentsMargins()
        return max(0, margins.left() + margins.right())

    def _elide(self) -> str:
        available = self._available()
        if not self._full or available <= 0:
            return ""
        return self.fontMetrics().elidedText(self._full, self._mode, available)

    def _reflow(self) -> None:
        shown = self._elide()
        if super().text() != shown:
            QLabel.setText(self, shown)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        metrics = self.fontMetrics()
        width = metrics.horizontalAdvance(self._full) if self._full else 0
        return QSize(width + self._padding() + 2, super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(0, super().minimumSizeHint().height())

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._reflow()

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt API
        """A new font or stylesheet changes the width the text needs."""
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._reflow()


class HudHeader(QWidget):
    """The HUD top strip: brand | search | status pill | spacer | clock.

    Row 2511: the columns get fixed widths computed from the strip's own width
    in :meth:`resizeEvent` - no QBoxLayout negotiates them - so a narrow window
    shortens the elastic status column (which elides with '…') instead of
    pushing the clock on top of it. The brand and the search field keep a floor
    and shrink no further; the tab chips (:class:`~jarvis.ui.hud_workspace`
    passes them as ``middle``) drop out once the status has no room left,
    because the rail already carries that navigation.
    """

    HEIGHT = 56
    GAP = 12
    BRAND_MIN, BRAND_MAX = 160, 260
    #: A field narrower than its placeholder would clip the words (row 2511):
    #: the floor covers "Search tiles or commands…" plus the painted magnifier.
    SEARCH_MIN, SEARCH_MAX = 220, 340
    MIDDLE_MIN, MIDDLE_MAX = 300, 340
    PILL_MIN, PILL_MAX = 168, 430
    PILL_HEIGHT = 34  # the QSS pill: 12 px text + 6 px padding + 1 px border
    CLOCK_WIDTH = 132

    def __init__(self, search: QWidget, parent=None, *, middle: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("hudHeader")
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(self.HEIGHT)
        self._middle_visible = middle is not None

        self.brand_box = QWidget(self)
        brand = QVBoxLayout(self.brand_box)
        brand.setContentsMargins(0, 0, 0, 0)
        brand.setSpacing(1)
        brand.addStretch(1)
        self.brand = ElidedLabel("", self.brand_box)
        self.brand.setObjectName("hudBrand")
        self.brand_sub = ElidedLabel("", self.brand_box)
        self.brand_sub.setObjectName("hudBrandSub")
        brand.addWidget(self.brand)
        brand.addWidget(self.brand_sub)
        brand.addStretch(1)

        self.search = search
        self.search.setParent(self)

        self.pill = ElidedLabel("", self)
        self.pill.setObjectName("hudPill")
        self.pill.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.middle = middle
        if middle is not None:
            middle.setParent(self)

        self.clock_box = QWidget(self)
        clock = QVBoxLayout(self.clock_box)
        clock.setContentsMargins(0, 0, 0, 0)
        clock.setSpacing(1)
        clock.addStretch(1)
        self.clock = QLabel("--:--", self.clock_box)
        self.clock.setObjectName("hudClock")
        self.clock.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.clock_date = ElidedLabel(DASH, self.clock_box)
        self.clock_date.setObjectName("hudClockDate")
        self.clock_date.setAlignment(Qt.AlignmentFlag.AlignRight)
        clock.addWidget(self.clock)
        clock.addWidget(self.clock_date)
        clock.addStretch(1)

    # -- widths ------------------------------------------------------------

    @staticmethod
    def _clamp(value: int, low: int, high: int) -> int:
        return max(low, min(high, value))

    #: A page with no status to report sets this, so a resize does not redraw it.
    pill_off = False

    def columns(self, width: int | None = None) -> dict[str, int]:
        """The column widths for ``width`` (default: this strip's width).

        The four (five with tabs) columns plus their gaps always sum to the
        width, so two columns can never overlap; the leftover space stays
        between the status pill and the clock, where the mockup has a spacer.
        The tab chips only get a column when they fit at a readable width -
        the same rule the rail already follows, because the chips repeat it.
        """
        width = self.width() if width is None else int(width)
        widths = self._column_widths(width, with_middle=self._middle_visible)
        if self._middle_visible and widths["pill"] < self.PILL_MIN:
            widths = self._column_widths(width, with_middle=False)
            widths["middle"] = 0
        return widths

    def _column_widths(self, width: int, *, with_middle: bool) -> dict[str, int]:
        gaps = 4 if with_middle else 3
        # The clock keeps its two lines ("18:24" over "Sat 19 Dec · IST") until
        # the strip is genuinely narrow; then it shrinks and elides the date.
        clock = self.CLOCK_WIDTH if width >= 560 else max(72, width // 8)
        spare = max(0, width - clock - gaps * self.GAP)
        brand = self._clamp(int(spare * 0.24), self.BRAND_MIN, self.BRAND_MAX)
        search = self._clamp(int(spare * 0.26), self.SEARCH_MIN, self.SEARCH_MAX)
        middle = 0
        middle_floor = self.MIDDLE_MIN
        if with_middle and self.middle is not None:
            # The chips keep their own natural widths: their column is sized to
            # the row's hint, so "COMMAND" or "WORKSPACE" is never cut in half.
            middle_floor = min(
                self.MIDDLE_MAX, max(self.MIDDLE_MIN, self.middle.sizeHint().width())
            )
            middle = self._clamp(int(spare * 0.30), middle_floor, self.MIDDLE_MAX)
        pill = spare - brand - search - middle
        # The status column is the elastic one; the others only give back what
        # they hold above their own floor, so nothing is ever squeezed to zero.
        for key, floor in (("search", self.SEARCH_MIN), ("middle", middle_floor),
                           ("brand", self.BRAND_MIN)):
            if pill >= self.PILL_MIN:
                break
            if key == "middle" and middle <= 0:
                continue
            current = {"search": search, "middle": middle, "brand": brand}[key]
            cut = min(max(0, current - floor), self.PILL_MIN - pill)
            if key == "search":
                search -= cut
            elif key == "middle":
                middle -= cut
            else:
                brand -= cut
            pill += cut
        pill = max(0, min(pill, self.PILL_MAX))
        # Last resort for a strip narrower than the floors add up to (a window
        # dragged below the page minimum): scale the flexible columns down so
        # the row still sums to the width and no column can overlap another.
        room = max(0, width - clock - gaps * self.GAP)
        used = brand + search + middle + pill
        if used > room and used > 0:
            scale = room / used
            brand = int(brand * scale)
            search = int(search * scale)
            middle = int(middle * scale)
            pill = max(0, room - brand - search - middle)
        return {"brand": brand, "search": search, "middle": middle,
                "pill": pill, "clock": clock}

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        """A strip narrows to its floor; the status column elides, never spills."""
        return QSize(0, self.HEIGHT)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        width = self.BRAND_MIN + self.SEARCH_MIN + self.PILL_MIN + self.CLOCK_WIDTH + 3 * self.GAP
        if self.middle is not None:
            width += self.MIDDLE_MIN + self.GAP
        return QSize(width, self.HEIGHT)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self.layout_columns()

    def layout_columns(self) -> None:
        """Place every column; called on resize and whenever text changes."""
        width = self.width()
        height = self.height()
        if self.middle is not None:
            # The tab chips are the first thing to go: a narrow window keeps
            # the status and the clock readable, and the rail still navigates.
            # Hysteresis: showing them again needs the pill's floor to fit.
            if self._middle_visible and self.columns(width)["middle"] <= 0:
                self._middle_visible = False
            elif not self._middle_visible:
                self._middle_visible = True
                if self.columns(width)["middle"] <= 0:
                    self._middle_visible = False
            self.middle.setVisible(self._middle_visible)
        widths = self.columns(width)
        x = 0
        self.brand_box.setGeometry(x, 0, widths["brand"], height)
        x += widths["brand"] + self.GAP

        search_height = min(max(28, self.search.sizeHint().height()), height)
        self.search.setGeometry(
            x, (height - search_height) // 2, widths["search"], search_height
        )
        x += widths["search"] + self.GAP

        if self._middle_visible and self.middle is not None:
            middle_height = min(max(24, self.middle.sizeHint().height()), height)
            self.middle.setGeometry(
                x, (height - middle_height) // 2, widths["middle"], middle_height
            )
            x += widths["middle"] + self.GAP

        clock_left = max(0, width - widths["clock"])
        pill_width = min(widths["pill"], max(0, clock_left - self.GAP - x))
        pill_height = min(self.PILL_HEIGHT, height)
        self.pill.setGeometry(x, (height - pill_height) // 2, pill_width, pill_height)
        self.pill.setVisible(pill_width > 24 and not self.pill_off)
        self.clock_box.setGeometry(clock_left, 0, widths["clock"], height)


class HudStat(QWidget):
    """A caption + value (+ optional detail) block, the HUD's unit of text.

    ``inline=True`` lays the caption and value on one row (the side cards'
    "Used 75%" lines); the default stacks them like the briefing cells.
    ``elide=True`` gives the caption and detail an :class:`ElidedLabel`, so a
    narrow cell shows "MEETIN…" instead of a chopped word (row 2511).
    """

    def __init__(
        self,
        caption: str = "",
        value: str = DASH,
        detail: str = "",
        parent=None,
        *,
        inline: bool = False,
        caption_name: str = "hudKicker",
        value_name: str = "hudBig",
        detail_name: str = "hudDetail",
        stretch: bool = True,
        elide: bool = False,
    ):
        super().__init__(parent)
        label_class = ElidedLabel if elide else QLabel
        self.caption_label = label_class(str(caption))
        self.caption_label.setObjectName(caption_name)
        self.value_label = QLabel(str(value))
        self.value_label.setObjectName(value_name)
        self.detail_label = QLabel(str(detail))
        self.detail_label.setObjectName(detail_name)
        self.detail_label.setWordWrap(True)
        self.detail_label.setVisible(bool(detail))
        if inline:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            row.addWidget(self.caption_label)
            row.addStretch(1)
            row.addWidget(self.value_label)
            outer = QVBoxLayout(self)
            outer.setContentsMargins(0, 0, 0, 0)
            outer.setSpacing(2)
            outer.addLayout(row)
            outer.addWidget(self.detail_label)
        else:
            layout = QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(3)
            layout.addWidget(self.caption_label)
            layout.addWidget(self.value_label)
            layout.addWidget(self.detail_label)
            if stretch:
                layout.addStretch(1)

    # -- text --------------------------------------------------------------

    def set_caption(self, text: str) -> None:
        self.caption_label.setText(str(text))

    def set_value(self, text: str) -> None:
        self.value_label.setText(str(text))
        if str(text) not in ("", DASH) and self.value_label.parentWidget() is not None:
            # hide_placeholder_labels may have hidden both while there was no value
            self.value_label.setVisible(True)
            if self.parentWidget() is not None:
                self.setVisible(True)

    def set_detail(self, text: str) -> None:
        self.detail_label.setText(str(text))
        self.detail_label.setVisible(bool(text))

    def value_text(self) -> str:
        return self.value_label.text()

    def caption_text(self) -> str:
        return self.caption_label.text()

    def detail_text(self) -> str:
        return self.detail_label.text()


# ---------------------------------------------------------------------------
# the page stylesheet
# ---------------------------------------------------------------------------


def hud_qss(theme: str | None = None, *, scale: float = 1.0) -> str:
    """HUD label rules, built from the palette (never a colour literal).

    Applied by the Command Center page to its own root widget. Only the HUD's
    object names are styled, so nothing here leaks into the rest of the app.
    """
    from .theme import finalize_qss

    c = lambda role: qss_colour(role, theme)  # noqa: E731 - terse by design
    sheet = f"""
    QFrame#hudCell, QFrame#hudTile {{
        background: {c('panel_bottom')};
        border: 1px solid {c('line_soft')};
        border-radius: 12px;
    }}
    QFrame#hudRow {{ border: 1px solid transparent; border-radius: 8px; }}
    QFrame[clickable="true"]:focus {{ border: 2px solid {c('cyan')}; }}
    QWidget#hudPage {{ background: transparent; }}
    QLabel#hudBrand {{
        color: {c('cyan')}; font-size: 13px; font-weight: 700; letter-spacing: 6px;
    }}
    QLabel#hudBrandSub {{ color: {c('dim')}; font-size: 12px; letter-spacing: 2px; }}
    QLabel#hudPill {{
        color: {c('teal')}; background: {c('teal_soft')};
        border: 1px solid {c('line')}; border-radius: 999px;
        padding: 6px 10px; font-size: 12px; font-weight: 600; letter-spacing: 1px;
    }}
    QLabel#hudPill[online="false"] {{ color: {c('amber')}; background: transparent; }}
    QLabel#hudClock {{
        color: {c('text_hi')}; font-size: 20px; font-weight: 600; letter-spacing: 1px;
    }}
    QLabel#hudClockDate {{ color: {c('dim')}; font-size: 12px; letter-spacing: 2px; }}
    QLabel#hudKicker {{
        color: {c('dim')}; font-size: 12px; font-weight: 700; letter-spacing: 2px;
    }}
    QLabel#hudBig {{ color: {c('text_hi')}; font-size: 40px; font-weight: 700; }}
    QLabel#hudBigOn {{ color: {c('teal')}; font-size: 30px; font-weight: 700; letter-spacing: 2px; }}
    QLabel#hudOk {{ color: {c('teal')}; font-size: 12px; letter-spacing: 2px; }}
    QLabel#hudDetail {{ color: {c('dim')}; font-size: 12px; }}
    QLabel#hudRowCaption {{ color: {c('dim')}; font-size: 12px; }}
    QLabel#hudRowValue {{ color: {c('text')}; font-size: 13px; }}
    QLabel#hudRowValue[tone="ok"] {{ color: {c('teal')}; }}
    QLabel#hudBigOn[tone="warn"], QLabel#hudOk[tone="warn"] {{ color: {c('amber')}; }}
    QLabel#hudQuote {{
        color: {c('text')}; background: {c('panel')};
        border: 1px solid {c('line')}; border-radius: 999px;
        padding: 9px 18px; font-size: 12px;
    }}
    QLabel#hudListen {{
        color: {c('cyan')}; font-size: 12px; font-weight: 700; letter-spacing: 5px;
    }}
    QLabel#hudListenSub {{ color: {c('dim')}; font-size: 12px; letter-spacing: 2px; }}
    QLabel#hudCellValue {{
        color: {c('text_hi')}; font-size: 26px; font-weight: 700;
    }}
    QLabel#hudCellCaption {{ color: {c('dim')}; font-size: 12px; letter-spacing: 2px; }}
    QLabel#hudCellDetail {{ color: {c('dim')}; font-size: 12px; }}
    QLabel#hudTileKicker {{ color: {c('dim')}; font-size: 12px; letter-spacing: 1px; }}
    QLabel#hudTileValue {{ color: {c('text_hi')}; font-size: 20px; font-weight: 700; }}
    QLabel#hudSectionKicker {{
        color: {c('dim')}; font-size: 12px; font-weight: 700; letter-spacing: 2px;
    }}
    QLabel#hudLink {{ color: {c('cyan')}; font-size: 12px; letter-spacing: 1px; }}
    QLabel#hudUpdated {{ color: {c('teal')}; font-size: 12px; letter-spacing: 1px; }}
    """
    return finalize_qss(sheet, scale=scale)


def hide_placeholder_labels(root) -> int:
    """Hide labels still showing the em-dash placeholder (QA sweep D3).

    A tile without data must disappear, not show a bare dash and never a
    fabricated zero.  Call once after a render, at the end of a page's apply
    path.
    """
    hidden = 0
    for widget in root.findChildren(QLabel):
        if widget.text().strip() == DASH:
            widget.setText("")
            widget.setVisible(False)
            hidden += 1
    # A whole telemetry row with no value disappears, not just its number.
    for widget in root.findChildren(HudStat):
        if widget.value_text().strip() in ("", DASH):
            widget.setVisible(False)
            hidden += 1
    return hidden
