"""The voice orb: one big control with eleven honest states ("stopped" is the kill switch).

It is also the single microphone button (click, Space or Enter). State is never
carried by colour alone: every state has its own glyph and its own plain label,
so it reads the same in grey scale and through a screen reader.

Reduced motion: no timer-driven change at all. The orb is a static ring, glyph
and label for every state.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QRadialGradient
from PySide6.QtWidgets import QPushButton, QSizePolicy

from . import a11y, design

log = logging.getLogger(__name__)

STATES = (
    "idle", "listening", "thinking", "speaking",
    "error", "muted", "offline", "needs_permission", "stopped",
    "mic_silent", "no_mic",
)

# Plain words, shown under the orb and read by a screen reader.
LABELS = {
    "idle": "Ready",
    "listening": "Listening",
    "thinking": "Thinking",
    "speaking": "Speaking",
    "error": "Something went wrong",
    "muted": "Microphone is off",
    "offline": "Brain is offline",
    "needs_permission": "Microphone needs permission",
    "stopped": "Stopped",
    "mic_silent": "I can't hear your microphone",
    "no_mic": "No microphone found",
}

# Which token colours each state uses (a token name, never a hex).
_COLOUR = {
    "idle": "accent",
    "listening": "accent_hi",
    "thinking": "text_dim",
    "speaking": "accent2",
    "error": "danger",
    "muted": "text_dim",
    "offline": "warn",
    "needs_permission": "warn",
    "stopped": "text",
    "mic_silent": "warn",
    "no_mic": "danger",
}

# A glyph per state (the non-colour cue).
GLYPH = {
    "idle": "mic",
    "listening": "mic",
    "thinking": "dots",
    "speaking": "speaker",
    "error": "alert",
    "muted": "mic_off",
    "offline": "wifi_off",
    "needs_permission": "lock",
    "stopped": "stop",
    "mic_silent": "mic_off",
    "no_mic": "mic_off",
}


def _fallback_tokens() -> dict[str, str]:
    """The running theme's table: the orb owns no colours of its own."""
    return design.active_tokens()


class VoiceOrb(QPushButton):
    """Click / Space / Enter to talk; the picture is the state."""

    def __init__(self, tokens: Callable[[], dict[str, str]] | None = None,
                 diameter: int = 176, parent=None):
        super().__init__(parent)
        self._paint_errors: set[str] = set()
        self._tokens = tokens or _fallback_tokens
        self._state = "idle"
        self._level = 0.0
        self._phase = 0.0
        self._reduced = False
        self.setObjectName("voiceOrb")
        self.setFixedSize(diameter, diameter)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFlat(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setProperty("voice", "idle")
        self.setToolTip(LABELS["idle"])
        self.setAccessibleDescription(f"{LABELS['idle']}. Press Space to talk or stop.")

    # -- state -------------------------------------------------------------

    @property
    def state(self) -> str:
        return self._state

    @property
    def label(self) -> str:
        return LABELS[self._state]

    @property
    def phase(self) -> float:
        return self._phase

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return self.size()

    def set_state(self, state: str) -> None:
        state = state if state in STATES else "idle"
        if state == self._state:
            return
        self._state = state
        self.setProperty("voice", state)
        self.setToolTip(LABELS[state])
        self.setAccessibleDescription(f"{LABELS[state]}. Press Space to talk or stop.")
        try:  # tell a screen reader the state changed (best effort)
            from PySide6.QtGui import QAccessible, QAccessibleEvent

            QAccessible.updateAccessibility(
                QAccessibleEvent(self, QAccessible.Event.DescriptionChanged)
            )
        except Exception:  # noqa: BLE001 - accessibility is never a reason to crash
            pass
        self.update()

    def set_level(self, level: float) -> None:
        self._level = max(0.0, min(1.0, float(level)))
        if not self._reduced:
            self.update()

    def set_reduced_motion(self, on: bool) -> None:
        self._reduced = bool(on)
        if self._reduced:
            self._phase = 0.0
            self._level = 0.0
        self.update()

    def tick(self, dt: float) -> None:
        if self._reduced:
            return
        self._phase = (self._phase + dt) % 1000.0
        self.update()

    # -- painting ----------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        try:
            self._paint()
        except Exception as exc:  # noqa: BLE001 - never let a paint bug escape a C++ virtual
            key = f"{type(exc).__name__}: {exc}"
            if key not in self._paint_errors:  # log once per distinct error, not at 30 fps
                self._paint_errors.add(key)
                log.warning("orb paint failed: %s", key, exc_info=True)

    def _colour(self, name: str, alpha: int = 255) -> QColor:
        tokens = self._tokens()
        colour = QColor(tokens.get(name) or tokens["accent"])
        colour.setAlpha(alpha)
        return colour

    def _paint(self) -> None:
        painter = QPainter(self)
        try:
            self._paint_with(painter)
        finally:
            painter.end()

    def _paint_with(self, painter: QPainter) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        cx, cy = w / 2.0, h / 2.0
        radius = min(w, h) / 2.0 - 8.0
        base = self._colour(_COLOUR[self._state])
        moving = not self._reduced
        pulse = 0.5 + 0.5 * math.sin(self._phase * 0.9 * math.pi) if moving else 0.5

        state = self._state
        if state == "listening":
            ring = radius * (0.80 + 0.18 * (self._level if moving else 0.4))
        elif state == "speaking":
            wobble = math.sin(self._phase * 6.0) * 0.04 if moving else 0.0
            ring = radius * (0.84 + 0.08 * self._level + wobble)
        elif state == "idle" and moving:
            ring = radius * (0.86 + 0.02 * pulse)
        else:
            ring = radius * 0.86

        # halo
        halo = QRadialGradient(cx, cy, radius)
        halo_alpha = 110 if state in ("listening", "speaking") else (70 if state == "idle" else 40)
        centre = QColor(base)
        centre.setAlpha(halo_alpha)
        edge = QColor(base)
        edge.setAlpha(0)
        halo.setColorAt(0.0, centre)
        halo.setColorAt(1.0, edge)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(halo)
        painter.drawEllipse(QPointF(cx, cy), radius, radius)

        # ring (solid for error and offline-type states, thin otherwise)
        width = 4.0 if state in ("error", "offline", "needs_permission", "muted", "mic_silent", "no_mic") else 3.0
        painter.setBrush(Qt.BrushStyle.NoBrush)
        pen = QPen(base, width)
        if state in ("muted", "offline"):
            pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawEllipse(QPointF(cx, cy), ring, ring)

        # thinking: one rotating arc
        if state == "thinking":
            arc = QRectF(cx - ring - 6, cy - ring - 6, (ring + 6) * 2, (ring + 6) * 2)
            painter.setPen(QPen(self._colour("accent"), 4.0, Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap))
            start = int((self._phase * 200.0) % 360) if moving else 40
            painter.drawArc(arc, start * 16, 80 * 16)

        # core disc
        core_r = radius * 0.50
        disc = QColor(self._tokens()["surface"])
        painter.setPen(QPen(base, 2.0))
        painter.setBrush(disc)
        painter.drawEllipse(QPointF(cx, cy), core_r, core_r)

        self._draw_glyph(painter, GLYPH[state], cx, cy, core_r * 0.9, base)

        # keyboard focus: a 2 px ring in the focus colour, outside everything
        if self.hasFocus():
            tokens = self._tokens()
            ringc = QColor(tokens.get("focus_ring") or tokens["accent"])
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(ringc, 3.0))
            painter.drawEllipse(QPointF(cx, cy), radius + 3.0, radius + 3.0)

    def _draw_glyph(self, p: QPainter, kind: str, cx: float, cy: float, s: float,
                    colour: QColor) -> None:
        pen = QPen(colour, 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                   Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        k = s / 2.0
        if kind in ("mic", "mic_off"):
            body = QRectF(cx - 0.28 * k, cy - 0.85 * k, 0.56 * k, 1.1 * k)
            p.drawRoundedRect(body, 0.28 * k, 0.28 * k)
            cup = QRectF(cx - 0.55 * k, cy - 0.5 * k, 1.1 * k, 1.1 * k)
            p.drawArc(cup, 200 * 16, 140 * 16)
            p.drawLine(QPointF(cx, cy + 0.6 * k), QPointF(cx, cy + 0.95 * k))
            p.drawLine(QPointF(cx - 0.3 * k, cy + 0.95 * k), QPointF(cx + 0.3 * k, cy + 0.95 * k))
            if kind == "mic_off":
                p.setPen(QPen(colour, 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(cx - 0.8 * k, cy - 0.8 * k), QPointF(cx + 0.8 * k, cy + 0.9 * k))
        elif kind == "speaker":
            path = QPainterPath()
            path.moveTo(cx - 0.75 * k, cy - 0.3 * k)
            path.lineTo(cx - 0.35 * k, cy - 0.3 * k)
            path.lineTo(cx + 0.05 * k, cy - 0.7 * k)
            path.lineTo(cx + 0.05 * k, cy + 0.7 * k)
            path.lineTo(cx - 0.35 * k, cy + 0.3 * k)
            path.lineTo(cx - 0.75 * k, cy + 0.3 * k)
            path.closeSubpath()
            p.drawPath(path)
            for i, r in enumerate((0.45, 0.8)):
                arc = QRectF(cx + 0.05 * k - r * k * 0.5, cy - r * k, r * k * 1.0 + 0.0, r * k * 2)
                p.drawArc(arc, -40 * 16, 80 * 16)
        elif kind == "dots":
            for i in (-1, 0, 1):
                bounce = (math.sin(self._phase * 5.0 + i) * 0.12 * k) if not self._reduced else 0.0
                p.setBrush(colour)
                p.drawEllipse(QPointF(cx + i * 0.55 * k, cy + bounce), 0.14 * k, 0.14 * k)
        elif kind == "alert":
            p.drawLine(QPointF(cx, cy - 0.7 * k), QPointF(cx, cy + 0.2 * k))
            p.setBrush(colour)
            p.drawEllipse(QPointF(cx, cy + 0.65 * k), 0.07 * k, 0.07 * k)
        elif kind == "wifi_off":
            for r in (0.45, 0.8, 1.15):
                rect = QRectF(cx - r * k, cy + 0.5 * k - r * k, r * k * 2, r * k * 2)
                p.drawArc(rect, 55 * 16, 70 * 16)
            p.setBrush(colour)
            p.drawEllipse(QPointF(cx, cy + 0.5 * k), 0.08 * k, 0.08 * k)
            p.drawLine(QPointF(cx - 0.8 * k, cy - 0.7 * k), QPointF(cx + 0.8 * k, cy + 0.8 * k))
        elif kind == "stop":  # a calm square: everything is paused
            side = 0.9 * k
            p.drawRoundedRect(QRectF(cx - side / 2.0, cy - side / 2.0, side, side), 0.12 * k, 0.12 * k)
        elif kind == "lock":
            body = QRectF(cx - 0.6 * k, cy - 0.05 * k, 1.2 * k, 0.9 * k)
            p.drawRoundedRect(body, 0.15 * k, 0.15 * k)
            shackle = QRectF(cx - 0.38 * k, cy - 0.8 * k, 0.76 * k, 1.0 * k)
            p.drawArc(shackle, 0, 180 * 16)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if a11y.is_activation(event):
            self.click()
            event.accept()
            return
        super().keyPressEvent(event)
