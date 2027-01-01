"""Home: a mic orb you can click, one state line, one hint and Stop.

The chat sits beside it (the window mounts the chat dock). The system dashboard
(``hud_command``) is unchanged and belongs to Advanced users: until the window
registers it as its own page (``panels["hud-dashboard"]``), Home opens it from a
small link that only shows with Advanced on.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QLabel, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from . import a11y
from .hud import HudOrb, hud_qss, page_theme, paint_backdrop, paint_theme_of, qss_colour
from .voice_activity import BUSY_STATES, STATE_TEXT, activity

DASHBOARD_KEY = "hud-dashboard"
#: Flags such as a failed turn are set without any signal; a visible page re-reads them.
SYNC_MS = 500


def _home_qss(theme: str) -> str:
    c = lambda role: qss_colour(role, theme)  # noqa: E731
    return f"""
    QLabel#homeState {{ color: {c('text_hi')}; font-size: 24px; font-weight: 700; }}
    QLabel#homeHint {{ color: {c('dim')}; font-size: 15px; }}
    QPushButton#homeStop {{
        color: {c('text_hi')}; border: 2px solid {c('amber')}; border-radius: 22px;
        padding: 10px 34px; font-size: 16px; font-weight: 700; background: transparent;
    }}
    QPushButton#homeStop:focus {{ border-color: {c('cyan')}; }}
    """


class HomePage(QWidget):
    """The first screen an ordinary user sees."""

    def __init__(self, window=None, provider: Callable[[], dict] | None = None):
        super().__init__()
        self.setObjectName("hudPage")
        self.window_ref = window
        self._theme = page_theme(window)
        self._provider = provider
        self._dashboard = None
        self._connected_dock = None
        self._timer = QTimer(self)
        self._timer.setInterval(SYNC_MS)
        self._timer.timeout.connect(self.sync_state)
        self._build()
        self.apply_theme()
        self.sync_state()
        if window is not None:
            window.hud_page = self

    # -- layout ------------------------------------------------------------

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget(self)
        outer.addWidget(self.stack)

        home = QWidget()
        layout = QVBoxLayout(home)
        layout.setContentsMargins(24, 16, 24, 16)
        layout.setSpacing(12)
        layout.addStretch(1)
        self.orb = HudOrb(340)
        self.orb.set_clickable(self.talk)
        self.orb.set_reduced_motion(bool(getattr(self.window_ref, "_reduce_motion", False)))
        layout.addWidget(self.orb, 6, Qt.AlignmentFlag.AlignHCenter)
        self.state_label = QLabel()
        self.state_label.setObjectName("homeState")
        self.hint_label = QLabel()
        self.hint_label.setObjectName("homeHint")
        for label in (self.state_label, self.hint_label):
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setWordWrap(True)
            layout.addWidget(label)
        self.stop_button = QPushButton("Stop (Esc)")
        self.stop_button.setObjectName("homeStop")
        self.stop_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_button.clicked.connect(lambda *_: self.stop())
        a11y.describe(self.stop_button, "Stop (Esc)", "Stops listening, thinking or speaking.")
        policy = self.stop_button.sizePolicy()
        policy.setRetainSizeWhenHidden(True)  # the orb must not jump when Stop appears
        self.stop_button.setSizePolicy(policy)
        layout.addWidget(self.stop_button, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(1)
        self.dashboard_button = QPushButton("System dashboard")
        self.dashboard_button.setObjectName("ghost")
        self.dashboard_button.clicked.connect(lambda *_: self.show_dashboard())
        layout.addWidget(self.dashboard_button, 0, Qt.AlignmentFlag.AlignRight)
        self.stack.addWidget(home)

    # -- dashboard (Advanced) ---------------------------------------------

    def dashboard(self):
        """The system dashboard, built the first time someone needs it."""
        if self._dashboard is None:
            from .hud_command import build_dashboard_page

            self._dashboard = build_dashboard_page(self.window_ref, provider=self._provider)
            holder = QWidget()
            layout = QVBoxLayout(holder)
            layout.setContentsMargins(0, 0, 0, 0)
            self.back_button = QPushButton("Back to Home")
            self.back_button.setObjectName("ghost")
            self.back_button.clicked.connect(lambda *_: self.stack.setCurrentIndex(0))
            layout.addWidget(self.back_button, 0, Qt.AlignmentFlag.AlignLeft)
            layout.addWidget(self._dashboard, 1)
            self.stack.addWidget(holder)
        return self._dashboard

    def show_dashboard(self) -> None:
        self.dashboard()
        self.stack.setCurrentIndex(1)

    def set_provider(self, provider: Callable[[], dict] | None) -> None:
        self._provider = provider
        if self._dashboard is not None:
            self._dashboard.set_provider(provider)

    # -- state -------------------------------------------------------------

    def sync_state(self) -> None:
        """Paint what is really happening."""
        state = activity(self.window_ref)
        line, hint = STATE_TEXT[state]
        if state == "error" and getattr(self.window_ref, "_problem", None):
            line = hint = ""  # the notice above already says it, with a button
        self.state_label.setText(line)
        self.hint_label.setText(hint)
        self.stop_button.setVisible(state in BUSY_STATES)
        advanced = bool(getattr(self.window_ref, "_advanced", False))
        registered = DASHBOARD_KEY in getattr(self.window_ref, "panels", {})
        self.dashboard_button.setVisible(advanced and not registered)
        if not advanced and self.stack.currentIndex() != 0:
            self.stack.setCurrentIndex(0)

    def _follow_dock(self) -> None:
        """The dock is mounted after this page is built, so connect on first use."""
        dock = getattr(self.window_ref, "chat_dock", None)
        signal = getattr(dock, "state_changed", None)
        if signal is not None and dock is not self._connected_dock:
            signal.connect(self.sync_state)
            self._connected_dock = dock

    def talk(self) -> None:
        """The orb: the window's one talk, send and barge-in entry point."""
        click = getattr(self.window_ref, "_on_voice_click", None)
        if callable(click):
            click()
        self.sync_state()

    def stop(self) -> None:
        dock = getattr(self.window_ref, "chat_dock", None)
        if dock is not None:
            dock.stop_current()
        else:
            stop_voice = getattr(self.window_ref, "_stop_voice", None)
            if callable(stop_voice):
                stop_voice()
        self.sync_state()
        if self.stop_button.isVisible():
            self.hint_label.setText("Stopping…")

    # -- window hooks ------------------------------------------------------

    def refresh(self) -> None:
        self._follow_dock()
        self.sync_state()
        if self._dashboard is not None and self._dashboard.isVisible():
            self._dashboard.refresh()

    def set_reduced_motion(self, on: bool) -> None:
        self.orb.set_reduced_motion(on)
        if self._dashboard is not None:
            self._dashboard.set_reduced_motion(on)

    def apply_theme(self, theme: str | None = None) -> None:
        self._theme = page_theme(self.window_ref, theme)
        self.setStyleSheet(hud_qss(self._theme) + _home_qss(self._theme))
        if self._dashboard is not None:
            self._dashboard.apply_theme(self._theme)
        self.update()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        if page_theme(self.window_ref) != self._theme:
            self.apply_theme()
        self._follow_dock()
        self.sync_state()
        self._timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._timer.stop()
        super().hideEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        paint_backdrop(painter, QRectF(self.rect()), paint_theme_of(self))
        painter.end()
