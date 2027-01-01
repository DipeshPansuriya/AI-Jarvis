"""Menu-bar tray surface and the single-instance guard (P3-02 / C-OJ-06).

Two pieces, both Qt-only and both safe to import without a window server:

  * :class:`TrayController` - a ``QSystemTrayIcon`` with four actions: mute
    replies, the current voice state, Stop, and Quit. A click (or a second
    launch) brings the window back. Tests inject a fake tray object, so the
    suite never needs a real menu bar.
  * :class:`SingleInstance` - one desktop process per user and config. The
    first launch owns a ``QLockFile`` and listens on a ``QLocalServer``; a
    second launch pings "focus" and exits 0, and the first window raises
    itself.

Deliberately absent: no launch-at-login item, no plist, no ``launchctl``
call. That is plan item D-16 and needs the owner's yes; the
scheduler service remains the only login hook.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path

from PySide6.QtCore import QLockFile, QObject, QRectF, QStandardPaths, Qt, Signal
from PySide6.QtGui import QAction, QColor, QGuiApplication, QIcon, QPainter, QPainterPath, QPixmap
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

# States the tray mirrors; the window's voice machine is the source of truth.
_TRAY_STATES = ("idle", "listening", "thinking", "speaking")


def tray_icon(size: int = 22) -> QIcon:
    """A ring + dot mark, drawn as a macOS template (mask) image.

    No bundled asset and no theme lookup: a mask icon is recoloured by the
    menu bar for light and dark, which a coloured pixmap cannot do.
    """
    scale = 2
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(float(scale))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(0, 0, 0))
    painter.drawEllipse(QRectF(2.0, 2.0, size - 4.0, size - 4.0))
    hole = QPainterPath()
    hole.addEllipse(QRectF(6.0, 6.0, size - 12.0, size - 12.0))
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
    painter.drawPath(hole)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
    painter.setBrush(QColor(0, 0, 0))
    painter.drawEllipse(QRectF(size / 2 - 2.0, size / 2 - 2.0, 4.0, 4.0))
    painter.end()
    icon = QIcon(pixmap)
    try:
        icon.setIsMask(True)  # macOS: template image, follows the menu bar tint
    except Exception:  # noqa: BLE001 - a non-macOS Qt simply keeps the pixmap
        pass
    return icon


class TrayController(QObject):
    """Owns the tray icon and its menu.

    ``window`` must provide ``is_muted()``, ``set_replies_muted(bool)``,
    ``stop_from_tray()``, ``show_from_tray()`` and ``quit_from_tray()``.
    ``tray`` is the test seam: any object with ``show``/``hide``/
    ``setToolTip``/``setContextMenu``/``setIcon`` and an ``activated``
    signal works, and no ``QSystemTrayIcon`` is ever built for it.
    """

    def __init__(self, window, *, tray=None, parent=None):
        super().__init__(parent)
        self.window = window
        self._tray = tray if tray is not None else QSystemTrayIcon(parent=self)
        self._menu = QMenu()
        self._menu.setObjectName("trayMenu")

        self._show = self._add("tray.show", "Show AI-OS", self._on_show)
        self._menu.addSeparator()
        self._mute = self._add("tray.mute", "Mute replies", self._on_mute, checkable=True)
        self._state = self._add("tray.state", "Status: Idle", None)
        self._state.setEnabled(False)
        self._stop = self._add("tray.stop", "Stop", self._on_stop)
        self._menu.addSeparator()
        self._quit = self._add("tray.quit", "Quit AI-OS", self._on_quit)

        self._tray.setContextMenu(self._menu)
        self._tray.setIcon(tray_icon())
        self._tray.setToolTip("AI-OS")
        activated = getattr(self._tray, "activated", None)
        if activated is not None:
            activated.connect(self._on_activated)
        self.set_muted(bool(getattr(window, "is_muted", lambda: False)()))
        self.set_state("idle")
        self._tray.show()

    # -- public surface ---------------------------------------------------

    @property
    def menu(self) -> QMenu:
        return self._menu

    @property
    def action(self) -> dict[str, QAction]:
        """The actions by objectName (tests and accessibility checks)."""
        return {
            "show": self._show,
            "mute": self._mute,
            "state": self._state,
            "stop": self._stop,
            "quit": self._quit,
        }

    def set_muted(self, muted: bool) -> None:
        """Reflect the window's mute flag (checked = replies are silent)."""
        muted = bool(muted)
        self._mute.setChecked(muted)
        self._mute.setText("Unmute replies" if muted else "Mute replies")

    def set_state(self, state: str, detail: str = "") -> None:
        """Mirror the voice state: text row, Stop availability, tooltip."""
        state = state if state in _TRAY_STATES else "idle"
        label = state.capitalize()
        self._state.setText(f"Status: {label}")
        self._state.setToolTip(detail or "")
        self._stop.setEnabled(state != "idle")
        tip = f"AI-OS: {label}"
        if detail:
            tip = f"{tip} - {detail}"
        self._tray.setToolTip(tip[:120])

    def shutdown(self) -> None:
        """Remove the icon at quit (the parented QSystemTrayIcon dies with us)."""
        try:
            self._tray.hide()
        except Exception:  # noqa: BLE001 - teardown must never raise
            pass

    # -- actions ----------------------------------------------------------

    def _add(self, name: str, text: str, slot, *, checkable: bool = False) -> QAction:
        action = QAction(text, self._menu)
        action.setObjectName(name)
        if checkable:
            action.setCheckable(True)
        if slot is not None:
            action.triggered.connect(slot)
        self._menu.addAction(action)
        return action

    def _on_mute(self, checked: bool = False) -> None:
        self.window.set_replies_muted(bool(checked))
        self.set_muted(bool(getattr(self.window, "is_muted", lambda: checked)()))

    def _on_stop(self, _checked: bool = False) -> None:
        self.window.stop_from_tray()

    def _on_show(self, _checked: bool = False) -> None:
        self.window.show_from_tray()

    def _on_quit(self, _checked: bool = False) -> None:
        self.window.quit_from_tray()

    def _on_activated(self, reason=None) -> None:
        # Context click just opens the menu; every other activation restores
        # the window (a left click on macOS is Trigger; MiddleClick is noise).
        try:
            if reason in (
                QSystemTrayIcon.ActivationReason.Context,
                QSystemTrayIcon.ActivationReason.MiddleClick,
            ):
                return
        except Exception:  # noqa: BLE001 - an unknown reason still means "show"
            pass
        self.window.show_from_tray()


def create_tray(window, *, tray=None, enabled: bool = False, parent=None) -> TrayController | None:
    """Build the tray only when it is wanted and the platform can show one.

    Order matters for the tests: an injected ``tray`` always wins (that is the
    offscreen fake), then the ``enabled`` flag (``app.tray`` / ``--tray``,
    default off), then the platform check. Offscreen/minimal runs return
    ``None`` before a ``QSystemTrayIcon`` is ever constructed.
    """
    if tray is None:
        if not enabled:
            return None
        try:
            if QGuiApplication.platformName() in ("offscreen", "minimal"):
                return None
            if not QSystemTrayIcon.isSystemTrayAvailable():
                return None
        except Exception:  # noqa: BLE001 - no tray is a normal outcome
            return None
    return TrayController(window, tray=tray, parent=parent)


# ---------------------------------------------------------------------------
# single instance
# ---------------------------------------------------------------------------


def instance_key(config_path: str | os.PathLike[str]) -> str:
    """Stable, short key for one config path (one app per config per user)."""
    resolved = str(Path(config_path).expanduser().resolve())
    return hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:12]


def runtime_dir() -> Path:
    """Where the lock and socket live: $JARVIS_RUNTIME_DIR or the temp dir."""
    env = os.environ.get("JARVIS_RUNTIME_DIR")
    if env:
        return Path(env).expanduser()
    try:
        base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.TempLocation)
    except Exception:  # noqa: BLE001 - older Qt: plain temp dir is fine
        base = ""
    return Path(base or tempfile.gettempdir()) / "ai-os"


def _user_token() -> str:
    try:
        return str(os.getuid())
    except AttributeError:  # Windows
        import getpass

        return re.sub(r"[^A-Za-z0-9_.-]+", "-", getpass.getuser() or "user")


class SingleInstance(QObject):
    """One desktop process per user/config; a second launch focuses the first.

    ``acquire()`` proves ownership with a ``QLockFile`` (a crashed process's
    lock is stale and reclaimed, PID-checked - never a lockout), then listens
    on a ``QLocalServer``. ``wake_existing()`` is the second launch's half:
    connect, write ``focus``, exit. ``focus_requested`` fires in the first
    process when that message arrives.
    """

    focus_requested = Signal()

    def __init__(self, key: str, *, lock_dir: str | os.PathLike[str] | None = None,
                 parent=None):
        super().__init__(parent)
        safe = re.sub(r"[^A-Za-z0-9._-]+", "-", str(key)).strip("-")[:40] or "default"
        self._name = f"ai-os-{safe}-{_user_token()}"
        self._lock_dir = Path(lock_dir).expanduser().absolute() if lock_dir else runtime_dir()
        self.lock_path = self._lock_dir / f"{self._name}.lock"
        self._lock = QLockFile(str(self.lock_path))
        self._server: QLocalServer | None = None
        self._sockets: list[QLocalSocket] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def listening(self) -> bool:
        return self._server is not None and self._server.isListening()

    def acquire(self) -> bool:
        """True when this process is the first one (and is now reachable)."""
        try:
            self._lock_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return False
        if not self._lock.tryLock(0):
            return False
        # We own the lock, so any socket with this name is a crash leftover.
        QLocalServer.removeServer(self._name)
        server = QLocalServer(self)
        options = getattr(QLocalServer.SocketOption, "UserAccessOption", None)
        if options is not None:
            server.setSocketOptions(options)
        if not server.listen(self._name):
            self._lock.unlock()
            return False
        server.newConnection.connect(self._accept)
        self._server = server
        return True

    def wake_existing(self, timeout_ms: int = 1500) -> bool:
        """Ping the first instance; True when it accepted the connection."""
        socket = QLocalSocket(self)
        socket.connectToServer(self._name)
        if not socket.waitForConnected(timeout_ms):
            socket.abort()
            return False
        socket.write(b"focus\n")
        socket.flush()
        # waitForBytesWritten can return False once flush already emptied the
        # buffer, so the connected socket plus a zero-byte queue is the proof.
        socket.waitForBytesWritten(timeout_ms)
        socket.disconnectFromServer()
        if socket.state() != QLocalSocket.LocalSocketState.UnconnectedState:
            socket.abort()
        return True

    def release(self) -> None:
        """Drop the socket and the lock (idempotent; called at quit)."""
        for socket in list(self._sockets):
            try:
                socket.abort()
            except Exception:  # noqa: BLE001 - already gone
                pass
        self._sockets.clear()
        server, self._server = self._server, None
        if server is not None:
            try:
                server.close()
            except Exception:  # noqa: BLE001 - closing twice is fine
                pass
        if self._lock.isLocked():
            self._lock.unlock()

    # -- server side ------------------------------------------------------

    def _accept(self) -> None:
        server = self._server
        if server is None:
            return
        while server.hasPendingConnections():
            socket = server.nextPendingConnection()
            if socket is None:
                continue
            self._sockets.append(socket)
            socket.readyRead.connect(lambda s=socket: self._read(s))
            socket.disconnected.connect(lambda s=socket: self._drop(s))
            if socket.bytesAvailable():
                self._read(socket)

    def _read(self, socket: QLocalSocket) -> None:
        data = bytes(socket.readAll()).lower()
        if b"focus" in data:
            self.focus_requested.emit()

    def _drop(self, socket: QLocalSocket) -> None:
        try:
            self._sockets.remove(socket)
        except ValueError:
            pass  # already dropped
        # The socket is a child of the QLocalServer; it dies with the server
        # in release(). A deleteLater() here leaves a DeferredDelete event for
        # an object the parent may already have destroyed, which crashed Qt at
        # the next sendPostedEvents (segfault in QLocalSocket::~QLocalSocket).
