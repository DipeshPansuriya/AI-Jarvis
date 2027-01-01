"""Settings > Talk key: the in-app key, its mode and the optional system-wide key.

A plain view over ``hotkey.HotkeyConfig`` / ``HotkeyStatus``. It never asks
macOS for anything: when the system-wide key lacks permission it says so in
plain words and offers a button that opens the Privacy pane.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from .. import hotkey, i18n
from . import a11y


class MainThreadCall(QObject):
    """Run a callable on the thread this object lives in (the Qt main thread).

    The Quartz tap reports keys on its own thread; ``emit`` from there is queued
    to the main thread by Qt, so the voice code only ever runs where it expects.
    """

    call = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.call.connect(self._run)

    def _run(self, fn) -> None:
        fn()


class HotkeySettingsGroup(QGroupBox):
    changed = Signal(str, object)   # dotted config key, new value
    privacy_requested = Signal(str)  # pane name

    def __init__(self, config: hotkey.HotkeyConfig, status: hotkey.HotkeyStatus,
                 parent=None, language: str | None = None):
        super().__init__(parent)
        self.setObjectName("hotkeyGroup")
        self.language = i18n.normalize(language)
        self._status = status
        self._loading = True
        self._last_key = config.key
        box = QVBoxLayout(self)
        box.setContentsMargins(12, 16, 12, 10)
        box.setSpacing(6)

        self.in_app_box = QCheckBox()
        self.in_app_box.toggled.connect(lambda on: self._emit("hotkey.in_app", bool(on)))
        box.addWidget(self.in_app_box)

        key_row = QHBoxLayout()
        self.key_label = QLabel()
        self.key_edit = QLineEdit()
        self.key_edit.setObjectName("hotkeyKey")
        self.key_edit.editingFinished.connect(self._key_finished)
        key_row.addWidget(self.key_label)
        key_row.addWidget(self.key_edit, 1)
        box.addLayout(key_row)
        self.key_error = QLabel("")
        self.key_error.setObjectName("fieldError")
        self.key_error.setWordWrap(True)
        self.key_error.setVisible(False)
        box.addWidget(self.key_error)

        mode_row = QHBoxLayout()
        self.mode_label = QLabel()
        self.mode_combo = QComboBox()
        self.mode_combo.setObjectName("hotkeyMode")
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        mode_row.addWidget(self.mode_label)
        mode_row.addWidget(self.mode_combo, 1)
        box.addLayout(mode_row)

        self.system_box = QCheckBox()
        self.system_box.toggled.connect(lambda on: self._emit("hotkey.system_wide", bool(on)))
        box.addWidget(self.system_box)
        self.system_note = QLabel()
        self.system_note.setObjectName("muted")
        self.system_note.setWordWrap(True)
        box.addWidget(self.system_note)

        self.status_label = QLabel()
        self.status_label.setObjectName("hotkeyStatus")
        self.status_label.setWordWrap(True)
        box.addWidget(self.status_label)
        self.privacy_button = QPushButton()
        self.privacy_button.setObjectName("hotkeyPrivacy")
        self.privacy_button.clicked.connect(lambda: self.privacy_requested.emit(self._status.pane or "accessibility"))
        box.addWidget(self.privacy_button, 0, Qt.AlignmentFlag.AlignLeft)

        self.set_config(config)
        self.set_status(status)
        self._loading = False

    # -- state in ------------------------------------------------------------

    def _t(self, name: str, **kw) -> str:
        text = i18n.t(name, self.language)
        return text.format(**kw) if kw else text

    def set_language(self, language: str | None) -> None:
        self.language = i18n.normalize(language)
        self._retext()
        self.set_status(self._status)

    def _retext(self) -> None:
        self.setTitle(self._t("hotkey.title").upper())
        self.in_app_box.setText(self._t("hotkey.in_app"))
        self.key_label.setText(self._t("hotkey.key"))
        self.key_edit.setPlaceholderText(self._t("hotkey.key_hint"))
        self.mode_label.setText(self._t("hotkey.mode"))
        current = self.mode_combo.currentData() or hotkey.DEFAULT_MODE
        self._loading, was = True, self._loading
        self.mode_combo.clear()
        for mode in hotkey.MODES:
            self.mode_combo.addItem(self._t(f"hotkey.mode_{mode}"), mode)
        self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData(current)))
        self._loading = was
        self.system_box.setText(self._t("hotkey.system"))
        self.system_note.setText(self._t("hotkey.system_note"))
        self.privacy_button.setText(self._t("hotkey.privacy"))
        a11y.describe(self.in_app_box, self._t("hotkey.name.in_app"))
        a11y.describe(self.key_edit, self._t("hotkey.name.key"), self._t("hotkey.key_hint"))
        a11y.describe(self.mode_combo, self._t("hotkey.name.mode"))
        a11y.describe(self.system_box, self._t("hotkey.name.system"), self._t("hotkey.system_note"))
        a11y.describe(self.privacy_button, self._t("hotkey.privacy"))

    def set_config(self, config: hotkey.HotkeyConfig) -> None:
        was, self._loading = self._loading, True
        self._retext()
        self.in_app_box.setChecked(config.in_app)
        self.key_edit.setText(config.key)
        self._last_key = config.key
        self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData(config.mode)))
        self.system_box.setChecked(config.system_wide)
        self._loading = was

    def set_status(self, status: hotkey.HotkeyStatus) -> None:
        self._status = status
        if status.state == "error" and status.message:
            text = f"{self._t('hotkey.status.error')} {status.message}"
        else:
            text = self._t(f"hotkey.status.{status.state}", key=self.key_edit.text() or hotkey.DEFAULT_KEY)
        self.status_label.setText(text)
        self.status_label.setProperty("state", status.state)
        # Only the permission case needs the button; no dead controls otherwise.
        self.privacy_button.setVisible(status.needs_permission)
        a11y.describe(self.status_label, text, focus=False)

    # -- state out -----------------------------------------------------------

    def _emit(self, key: str, value) -> None:
        if not self._loading:
            self.changed.emit(key, value)

    def _mode_changed(self, _index: int) -> None:
        self._emit("hotkey.mode", self.mode_combo.currentData())

    def _key_finished(self) -> None:
        if self._loading:
            return
        text = self.key_edit.text().strip()
        try:
            clean = hotkey.parse_key(text).text
        except ValueError as exc:
            # Put the last good key back so the box never looks saved when it is not,
            # and tell a screen reader what went wrong.
            message = self._t("hotkey.bad_key", reason=str(exc))
            self.key_edit.setText(self._last_key)
            self.key_error.setText(message)
            self.key_error.setVisible(True)
            a11y.describe(self.key_error, self._t("hotkey.name.error"), message, focus=False)
            self._announce(self.key_error)
            return
        self.key_error.setVisible(False)
        self.key_error.setAccessibleName("")
        self.key_error.setAccessibleDescription("")
        self.key_edit.setText(clean)
        self._last_key = clean
        self.changed.emit("hotkey.key", clean)

    @staticmethod
    def _announce(widget) -> None:
        """Ask assistive tech to read the error out (a plain alert event; harmless without one)."""
        try:
            from PySide6.QtGui import QAccessible, QAccessibleEvent

            QAccessible.updateAccessibility(QAccessibleEvent(widget, QAccessible.Event.Alert))
        except Exception:  # noqa: BLE001 - announcing is best effort
            pass
