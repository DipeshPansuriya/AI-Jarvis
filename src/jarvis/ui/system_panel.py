"""Settings > System access (row 2401, lane K5): one switch per tier, approved folders, allowed Shortcuts,
the last 20 audit entries. Plain words, English and Hinglish, accessible names on every control.

* Tier 4 (arbitrary shell) asks an extra question before it turns on; turning anything off never asks.
* Folders are validated by ``file_ops.validate_folder`` before they are saved (never "/", the home folder,
  ``~/.ssh``, ``~/Library``...). Documents and Desktop are NOT approved unless the person adds them.
* A change is saved to the user override through the Settings store (dotted keys ``system_access.*``), then
  the live ``SystemAccess`` is reloaded, so the CLI and the panel agree at once. Voice tools for files,
  commands and shell are registered when Jarvis starts, so those need a restart (the panel says so).
* ``add_panel(window)`` is the ONE registration desktop_qt.py makes: it also installs the confirm handler
  (the dialog every file/command/lock action waits on) and shares the window's Undo stack.

Pure helpers (``tier_rows``, ``format_audit``) are testable without Qt.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from .. import file_ops, i18n, system_access as sa
from . import a11y

log = logging.getLogger(__name__)

CONFIRM_TIMEOUT_S = 90.0
AUDIT_ROWS = 20


@dataclass(frozen=True)
class TierRow:
    key: str  # config key and widget property
    label: str  # i18n key
    caption: str  # i18n key
    on: bool


def tier_rows(cfg: sa.SystemAccessConfig) -> list[TierRow]:
    return [
        TierRow("read", "sysacc.t0", "sysacc.t0.cap", cfg.read),
        TierRow("reversible", "sysacc.t1", "sysacc.t1.cap", cfg.reversible),
        TierRow("files", "sysacc.t2", "sysacc.t2.cap", cfg.files),
        TierRow("commands", "sysacc.t3", "sysacc.t3.cap", cfg.commands),
        TierRow("shell", "sysacc.t4", "sysacc.t4.cap", cfg.allow_arbitrary_shell),
    ]


_CONFIG_KEY = {"read": "read", "reversible": "reversible", "files": "files", "commands": "commands",
               "shell": "allow_arbitrary_shell"}


_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _audit_field(value, limit: int) -> str:
    """One audit value as a single safe line: control characters become spaces, the rest is capped."""
    text = value if isinstance(value, str) else str(value)
    text = " ".join(_CONTROL_CHARS.sub(" ", text).split())
    return text if len(text) <= limit else text[:limit] + "..."


def format_audit(row: dict) -> str:
    row = row if isinstance(row, dict) else {}
    ts = _audit_field(str(row.get("ts", ""))[11:19], 8) or "--:--:--"
    return (f"{ts}  {_audit_field(row.get('who', '?'), 40)}  tier {_audit_field(row.get('tier', '?'), 8)}  "
            f"{_audit_field(row.get('action', '?'), 40)}  {_audit_field(row.get('phase', '?'), 20)}  "
            f"{_audit_field(row.get('outcome', ''), 20)}  {_audit_field(row.get('detail', ''), 60)}")


def build_dialog(parent, title: str, text: str) -> QMessageBox:
    """A yes/no box that shows the text AS TEXT (a file name like ``<h1>`` can never format the message)."""
    box = QMessageBox(parent)
    box.setWindowTitle(title)
    box.setIcon(QMessageBox.Icon.Question)
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(text)
    run = box.addButton(i18n.t("sysacc.dialog.yes", "en"), QMessageBox.ButtonRole.AcceptRole)
    cancel = box.addButton(i18n.t("sysacc.dialog.no", "en"), QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    box._run_button = run  # noqa: SLF001 - read back after exec()
    return box


def ask_dialog(parent, title: str, text: str) -> bool:
    box = build_dialog(parent, title, text)
    box.exec()
    return box.clickedButton() is getattr(box, "_run_button", None)


def make_confirm(window, ask: Callable[[str, str], bool] | None = None, timeout_s: float = CONFIRM_TIMEOUT_S) -> Callable[[str, str], bool]:
    """The handler every confirmed system action waits on. From a worker thread it asks on the UI thread and
    waits; no answer in ``timeout_s`` (or any error) is a no, and a late answer never shows a dialog."""
    ask = ask or (lambda title, text: ask_dialog(window, title, text))

    def handler(title: str, text: str) -> bool:
        if threading.current_thread() is threading.main_thread():
            try:
                return bool(ask(title, text))
            except Exception:  # noqa: BLE001 - a broken dialog is a no
                return False
        done = threading.Event()
        answer: list[bool] = []
        state = {"abandoned": False}

        def run_on_ui() -> None:
            if state["abandoned"]:
                return
            try:
                answer.append(bool(ask(title, text)))
            except Exception:  # noqa: BLE001
                answer.append(False)
            finally:
                done.set()

        window._ks_call.call.emit(run_on_ui)
        if not done.wait(timeout_s):
            state["abandoned"] = True
            return False
        return bool(answer and answer[0])

    return handler


class SystemAccessPanel(QFrame):
    def __init__(
        self,
        raw_provider: Callable[[], dict],
        saver: Callable[[dict], dict],
        access: sa.SystemAccess,
        language: str | None = None,
        *,
        ask: Callable[[str, str], bool] | None = None,
        pick_folder: Callable[[], str | None] | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._raw = raw_provider
        self._save = saver
        self.access = access
        self.language = i18n.normalize(language)
        self._ask = ask or (lambda title, text: ask_dialog(self, title, text))
        self._pick = pick_folder or self._pick_with_dialog
        self._loading = True
        self.setObjectName("systemAccessPanel")
        box = QVBoxLayout(self)
        box.setContentsMargins(4, 8, 4, 8)
        box.setSpacing(8)
        self.title = QLabel()
        self.title.setObjectName("sectionTitle")
        box.addWidget(self.title)
        self.intro = QLabel()
        self.intro.setObjectName("muted")
        self.intro.setWordWrap(True)
        box.addWidget(self.intro)

        self.boxes: dict[str, QCheckBox] = {}
        self.captions: dict[str, QLabel] = {}
        for row in tier_rows(access.cfg):
            check = QCheckBox()
            check.setProperty("tier", row.key)
            check.toggled.connect(lambda on, key=row.key: self._on_toggle(key, on))
            caption = QLabel()
            caption.setObjectName("muted")
            caption.setWordWrap(True)
            box.addWidget(check)
            box.addWidget(caption)
            self.boxes[row.key] = check
            self.captions[row.key] = caption

        self.folders_title = QLabel()
        self.folders_title.setObjectName("sectionTitle")
        box.addWidget(self.folders_title)
        self.folders_note = QLabel()
        self.folders_note.setObjectName("muted")
        self.folders_note.setWordWrap(True)
        box.addWidget(self.folders_note)
        self.folder_list = QListWidget()
        self.folder_list.setMaximumHeight(90)
        box.addWidget(self.folder_list)
        buttons = QHBoxLayout()
        self.add_button = QPushButton()
        self.add_button.clicked.connect(self._add_folder)
        self.remove_button = QPushButton()
        self.remove_button.clicked.connect(self._remove_folder)
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.remove_button)
        buttons.addStretch(1)
        box.addLayout(buttons)

        self.shortcuts_title = QLabel()
        self.shortcuts_title.setObjectName("sectionTitle")
        box.addWidget(self.shortcuts_title)
        self.shortcut_list = QListWidget()
        self.shortcut_list.setMaximumHeight(80)
        box.addWidget(self.shortcut_list)
        row2 = QHBoxLayout()
        self.shortcut_edit = QLineEdit()
        self.shortcut_add = QPushButton()
        self.shortcut_add.clicked.connect(self._add_shortcut)
        self.shortcut_remove = QPushButton()
        self.shortcut_remove.clicked.connect(self._remove_shortcut)
        row2.addWidget(self.shortcut_edit, 1)
        row2.addWidget(self.shortcut_add)
        row2.addWidget(self.shortcut_remove)
        box.addLayout(row2)
        self.templates_label = QLabel()
        self.templates_label.setObjectName("muted")
        self.templates_label.setWordWrap(True)
        box.addWidget(self.templates_label)

        self.audit_title = QLabel()
        self.audit_title.setObjectName("sectionTitle")
        box.addWidget(self.audit_title)
        self.audit_list = QListWidget()
        self.audit_list.setMinimumHeight(120)
        box.addWidget(self.audit_list)
        foot = QHBoxLayout()
        self.status = QLabel()
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        foot.addWidget(self.status, 1)
        self.refresh_button = QPushButton()
        self.refresh_button.clicked.connect(self.refresh)
        foot.addWidget(self.refresh_button)
        box.addLayout(foot)
        self.refresh()

    # -- text ------------------------------------------------------------------------

    def _t(self, key: str, **kw) -> str:
        text = i18n.t(key, self.language)
        return text.format(**kw) if kw else text

    def set_language(self, language: str | None) -> None:
        self.language = i18n.normalize(language)
        self.refresh()

    # -- show ------------------------------------------------------------------------

    def refresh(self) -> None:
        self._loading = True
        cfg = self.access.cfg
        self.title.setText(self._t("sysacc.title"))
        self.intro.setText(self._t("sysacc.intro"))
        for row in tier_rows(cfg):
            check = self.boxes[row.key]
            check.blockSignals(True)
            check.setChecked(row.on)
            check.blockSignals(False)
            check.setText(self._t(row.label))
            self.captions[row.key].setText(self._t(row.caption))
            a11y.describe(check, self._t(row.label), self._t(row.caption))
        self.folders_title.setText(self._t("sysacc.folders"))
        self.folder_list.clear()
        for folder in cfg.folders:
            self.folder_list.addItem(folder)
        self.folders_note.setText(self._t("sysacc.folders.none" if not cfg.folders else "sysacc.folders.some"))
        self.add_button.setText(self._t("sysacc.add_folder"))
        self.remove_button.setText(self._t("sysacc.remove"))
        self.shortcuts_title.setText(self._t("sysacc.shortcuts"))
        self.shortcut_list.clear()
        for name in cfg.shortcuts:
            self.shortcut_list.addItem(name)
        self.shortcut_edit.setPlaceholderText(self._t("sysacc.shortcut.placeholder"))
        self.shortcut_add.setText(self._t("sysacc.shortcut.add"))
        self.shortcut_remove.setText(self._t("sysacc.remove"))
        names = ", ".join(sorted(cfg.templates))
        self.templates_label.setText(self._t("sysacc.templates", names=names) if names else self._t("sysacc.templates.none"))
        self.audit_title.setText(self._t("sysacc.audit"))
        self.audit_list.clear()
        rows = self.access.audit.tail(AUDIT_ROWS)
        for row in rows:
            self.audit_list.addItem(format_audit(row))
        if not rows:
            self.audit_list.addItem(self._t("sysacc.audit.none"))
        self.refresh_button.setText(self._t("sysacc.refresh"))
        a11y.describe(self.add_button, self._t("sysacc.add_folder"))
        a11y.describe(self.remove_button, self._t("sysacc.remove") + " " + self._t("sysacc.folders"))
        a11y.describe(self.shortcut_add, self._t("sysacc.shortcut.add"))
        a11y.describe(self.shortcut_remove, self._t("sysacc.remove") + " " + self._t("sysacc.shortcuts"))
        a11y.describe(self.refresh_button, self._t("sysacc.refresh"))
        a11y.describe(self.shortcut_edit, self._t("sysacc.shortcut.placeholder"))
        a11y.describe(self.folder_list, self._t("sysacc.folders"))
        a11y.describe(self.shortcut_list, self._t("sysacc.shortcuts"))
        a11y.describe(self.audit_list, self._t("sysacc.audit"))
        self.setAccessibleName(self._t("sysacc.title"))
        self._loading = False

    def _say(self, key: str, **kw) -> None:
        self.status.setText(self._t(key, **kw))

    # -- saving ----------------------------------------------------------------------

    def _persist(self, changes: dict) -> bool:
        try:
            result = self._save(changes)
        except Exception as exc:  # noqa: BLE001 - a save failure is shown, not raised into Qt
            result = {"ok": False, "error": type(exc).__name__}
        if not isinstance(result, dict) or not result.get("ok"):
            why = str((result or {}).get("error") if isinstance(result, dict) else "unknown")[:200]
            self._say("sysacc.save_failed", why=why)
            return False
        try:
            self.access.reload(sa.SystemAccessConfig.from_raw(self._raw()))
        except Exception as exc:  # noqa: BLE001
            log.warning("system access: reload failed: %s", type(exc).__name__)
        self._say("sysacc.saved")
        return True

    def _confirmed(self, title: str, text: str) -> bool:
        """Only a real ``True`` is a yes; a truthy non-bool or a dialog that raises is a no."""
        try:
            return self._ask(title, text) is True
        except Exception as exc:  # noqa: BLE001 - a broken confirm must never approve the action
            log.warning("system access: the confirm dialog failed (%s); treated as no", type(exc).__name__,
                        exc_info=True)
            return False

    def _on_toggle(self, key: str, on: bool) -> None:
        if self._loading:
            return
        if key == "shell" and on and not self._confirmed(self._t("sysacc.t4.warn_title"),
                                                         self._t("sysacc.t4.warn_text")):
            self._revert(key)
            return
        if not self._persist({f"system_access.{_CONFIG_KEY[key]}": bool(on)}):
            self._revert(key)
            return
        self.refresh()
        if on and key in ("files", "commands", "shell"):
            self.status.setText(self._t("sysacc.saved") + " " + self._t("sysacc.restart"))

    def _revert(self, key: str) -> None:
        check = self.boxes[key]
        check.blockSignals(True)
        check.setChecked(not check.isChecked())
        check.blockSignals(False)

    def _pick_with_dialog(self) -> str | None:
        folder = QFileDialog.getExistingDirectory(self, self._t("sysacc.folder.pick"))
        return folder or None

    def _add_folder(self) -> None:
        chosen = self._pick()
        if chosen is None:  # the picker was cancelled
            return
        try:
            real = file_ops.validate_folder(chosen)
        except sa.PolicyError as exc:
            self._say("sysacc.folder.bad", why=str(exc))
            return
        folders = list(self.access.cfg.folders)
        if real in folders:
            self._say("sysacc.saved")
            return
        if self._persist({"system_access.folders": folders + [real]}):
            self.refresh()

    def _remove_folder(self) -> None:
        item = self.folder_list.currentItem()
        if item is None:
            return
        folders = [f for f in self.access.cfg.folders if f != item.text()]
        if self._persist({"system_access.folders": folders}):
            self.refresh()

    def _add_shortcut(self) -> None:
        name = self.shortcut_edit.text()  # validated as typed: a leading/trailing space is refused, not silently trimmed
        if not sa.valid_shortcut_name(name):
            self._say("sysacc.shortcut.bad")
            return
        names = list(self.access.cfg.shortcuts)
        if name not in names:
            names.append(name)
        if self._persist({"system_access.shortcuts": names}):
            self.shortcut_edit.clear()
            self.refresh()

    def _remove_shortcut(self) -> None:
        item = self.shortcut_list.currentItem()
        if item is None:
            return
        names = [n for n in self.access.cfg.shortcuts if n != item.text()]
        if self._persist({"system_access.shortcuts": names}):
            self.refresh()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        try:
            self.refresh()
        except Exception:  # noqa: BLE001 - never let an exception escape a Qt virtual (shiboken would abort)
            log.warning("system access panel refresh failed", exc_info=True)
        super().showEvent(event)


# ---- the one registration desktop_qt.py makes -----------------------------------------------------------------


def add_panel(window) -> SystemAccessPanel:
    """Build the panel, add it to the Settings column, install the confirm dialog and share the Undo stack."""
    shared = sa.get_shared(window.store.merged())
    shared.set_confirm(make_confirm(window))
    try:
        controller = window.desktop_controller()
    except Exception:  # noqa: BLE001
        controller = None
    if controller is not None:
        shared.set_controller(controller)
    panel = SystemAccessPanel(window.store.merged, window.store.save, shared, window.language)
    window.settings_content_layout.addWidget(panel)
    window.system_panel = panel
    return panel


def set_language(window, language: str | None) -> None:
    panel = getattr(window, "system_panel", None)
    if panel is not None:
        panel.set_language(language)
