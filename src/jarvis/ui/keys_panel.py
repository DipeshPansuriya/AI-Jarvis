"""Settings > "Keys and passwords" (row 2397, lane K1): one calm table of every key the app knows.

Each row: name, what it is used for, Set / Not set (words, never colour alone) and where it is stored
(environment, Keychain, project .env). Buttons: Set key (Replace key when one exists), Remove key, Test key.
The value goes in a password field that is cleared the moment you press Set, whatever happens next, and is
never shown again anywhere: not in the table, a tooltip, a message or an error.

Test key makes one real call over the internet, so it stays off until the box "Allow a test over the
internet" is ticked, and it only works on a key that is set. Strings (en + hi_en) live in ``i18n.py``
(``keys.*``, moved there in row 2405).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from .. import i18n, keychain, secret_check, secrets
from . import a11y

log = logging.getLogger(__name__)


def _default_confirm(title: str, text: str) -> bool:
    answer = QMessageBox.question(None, title, text, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                  QMessageBox.StandardButton.No)
    return answer == QMessageBox.StandardButton.Yes


class KeysPanel(QFrame):
    test_done = Signal(str, bool, str)

    def __init__(
        self,
        raw_provider: Callable[[], dict] | None = None,
        language: str | None = None,
        backend=None,
        env_file=None,
        environ=None,
        online_tester: Callable | None = None,
        confirm: Callable[[str], bool] | None = None,
        run_async: bool = True,
        parent=None,
    ):
        super().__init__(parent)
        self.language = i18n.normalize(language)
        self._raw_provider = raw_provider or (lambda: {})
        self._backend = backend
        self._env_file = env_file
        self._environ = environ
        self._online_tester = online_tester
        self._confirm = confirm
        self._run_async = run_async
        self._rows: list[dict] = []
        self.setObjectName("keysPanel")

        box = QVBoxLayout(self)
        box.setContentsMargins(4, 8, 4, 8)
        box.setSpacing(8)
        self.title = QLabel()
        self.title.setObjectName("sectionTitle")
        box.addWidget(self.title)
        self.note = QLabel()
        self.note.setObjectName("muted")
        self.note.setWordWrap(True)
        box.addWidget(self.note)

        self.table = QTableWidget(0, 4)
        self.table.setObjectName("keysTable")
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(170)
        self.table.itemSelectionChanged.connect(self._on_selection)
        box.addWidget(self.table)

        self.hint = QLabel()
        self.hint.setObjectName("muted")
        self.hint.setWordWrap(True)
        self.hint.setTextFormat(Qt.TextFormat.PlainText)
        box.addWidget(self.hint)

        self.entry = QLineEdit()
        self.entry.setEchoMode(QLineEdit.EchoMode.Password)
        self.entry.setClearButtonEnabled(False)
        box.addWidget(self.entry)

        buttons = QHBoxLayout()
        self.set_button = QPushButton()
        self.set_button.clicked.connect(self._on_set)
        self.remove_button = QPushButton()
        self.remove_button.clicked.connect(self._on_remove)
        self.test_button = QPushButton()
        self.test_button.clicked.connect(self._on_test)
        for b in (self.set_button, self.remove_button, self.test_button):
            buttons.addWidget(b)
        buttons.addStretch(1)
        box.addLayout(buttons)

        self.allow_online = QCheckBox()
        self.allow_online.setChecked(False)  # a real call only when a person allows it
        self.allow_online.toggled.connect(lambda _on: self._update_buttons())
        box.addWidget(self.allow_online)

        self.message = QLabel()
        self.message.setObjectName("statusMuted")
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        box.addWidget(self.message)

        self.test_done.connect(self._show_test)
        a11y.tab_chain([self.table, self.entry, self.set_button, self.remove_button, self.test_button, self.allow_online])
        self.refresh()

    # -- text ---------------------------------------------------------------------------------

    def _t(self, key: str, **kw) -> str:
        text = i18n.t(key, self.language)
        return text.format(**kw) if kw else text

    def set_language(self, language: str | None) -> None:
        self.language = i18n.normalize(language)
        self.refresh()

    # -- data ---------------------------------------------------------------------------------

    def _store(self):
        return self._backend if self._backend is not None else keychain.default_backend()

    def _resolver(self) -> dict:
        return {"env": self._environ, "backend": self._store(), "env_file": self._env_file}

    def _env(self):
        import os

        return os.environ if self._environ is None else self._environ

    def _raw(self) -> dict:
        try:
            raw = self._raw_provider()
            return raw if isinstance(raw, dict) else {}
        except Exception as exc:  # noqa: BLE001 - never crash the settings page
            log.warning("keys panel: could not read the config: %s", type(exc).__name__)
            return {}

    def _selected_name(self) -> str:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return ""
        item = self.table.item(rows[0].row(), 0)
        return item.text() if item else ""

    def _row(self, name: str) -> dict | None:
        return next((r for r in self._rows if r["name"] == name), None)

    # -- show ---------------------------------------------------------------------------------

    def refresh(self) -> None:
        keep = self._selected_name()
        try:
            self._rows = secrets.list_rows(self._raw(), **self._resolver())
        except Exception as exc:  # noqa: BLE001
            log.warning("keys panel: could not list keys: %s", type(exc).__name__)
            self._rows = []
        self.title.setText(self._t("keys.title"))
        self.note.setText(self._t("keys.note"))
        self.table.setHorizontalHeaderLabels([self._t(f"keys.col.{c}") for c in ("name", "feature", "status", "source")])
        self.table.setRowCount(len(self._rows))
        for r, row in enumerate(self._rows):
            spec = secrets.REGISTRY.get(row["name"])
            tip = row["purpose"] if spec is None else f"{spec.purpose}. {spec.how_to_create}"
            cells = [row["name"], row["feature"], self._t(f"keys.status.{row['status']}"), self._t(f"keys.source.{row['source']}")]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                item.setToolTip(tip)
                self.table.setItem(r, c, item)
        self.entry.setPlaceholderText(self._t("keys.entry.placeholder"))
        self.remove_button.setText(self._t("keys.button.remove"))
        self.test_button.setText(self._t("keys.button.test"))
        self.allow_online.setText(self._t("keys.allow_online"))
        if keep:
            for r in range(self.table.rowCount()):
                if self.table.item(r, 0).text() == keep:
                    self.table.selectRow(r)
                    break
        self._update_buttons()
        a11y.describe(self.table, self._t("keys.table.name"), self._t("keys.note"))
        a11y.describe(self.entry, self._t("keys.entry.name"), self._t("keys.note"))
        a11y.describe(self.table.horizontalHeader(), self._t("keys.table.name"), focus=False)
        a11y.describe(self.table.verticalHeader(), self._t("keys.table.name"), focus=False)
        a11y.describe(self.set_button, self.set_button.text())
        a11y.describe(self.remove_button, self.remove_button.text())
        a11y.describe(self.test_button, self.test_button.text())
        a11y.describe(self.allow_online, self.allow_online.text())
        a11y.describe(self.message, self._t("keys.title"), focus=False)
        self.setAccessibleName(self._t("keys.name"))

    def _on_selection(self) -> None:
        self._update_buttons()

    def _update_buttons(self) -> None:
        name = self._selected_name()
        row = self._row(name)
        is_set = bool(row and row["status"] == "set")
        self.set_button.setText(self._t("keys.button.replace" if is_set else "keys.button.set"))
        self.set_button.setAccessibleName(self.set_button.text())
        self.remove_button.setEnabled(is_set)
        self.test_button.setEnabled(is_set and self.allow_online.isChecked())
        spec = secrets.REGISTRY.get(name)
        if spec is not None:
            self.hint.setText(self._t("keys.hint", purpose=spec.purpose, how=spec.how_to_create))
        elif row is not None:
            self.hint.setText(row["purpose"])
        else:
            self.hint.setText(self._t("keys.hint.none"))

    def _say(self, text: str) -> None:
        self.message.setText(text)

    # -- actions ------------------------------------------------------------------------------

    def _on_set(self) -> None:
        name = self._selected_name()
        value = self.entry.text()
        self.entry.clear()  # first thing: the typed value never stays in the field, whatever happens next
        try:
            if not name:
                return self._say(self._t("keys.pick"))
            value = value.strip()
            if not value:
                return self._say(self._t("keys.empty"))
            ok, why = secrets.check_shape(name, value)
            if not ok and ("line break" in why or "empty" in why):
                return self._say(self._t("keys.error", name=name, why=why))
            try:
                self._store().add(keychain.KEYCHAIN_SERVICE, name, value)
            except keychain.KeychainError as exc:
                return self._say(self._t("keys.error", name=name, why=secrets.scrub_text(str(exc), value)))
            self.refresh()
            if ok:
                text = self._t("keys.saved", name=name)
            else:
                text = self._t("keys.shape_warn", name=name, feature=secrets.feature_of(name))
            if str(self._env().get(name) or "").strip():
                text += " " + self._t("keys.env_wins", name=name)
            self._say(text)
        finally:
            del value  # drop our reference to the text
        return None

    def _ask(self, text: str) -> bool:
        if self._confirm is not None:
            return bool(self._confirm(text))
        return _default_confirm(self._t("keys.confirm_title"), text)

    def _on_remove(self) -> None:
        name = self._selected_name()
        if not name:
            return self._say(self._t("keys.pick"))
        if not self._ask(self._t("keys.confirm_remove", name=name)):
            return None
        removed = False
        try:
            store = self._store()
            if store.contains(keychain.KEYCHAIN_SERVICE, name):
                store.delete(keychain.KEYCHAIN_SERVICE, name)
                removed = True
            removed = secrets.remove_dotenv(name, self._env_file) or removed
        except (keychain.KeychainError, secrets.SecretError) as exc:
            return self._say(self._t("keys.remove_error", name=name, why=str(exc)))
        self.refresh()
        if str(self._env().get(name) or "").strip():
            self._say(self._t("keys.removed_env_left", name=name))
        else:
            self._say(self._t("keys.removed" if removed else "keys.nothing_to_remove", name=name))
        return None

    def _on_test(self) -> None:
        name = self._selected_name()
        if not name or not self.allow_online.isChecked():
            return
        row = self._row(name)
        if not row or row["status"] != "set":
            return
        raw = self._raw()
        resolver = self._resolver()
        tester = self._online_tester
        self._say(self._t("keys.test_running", name=name))

        def work() -> None:
            try:
                ok, note = secret_check.online_check(name, raw, tester=tester, **resolver)
                found = secrets.get_secret(name, **resolver)
                note = secrets.scrub_text(note, found)
            except Exception as exc:  # noqa: BLE001 - a worker must never raise (lesson L-arjun-011)
                ok, note = False, type(exc).__name__
            self.test_done.emit(name, bool(ok), str(note))

        if self._run_async:
            threading.Thread(target=work, name="keys-test", daemon=True).start()
        else:
            work()

    def _show_test(self, name: str, ok: bool, note: str) -> None:
        self._say(self._t("keys.test_ok" if ok else "keys.test_fail", name=name, message=note))
