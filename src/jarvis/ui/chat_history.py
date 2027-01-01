"""Saved conversations on the Chat page: search, open, rename, delete, new.

A thin view over `conversations.ConversationStore` (Lane C2). Closed by
default: the Talk screen stays one orb; "History" opens this panel.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from .. import i18n
from . import a11y

log = logging.getLogger(__name__)
TITLE_ROLE = Qt.ItemDataRole.UserRole + 1


class HistoryPanel(QFrame):
    opened = Signal(int)          # open this conversation
    new_requested = Signal()      # start a fresh chat
    changed = Signal()            # something was renamed or deleted
    deleted = Signal(int)

    def __init__(self, store, parent=None, language: str | None = None):
        super().__init__(parent)
        self.store = store
        self.language = i18n.normalize(language)
        self._logged: set[str] = set()
        self.setObjectName("card")
        box = QVBoxLayout(self)
        box.setContentsMargins(10, 8, 10, 8)
        box.setSpacing(6)

        top = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setObjectName("search")
        self.search.textChanged.connect(lambda _t: self.reload())
        top.addWidget(self.search, 1)
        self.new_button = QPushButton()
        self.new_button.setObjectName("accent")
        self.new_button.clicked.connect(self.new_requested.emit)
        top.addWidget(self.new_button)
        box.addLayout(top)

        self.list = QListWidget()
        self.list.setObjectName("historyList")
        self.list.setMaximumHeight(160)
        self.list.itemActivated.connect(lambda _i: self.open_selected())
        self.list.itemDoubleClicked.connect(lambda _i: self.open_selected())
        box.addWidget(self.list)

        row = QHBoxLayout()
        self.open_button = QPushButton()
        self.rename_button = QPushButton()
        self.delete_button = QPushButton()
        for button, slot in ((self.open_button, self.open_selected),
                             (self.rename_button, self.rename_selected),
                             (self.delete_button, self.delete_selected)):
            button.clicked.connect(slot)
            row.addWidget(button)
        row.addStretch(1)
        box.addLayout(row)
        self.set_language(self.language)

    def _t(self, key: str, **kw) -> str:
        text = i18n.t(key, self.language)
        return text.format(**kw) if kw else text

    def fill_page(self) -> None:
        """On its own page the list takes all the height (Chat keeps it short)."""
        self.list.setMaximumHeight(16777215)  # Qt's "no limit"
        self.layout().setStretchFactor(self.list, 1)

    def set_language(self, language: str | None) -> None:
        """Apply (or change) the UI language to every label, then reload the list."""
        self.language = i18n.normalize(language)
        self.search.setPlaceholderText(self._t("history.search"))
        self.new_button.setText(self._t("history.new"))
        self.open_button.setText(self._t("history.open"))
        self.rename_button.setText(self._t("history.rename"))
        self.delete_button.setText(self._t("history.delete"))
        a11y.describe(self.list, self._t("history.list"), self._t("history.list_desc"))
        a11y.describe(self.search, self._t("history.search"), self._t("history.search_desc"))
        for button in (self.new_button, self.open_button, self.rename_button, self.delete_button):
            button.setAccessibleName(button.text())
        self.reload()

    # -- data ---------------------------------------------------------------

    def reload(self) -> None:
        query = self.search.text().strip()
        keep = self.selected_id()
        try:
            rows = self.store.search(query) if query else self.store.list()
        except Exception as exc:  # noqa: BLE001 - a broken history file must not break Chat
            rows = []
            key = f"{type(exc).__name__}: {exc}"
            if key not in self._logged:  # once per distinct error
                self._logged.add(key)
                log.warning("history could not be read: %s", key)
        self.list.clear()
        for item in rows:
            entry = QListWidgetItem(f"{item.title}  ·  {self._t('history.messages', count=item.message_count)}")
            entry.setData(Qt.ItemDataRole.UserRole, item.id)
            entry.setData(TITLE_ROLE, item.title)
            entry.setToolTip(item.preview or "")
            self.list.addItem(entry)
            if item.id == keep:
                self.list.setCurrentItem(entry)

    def selected_id(self) -> int | None:
        entry = self.list.currentItem()
        return None if entry is None else int(entry.data(Qt.ItemDataRole.UserRole))

    def selected_title(self) -> str:
        entry = self.list.currentItem()
        return "" if entry is None else str(entry.data(TITLE_ROLE) or "")

    # -- actions (dialogs are methods so tests can replace them) --------------

    def ask_title(self, current: str) -> str | None:
        text, ok = QInputDialog.getText(
            self, self._t("history.rename_title"), self._t("history.rename_label"), text=current
        )
        return text.strip() if ok and text.strip() else None

    def confirm_delete(self, title: str) -> bool:
        answer = QMessageBox.question(
            self, self._t("history.delete_title"), self._t("history.delete_confirm", title=title),
        )
        return answer == QMessageBox.StandardButton.Yes

    def open_selected(self) -> None:
        cid = self.selected_id()
        if cid is not None:
            self.opened.emit(cid)

    def rename_selected(self) -> None:
        cid = self.selected_id()
        if cid is None:
            return
        title = self.ask_title(self.selected_title())
        if title:
            self.store.rename(cid, title)
            self.reload()
            self.changed.emit()

    def delete_selected(self) -> None:
        cid = self.selected_id()
        if cid is None or not self.confirm_delete(self.selected_title()):
            return
        self.store.delete(cid)
        self.reload()
        self.deleted.emit(cid)
        self.changed.emit()
