"""Settings > "What I learned about you": see, approve, edit, pin, delete, export, forget (row 2400, lane K4).

Two plain lines at the top say the honest thing: the AI model itself is NOT retrained; Jarvis remembers short
facts and keeps your thumbs as its own checks; nothing leaves this Mac. The logic is in ``learning.LearningService``
(tested without Qt); this is the view. Dialogs are injectable so tests never open a window.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from .. import i18n
from .. import learning
from . import a11y
from .memory_store import UNLINKED

log = logging.getLogger(__name__)

ID_ROLE = Qt.ItemDataRole.UserRole


class QtDialogs:
    """The real dialogs. Tests pass their own object with the same three methods."""

    def ask_text(self, parent, title: str, label: str, initial: str) -> str | None:
        text, ok = QInputDialog.getText(parent, title, label, text=initial)
        return text if ok else None

    def confirm(self, parent, title: str, body: str) -> bool:
        return QMessageBox.question(parent, title, body) == QMessageBox.StandardButton.Yes

    def save_path(self, parent, title: str) -> str | None:
        path, _ = QFileDialog.getSaveFileName(parent, title, str(Path.home() / "jarvis-facts.json"), "JSON (*.json)")
        return path or None


class LearnedPanel(QFrame):
    def __init__(self, service_provider: Callable[[], learning.LearningService | None],
                 mode_provider: Callable[[], str] = lambda: "review", language: str | None = None,
                 dialogs=None, lazy: bool = False, parent=None):
        super().__init__(parent)
        self._loaded = False
        self._lazy = lazy  # lazy: open the memory files only when first shown (no disk work at window build)
        self._provider = service_provider
        self._mode = mode_provider
        self._dialogs = dialogs or QtDialogs()
        self.language = i18n.normalize(language)
        self._service: learning.LearningService | None = None
        self._tried = False  # the provider is asked once per refresh while there is no service
        self._status_key, self._status_kw = "", {}
        self.setObjectName("learnedPanel")

        box = QVBoxLayout(self)
        box.setContentsMargins(4, 8, 4, 8)
        box.setSpacing(8)
        self.title = QLabel()
        self.title.setObjectName("sectionTitle")
        box.addWidget(self.title)
        self.explain = QLabel()
        self.explain.setWordWrap(True)
        box.addWidget(self.explain)
        self.mode_label = QLabel()
        self.mode_label.setObjectName("muted")
        self.mode_label.setWordWrap(True)
        box.addWidget(self.mode_label)
        self.list = QListWidget()
        self.list.setMinimumHeight(140)
        self.list.currentItemChanged.connect(lambda *_: self._sync_buttons())
        box.addWidget(self.list)
        self.detail = QLabel()
        self.detail.setObjectName("muted")
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        box.addWidget(self.detail)

        row = QHBoxLayout()
        self.approve_button = self._button(row, self.approve)
        self.reject_button = self._button(row, self.reject)
        self.edit_button = self._button(row, self.edit)
        self.pin_button = self._button(row, self.toggle_pin)
        self.delete_button = self._button(row, self.delete)
        box.addLayout(row)
        row2 = QHBoxLayout()
        self.export_button = self._button(row2, self.export)
        self.forget_button = self._button(row2, self.forget_everything)
        self.refresh_button = self._button(row2, self.refresh)
        box.addLayout(row2)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        box.addWidget(self.status)
        self._static_texts()
        if not lazy:
            self.refresh()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override; must never raise
        try:
            if not self._loaded:
                self.refresh()
        except Exception:  # noqa: BLE001
            log.exception("learned panel: first refresh failed")
        super().showEvent(event)

    def _button(self, layout, slot) -> QPushButton:
        button = QPushButton()
        button.clicked.connect(lambda: slot())
        layout.addWidget(button)
        return button

    # -- text ----------------------------------------------------------------------------------------------------

    def _t(self, key: str, **kw) -> str:
        text = i18n.t(key, self.language)
        return text.format(**kw) if kw else text

    def set_language(self, language: str | None) -> None:
        self.language = i18n.normalize(language)
        self._static_texts()
        if self._loaded or not self._lazy:
            self.refresh()

    def _say(self, key: str = "", **kw) -> None:
        self._status_key, self._status_kw = key, kw
        self.status.setText(self._t(key, **kw) if key else "")

    # -- data ----------------------------------------------------------------------------------------------------

    def _static_texts(self) -> None:
        """Texts and accessible names that need no data (so a lazy panel is never unnamed)."""
        self.title.setText(self._t("learned.title"))
        self.explain.setText(self._t("learned.explain1") + "\n" + self._t("learned.explain2"))
        for button, key in ((self.approve_button, "learned.approve"), (self.reject_button, "learned.reject"),
                            (self.edit_button, "learned.edit"), (self.delete_button, "learned.delete"),
                            (self.export_button, "learned.export"), (self.forget_button, "learned.forget"),
                            (self.refresh_button, "learned.refresh"), (self.pin_button, "learned.pin")):
            button.setText(self._t(key))
            a11y.describe(button, self._t(key))
        a11y.describe(self.list, self._t("learned.list.name"))
        a11y.describe(self.explain, self._t("learned.title"), self.explain.text())
        a11y.describe(self.status, self._t("learned.name"))
        self.setAccessibleName(self._t("learned.name"))

    def service(self) -> learning.LearningService | None:
        if self._service is None and not self._tried:
            self._tried = True
            try:
                self._service = self._provider()
            except Exception as exc:  # noqa: BLE001 - the settings page must never crash
                log.warning("learned: could not open memory: %s: %s", type(exc).__name__, exc)
        return self._service

    def _selected_id(self) -> int | None:
        item = self.list.currentItem()
        return int(item.data(ID_ROLE)) if item is not None else None

    def _selected(self):
        fid = self._selected_id()
        svc = self.service()
        return svc.store.get(fid) if (svc is not None and fid is not None) else None

    def _label(self, fact) -> str:
        status = self._t("learned.status_proposed" if fact.status == "proposed" else "learned.status_approved")
        tags = []
        if fact.pinned:
            tags.append(self._t("learned.tag_pinned"))
        if fact.sensitive:
            tags.append(self._t("learned.tag_private"))
        tag_text = f" ({', '.join(tags)})" if tags else ""
        return f"[{status}] {fact.text}{tag_text}"

    def refresh(self) -> None:
        self._loaded = True
        if self._service is None:
            self._tried = False
        keep = self._selected_id()
        self.title.setText(self._t("learned.title"))
        mode = self._mode()
        self.mode_label.setText(self._t({"off": "learned.mode_off", "auto": "learned.mode_auto"}.get(mode, "learned.mode_review")))
        self.list.clear()
        svc = self.service()
        facts = []
        if svc is not None:
            try:
                facts = svc.list()
            except Exception as exc:  # noqa: BLE001
                log.warning("learned: could not read facts: %s: %s", type(exc).__name__, exc)
        facts.sort(key=lambda f: (f.status != "proposed", not f.pinned, -f.id))
        for fact in facts:
            item = QListWidgetItem(self._label(fact))
            item.setData(ID_ROLE, fact.id)
            self.list.addItem(item)
            if fact.id == keep:
                self.list.setCurrentItem(item)
        if svc is None:
            self._say("learned.unavailable")
        elif not facts and not self._status_key:
            self.detail.setText(self._t("learned.empty"))
        self._static_texts()
        a11y.describe(self.status, self.status.text())
        if self._status_key:
            self._say(self._status_key, **self._status_kw)
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        fact = self._selected()
        has = fact is not None
        self.approve_button.setEnabled(has and fact.status == "proposed")
        self.reject_button.setEnabled(has)
        self.edit_button.setEnabled(has)
        self.delete_button.setEnabled(has)
        self.pin_button.setEnabled(has and fact.status == "approved")
        self.pin_button.setText(self._t("learned.unpin" if has and fact.pinned else "learned.pin"))
        a11y.describe(self.pin_button, self.pin_button.text())
        self.forget_button.setEnabled(self.service() is not None)
        self.export_button.setEnabled(self.service() is not None)
        if fact is None:
            if self.list.count():
                self.detail.setText("")
            return
        lines = []
        if fact.source_turn:
            lines.append(self._t("learned.detail_source", turn=fact.source_turn))
        lines.append(self._t("learned.detail_sure", pct=int(round(fact.confidence * 100))))
        if fact.expires_at:
            lines.append(self._t("learned.detail_expires", date=self._date(fact.expires_at)))
        if fact.supersedes:
            lines.append(self._t("learned.detail_replaces"))
        self.detail.setText(" ".join(lines))

    @staticmethod
    def _date(iso: str) -> str:
        try:
            return datetime.fromisoformat(iso).strftime("%d %b %Y")
        except ValueError:
            return iso

    # -- actions ---------------------------------------------------------------------------------------------------

    def _do(self, action: Callable[[learning.LearningService, int], object]) -> bool:
        svc, fid = self.service(), self._selected_id()
        if svc is None or fid is None:
            return False
        try:
            action(svc, fid)
        except learning.LearningError as exc:
            self._say("learned.error", detail=str(exc))
            self.refresh()
            return False
        except Exception as exc:  # noqa: BLE001 - shown plainly and logged
            log.warning("learned: action failed: %s: %s", type(exc).__name__, exc)
            self._say("learned.error", detail="")
            self.refresh()
            return False
        self._say()
        self.refresh()
        return True

    def approve(self) -> None:
        self._do(lambda s, i: s.approve(i))

    def reject(self) -> None:
        self._do(lambda s, i: s.reject(i))

    def delete(self) -> None:
        if self._do(lambda s, i: s.delete(i)) and self.service().unlinked:
            self.status.setText(UNLINKED)  # the same note the Memory page shows
            a11y.describe(self.status, UNLINKED)

    def toggle_pin(self) -> None:
        fact = self._selected()
        if fact is not None:
            self._do(lambda s, i: s.pin(i, not fact.pinned))

    def edit(self) -> None:
        fact = self._selected()
        if fact is None:
            return
        text = self._dialogs.ask_text(self, self._t("learned.edit_title"), self._t("learned.edit_label"), fact.text)
        if text is not None and text.strip() != fact.text:
            self._do(lambda s, i: s.edit(i, text))

    def export(self) -> None:
        svc = self.service()
        if svc is None:
            return
        path = self._dialogs.save_path(self, self._t("learned.export"))
        if not path:
            return
        try:
            count = svc.export(path)
        except Exception as exc:  # noqa: BLE001
            log.warning("learned: export failed: %s: %s", type(exc).__name__, exc)
            self._say("learned.error", detail="")
            self.refresh()
            return
        self._say("learned.exported", count=count, path=path)
        self.refresh()

    def forget_everything(self) -> None:
        svc = self.service()
        if svc is None:
            return
        if not self._dialogs.confirm(self, self._t("learned.forget_title"), self._t("learned.forget_body")):
            return
        try:
            svc.forget_everything()
        except Exception as exc:  # noqa: BLE001
            log.warning("learned: forget failed: %s: %s", type(exc).__name__, exc)
            self._say("learned.error", detail="")
        else:
            self._say()
        self.refresh()
