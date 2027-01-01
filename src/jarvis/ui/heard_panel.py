"""Privacy panel, second part: "What I heard" (row 2426) and the two learning switches.

The last transcripts with language, engine and time; the opt-in correction log (off by default); and the
facts switch (row L3). Everything is read from and written to this computer only. No audio.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from .. import heard, i18n, learning
from . import a11y

SHOWN = 20
FACT_MODES = ("off", "review", "auto")


class HeardPanel(QFrame):
    def __init__(self, raw_provider: Callable[[], dict], save: Callable[[str, object], bool],
                 language: str | None = None, parent=None):
        super().__init__(parent)
        self._raw = raw_provider
        self._save = save
        self.language = i18n.normalize(language)
        self.setObjectName("heardPanel")
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 8, 0, 0)
        box.setSpacing(8)

        self.title = QLabel()
        self.title.setObjectName("sectionTitle")
        box.addWidget(self.title)
        self.list = QListWidget()
        self.list.setMaximumHeight(160)
        box.addWidget(self.list)

        row = QHBoxLayout()
        self.refresh_button = QPushButton()
        self.refresh_button.clicked.connect(self.refresh)
        self.clear_button = QPushButton()
        self.clear_button.clicked.connect(self._clear)
        row.addWidget(self.refresh_button)
        row.addWidget(self.clear_button)
        row.addStretch(1)
        box.addLayout(row)

        self.keep_box = QCheckBox()
        self.keep_box.clicked.connect(self._set_keep)
        box.addWidget(self.keep_box)
        fix = QHBoxLayout()
        self.fix_edit = QLineEdit()
        self.fix_button = QPushButton()
        self.fix_button.clicked.connect(self._save_fix)
        fix.addWidget(self.fix_edit, 1)
        fix.addWidget(self.fix_button)
        box.addLayout(fix)
        self.note = QLabel()
        self.note.setObjectName("muted")
        self.note.setWordWrap(True)
        box.addWidget(self.note)

        facts = QHBoxLayout()
        self.facts_label = QLabel()
        self.facts_combo = QComboBox()
        for mode in FACT_MODES:
            self.facts_combo.addItem(mode, mode)
        self.facts_combo.activated.connect(self._set_facts)
        facts.addWidget(self.facts_label)
        facts.addWidget(self.facts_combo)
        facts.addStretch(1)
        box.addLayout(facts)
        self.refresh()

    def _t(self, key: str) -> str:
        return i18n.t(key, self.language)

    def set_language(self, language: str | None) -> None:
        self.language = i18n.normalize(language)
        self.refresh()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self.refresh()

    def _config(self) -> dict:
        try:
            return self._raw() or {}
        except Exception:  # noqa: BLE001 - a broken config shows the safe defaults
            return {}

    def refresh(self) -> None:
        raw = self._config()
        keep = heard.settings_from(raw).misheard_log
        self.title.setText(self._t("heard.title"))
        self.refresh_button.setText(self._t("privacy.refresh"))
        self.clear_button.setText(self._t("heard.clear"))
        self.keep_box.setText(self._t("heard.keep"))
        self.keep_box.setChecked(keep)
        self.fix_edit.setPlaceholderText(self._t("heard.fix_hint"))
        self.fix_button.setText(self._t("heard.fix_save"))
        self.fix_edit.setVisible(keep)
        self.fix_button.setVisible(keep)
        self.facts_label.setText(self._t("heard.facts"))
        for index, mode in enumerate(FACT_MODES):
            self.facts_combo.setItemText(index, self._t(f"heard.facts.{mode}"))
        mode = learning.parse_mode((raw.get("memory") or {}).get("auto_facts", False))
        self.facts_combo.setCurrentIndex(FACT_MODES.index(mode))

        self.list.clear()
        entries = heard.HeardStore().last(SHOWN)
        for entry, line in zip(entries, heard.format_entries(entries)):
            item = QListWidgetItem(line)
            item.setData(Qt.ItemDataRole.UserRole, entry.to_dict())
            self.list.addItem(item)
        if not entries:
            self.list.addItem(self._t("heard.empty"))
        for widget, name in ((self.list, "heard.title"), (self.keep_box, "heard.keep"),
                             (self.fix_edit, "heard.fix_hint"), (self.facts_combo, "heard.facts")):
            a11y.describe(widget, self._t(name))

    def _clear(self) -> None:
        heard.HeardStore().clear()
        self.note.setText("")
        self.refresh()

    def _set_keep(self, on: bool) -> None:
        self._save("heard.misheard_log", bool(on))
        self.refresh()

    def _set_facts(self, index: int) -> None:
        self._save("memory.auto_facts", FACT_MODES[index])
        self.refresh()

    def _save_fix(self) -> None:
        item = self.list.currentItem()
        entry = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if not entry:
            self.note.setText(self._t("heard.pick_first"))
            return
        keep = heard.settings_from(self._config()).misheard_log
        if heard.MisheardLog(enabled=keep).add(entry, self.fix_edit.text()) is None:
            return
        self.fix_edit.clear()
        self.note.setText(self._t("heard.fix_done"))
