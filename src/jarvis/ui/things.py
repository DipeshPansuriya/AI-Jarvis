"""The "Things" page: Tasks, Approvals and Calendar as tabs under one rail entry.

A thin container. Approvals and Calendar are built by the window; the Tasks tab
is the real to-do list (`TasksPanel`), and anything else is only a fallback
when that import fails. The class names the tabs for screen readers and
reports tab changes.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QTabWidget, QVBoxLayout, QWidget

from .. import i18n
from . import a11y

# Old page names still work: they open the Tasks page on that tab. The calendar
# tab and the empty approvals card show only under Advanced.
THINGS_TABS: tuple[str, ...] = ("tasks", "approvals", "calendar")


class ThingsPage(QWidget):
    tab_changed = Signal(str)
    new_reminder = Signal()

    def __init__(self, tabs: Sequence[tuple[str, str, QWidget]], parent=None, language: str | None = None):
        """``tabs`` = (key, i18n label key, widget), in display order."""
        super().__init__(parent)
        self.setObjectName("thingsPage")
        self.language = i18n.normalize(language)
        self._keys: list[str] = []
        self._labels: list[str] = []
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("thingsTabs")
        self.tabs.setDocumentMode(True)
        for key, label_key, widget in tabs:
            self._keys.append(key)
            self._labels.append(label_key)
            self.tabs.addTab(self._tasks_panel(widget) if key == "tasks" else widget, "")
        top = QHBoxLayout()
        top.addStretch(1)
        self.reminder_button = QPushButton("")
        self.reminder_button.clicked.connect(lambda *_: self.new_reminder.emit())
        top.addWidget(self.reminder_button)
        box.addLayout(top)
        box.addWidget(self.tabs, 1)
        self.tabs.currentChanged.connect(lambda i: self.tab_changed.emit(self._keys[i]) if 0 <= i < len(self._keys) else None)
        self.set_language(self.language)

    def _tasks_panel(self, fallback: QWidget | None) -> QWidget:
        """The real to-do list replaces the old read-only reminders view (row 2398, J-35)."""
        self.tasks_panel = None
        try:
            from .tasks_panel import TasksPanel

            self.tasks_panel = TasksPanel(language=self.language)
            return self.tasks_panel
        except Exception:  # noqa: BLE001 - never lose the Things page over the task list
            return fallback or QWidget()

    def set_language(self, language: str | None) -> None:
        self.language = i18n.normalize(language)
        panel = getattr(self, "tasks_panel", None)
        if panel is not None:
            panel.set_language(self.language)
        self.reminder_button.setText(i18n.t("things.new_reminder", self.language))
        for index, label_key in enumerate(self._labels):
            self.tabs.setTabText(index, i18n.t(label_key, self.language))
        a11y.describe(self.tabs.tabBar(), i18n.t("things.tabs_name", self.language))

    def set_advanced(self, on: bool) -> None:
        """Without Advanced this is just the to-do list: nothing waits for approval
        yet, and the calendar has its own page."""
        for index, key in enumerate(self._keys):
            if key != "tasks":
                self.tabs.setTabVisible(index, on)
        self.tabs.tabBar().setVisible(on)
        if not on and "tasks" in self._keys:
            self.select("tasks")

    @property
    def keys(self) -> list[str]:
        return list(self._keys)

    def current_key(self) -> str:
        return self._keys[self.tabs.currentIndex()]

    def select(self, key: str) -> bool:
        if key not in self._keys:
            return False
        self.tabs.setCurrentIndex(self._keys.index(key))
        return True
