"""Things > Tasks: one simple to-do list (row 2398, Lane K2).

An add box, then three plain groups: Today (overdue + due today), Upcoming (everything else still open)
and Done (the last few). Each row is a checkbox, a small "due" chip, a Snooze menu and a Delete button.
Delete is undoable, so there is no "are you sure" box: an Undo button appears instead.

No tables, counters or charts. Everything is reachable with Tab, Space and Enter and has an accessible name.
The store is opened on first show, never at import or construction, so building the window touches no file.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QMenu, QPushButton, QScrollArea, QToolButton,
    QVBoxLayout, QWidget,
)

from .. import i18n, task_phrases
from ..tasks import Task, TaskError, TaskService, format_due, local_zone
from . import a11y

log = logging.getLogger(__name__)

DONE_SHOWN = 5

_SNOOZE_LABELS = {
    "1h": "tasks.snooze_1h",
    "evening": "tasks.snooze_evening",
    "tomorrow": "tasks.snooze_tomorrow",
    "week": "tasks.snooze_week",
}


def snooze_choices(now: datetime) -> list[tuple[str, datetime]]:
    """The four plain snooze options as (key, UTC time). "This evening" is skipped once it is evening."""
    zone = local_zone()
    local = now.astimezone(zone)

    def at(day, hour):
        wall = datetime(day.year, day.month, day.day, hour, 0)
        return wall.replace(tzinfo=zone).astimezone(timezone.utc)

    out: list[tuple[str, datetime]] = [("1h", now.astimezone(timezone.utc) + timedelta(hours=1))]
    if local.hour < 17:
        out.append(("evening", at(local.date(), 18)))
    out.append(("tomorrow", at(local.date() + timedelta(days=1), 9)))
    ahead = (7 - local.weekday()) % 7 or 7
    out.append(("week", at(local.date() + timedelta(days=ahead), 9)))
    return out


class TasksPanel(QWidget):
    changed = Signal()  # something was added, finished, snoozed or deleted

    def __init__(self, service: TaskService | None = None, parent=None, language: str | None = None, *,
                 service_factory: Callable[[], TaskService] | None = None,
                 now_fn: Callable[[], datetime] | None = None):
        super().__init__(parent)
        self.setObjectName("tasksPanel")
        # A plain QWidget needs this to paint the shared card surface (design.py).
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.language = i18n.normalize(language)
        self._service = service
        self._factory = service_factory or TaskService.open
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._error: str | None = None
        self._last_deleted: Task | None = None
        self._order: list[QWidget] = []
        self._loaded = False

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        add_row = QHBoxLayout()
        self.add_box = QLineEdit()
        self.add_box.setObjectName("taskAddBox")
        self.add_box.returnPressed.connect(self._on_add)
        self.add_button = QPushButton()
        self.add_button.setObjectName("taskAddButton")
        self.add_button.clicked.connect(self._on_add)
        add_row.addWidget(self.add_box, 1)
        add_row.addWidget(self.add_button)
        root.addLayout(add_row)

        status_row = QHBoxLayout()
        self.status = QLabel()
        self.status.setObjectName("taskStatus")
        self.status.setWordWrap(True)
        self.undo_button = QPushButton()
        self.undo_button.setObjectName("taskUndo")
        self.undo_button.clicked.connect(self._on_undo)
        self.undo_button.setVisible(False)
        status_row.addWidget(self.status, 1)
        status_row.addWidget(self.undo_button)
        root.addLayout(status_row)

        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(4)
        self.body_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(self.body)
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        root.addWidget(scroll, 1)
        self._apply_language()

    # -- text ---------------------------------------------------------------

    def _t(self, key: str, **kw) -> str:
        text = i18n.t(key, self.language)
        return text.format(**kw) if kw else text

    def _words(self) -> dict[str, str]:
        words = {"today": self._t("tasks.word_today"), "tomorrow": self._t("tasks.word_tomorrow"),
                 "overdue": self._t("tasks.word_overdue")}
        for day in ("mon", "tue", "wed", "thu", "fri", "sat", "sun"):
            words[day] = self._t(f"tasks.weekday.{day}")
        return words

    def _apply_language(self) -> None:
        self.add_box.setPlaceholderText(self._t("tasks.add_placeholder"))
        self.add_button.setText(self._t("tasks.add_button"))
        self.undo_button.setText(self._t("tasks.undo"))
        a11y.describe(self, self._t("tasks.panel_name"), focus=False)
        a11y.describe(self.add_box, self._t("tasks.add_name"))
        a11y.describe(self.add_button, self._t("tasks.add_button"))
        a11y.describe(self.undo_button, self._t("tasks.undo"))

    def set_language(self, language: str | None) -> None:
        self.language = i18n.normalize(language)
        self._apply_language()
        if self._loaded:  # a panel nobody has opened yet stays untouched (no file is opened)
            self.refresh()

    # -- data ---------------------------------------------------------------

    def service(self) -> TaskService | None:
        if self._service is None and self._error is None:
            try:
                self._service = self._factory()
            except Exception as exc:  # noqa: BLE001 - a broken file shows a sentence, never a crash
                log.warning("tasks panel: store unavailable (%s)", type(exc).__name__)
                self._error = str(exc) or type(exc).__name__
        return self._service

    def _sections(self, svc: TaskService, now: datetime) -> tuple[list[Task], list[Task], list[Task]]:
        today = now.astimezone(local_zone()).date()
        t_today: list[Task] = []
        t_up: list[Task] = []
        for task in svc.store.list():
            if task.is_snoozed(now) or task.due is None:
                t_up.append(task)
            elif task.due < now or task.due.astimezone(local_zone()).date() == today:
                t_today.append(task)
            else:
                t_up.append(task)
        done = [t for t in svc.store.list(status="done")]
        done.sort(key=lambda t: t.done_at or "", reverse=True)
        return t_today, t_up, done[:DONE_SHOWN]

    # -- drawing --------------------------------------------------------------

    def refresh(self) -> None:
        self._loaded = True
        svc = self.service()
        self._clear_rows()
        order: list[QWidget] = [self.add_box, self.add_button]
        if svc is None:
            self.add_box.setEnabled(False)
            self.add_button.setEnabled(False)
            self._say(self._t("tasks.error", error=self._error or ""))
            self._order = order
            return
        self.add_box.setEnabled(True)
        self.add_button.setEnabled(True)
        now = self._now_fn()
        try:
            today, upcoming, done = self._sections(svc, now)
        except Exception as exc:  # noqa: BLE001
            self._say(self._t("tasks.error", error=str(exc)))
            self._order = order
            return
        if not (today or upcoming or done):
            self._add_widget(self._label(self._t("tasks.empty"), "taskEmpty"))
        for key, items in (("today", today), ("upcoming", upcoming), ("done", done)):
            if not items and key != "today":
                continue
            if not items and not (upcoming or done):
                continue
            self._add_widget(self._label(self._t(f"tasks.section_{key}"), "taskSection"))
            if not items:
                self._add_widget(self._label(self._t("tasks.empty_section"), "taskEmptySection"))
            for task in items:
                order.extend(self._add_row(task, now))
        if self.undo_button.isVisibleTo(self):
            order.append(self.undo_button)
        self._order = order
        a11y.tab_chain(order)

    def focus_order(self) -> list[QWidget]:
        return list(self._order)

    def _label(self, text: str, name: str) -> QLabel:
        lab = QLabel(text)
        lab.setObjectName(name)
        lab.setWordWrap(True)
        return lab

    def _add_widget(self, widget: QWidget) -> None:
        self.body_layout.insertWidget(self.body_layout.count() - 1, widget)
        widget.show()  # widgets added after the panel is on screen are hidden until told otherwise

    def _clear_rows(self) -> None:
        while self.body_layout.count() > 1:
            item = self.body_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _add_row(self, task: Task, now: datetime) -> list[QWidget]:
        row = QWidget()
        row.setObjectName("taskRow")
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        done = task.status == "done"
        box = QCheckBox(task.title)
        box.setChecked(done)
        a11y.describe(box, self._t("tasks.reopen_name" if done else "tasks.done_name", title=task.title))
        box.clicked.connect(lambda _c=False, tid=task.id, was_done=done: self._on_toggle(tid, was_done))
        lay.addWidget(box, 1)
        focus: list[QWidget] = [box]
        if not done:
            chip_text, overdue = self._chip(task, now)
            if chip_text:
                chip = QLabel(chip_text)
                chip.setObjectName("taskDue")
                chip.setProperty("overdue", overdue)
                a11y.describe(chip, self._t("tasks.due_name", when=chip_text), focus=False)
                lay.addWidget(chip)
            snooze = QToolButton()
            snooze.setObjectName("taskSnooze")
            snooze.setText(self._t("tasks.snooze"))
            snooze.setMinimumWidth(92)
            snooze.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            menu = QMenu(snooze)
            for key, when in snooze_choices(now):
                action = menu.addAction(self._t(_SNOOZE_LABELS[key]))
                action.triggered.connect(lambda _c=False, tid=task.id, w=when: self._on_snooze(tid, w))
            snooze.setMenu(menu)
            a11y.describe(snooze, self._t("tasks.snooze_name", title=task.title))
            lay.addWidget(snooze)
            focus.append(snooze)
        delete = QPushButton("✕")
        delete.setObjectName("taskDelete")
        delete.setToolTip(self._t("tasks.delete"))
        delete.setFlat(True)
        a11y.describe(delete, self._t("tasks.delete_name", title=task.title))
        delete.clicked.connect(lambda _c=False, tid=task.id: self._on_delete(tid))
        lay.addWidget(delete)
        focus.append(delete)
        self._add_widget(row)
        return focus

    def _chip(self, task: Task, now: datetime) -> tuple[str, bool]:
        if task.is_snoozed(now):
            when = format_due(task.snoozed_until, now, words=self._words())
            return self._t("tasks.snoozed_chip", when=when), False
        if task.due is None:
            return "", False
        text = format_due(task.due, now, all_day=task.due_all_day, words=self._words())
        return text, task.due < now and not (task.due_all_day and task.due.astimezone(local_zone()).date() >= now.astimezone(local_zone()).date())

    def _say(self, text: str, *, undo: bool = False) -> None:
        self.status.setText(text)
        self.undo_button.setVisible(undo)

    # -- actions --------------------------------------------------------------

    def _run(self, action: Callable[[TaskService], str | None], *, undo: bool = False) -> None:
        svc = self.service()
        if svc is None:
            return
        try:
            message = action(svc)
        except TaskError as exc:
            self._say(str(exc))
        except Exception as exc:  # noqa: BLE001 - never let a click close the app
            log.warning("tasks panel action failed (%s)", type(exc).__name__)
            self._say(self._t("tasks.error", error=str(exc)))
        else:
            self._say(message or "", undo=undo)
            self.changed.emit()
        self.refresh()
        self.add_box.setFocus()

    def _on_add(self) -> None:
        text = self.add_box.text().strip()
        if not text:
            return
        title, due = task_phrases.split_due(text, self._now_fn())

        def go(svc: TaskService) -> str:
            task = svc.add(title, due=due, source="ui", now=self._now_fn())
            self.add_box.clear()
            return self._t("tasks.added", title=task.title)

        self._run(go)

    def _on_toggle(self, task_id: int, was_done: bool) -> None:
        def go(svc: TaskService) -> str:
            now = self._now_fn()
            if was_done:
                svc.store.reopen(task_id, now=now)
                return ""
            done, nxt = svc.complete(task_id, now=now)
            msg = self._t("tasks.completed", title=done.title)
            if nxt is not None:
                msg += " " + self._t("tasks.next_due", when=format_due(nxt.due, now, all_day=nxt.due_all_day, words=self._words()))
            return msg

        self._run(go)

    def _on_snooze(self, task_id: int, when: datetime) -> None:
        self._run(lambda svc: (svc.snooze(task_id, until=when, now=self._now_fn()), "")[1])

    def _on_delete(self, task_id: int) -> None:
        def go(svc: TaskService) -> str:
            task = svc.delete(task_id, now=self._now_fn())
            self._last_deleted = task
            return self._t("tasks.deleted", title=task.title)

        self._run(go, undo=True)

    def _on_undo(self) -> None:
        def go(svc: TaskService) -> str:
            svc.undo_delete(now=self._now_fn())
            return ""

        self._run(go)
        self.undo_button.setVisible(False)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        try:
            self.refresh()
        except Exception:  # noqa: BLE001 - a draw error must not escape a C++ virtual
            log.exception("tasks panel refresh failed")
        super().showEvent(event)
