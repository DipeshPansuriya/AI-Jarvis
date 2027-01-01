"""Settings > Schedules: see, add, pause, run and delete the jobs that run on their own (row 2399, lane K3).

One calm screen. A list (name, plain-English when, next run, last result) and four buttons. Add opens a small
form: type the time in plain words ("every weekday at 9", "roz subah 8 baje"), see how it was understood, then
Save. Pick a row to read its last 10 runs and what each one said or why it failed. Delete can be undone.

`job_rows` / `format_*` are pure (testable without Qt). `StoreBackend` is the only thing that touches the
scheduler database; tests hand the panel a backend on a temp database, so no real ~/.jarvis is read.
A run started from here goes on a worker thread (an LLM job can take a while) and reports back by signal.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from .. import i18n, schedule_parse, scheduler
from . import a11y

log = logging.getLogger(__name__)

HISTORY_LIMIT = 10
UNDO_SECONDS = 30
REFRESH_MS = 15_000
MAX_DETAIL = 4000


# ---------------------------------------------------------------------------
# backend (the only code that reads or writes the scheduler database)
# ---------------------------------------------------------------------------


class StoreBackend:
    """Jobs, runs and actions over one ``ScheduleStore``; ``runner`` executes a job for Run now."""

    def __init__(self, store: scheduler.ScheduleStore, runner: scheduler.Runner,
                 clock: scheduler.Clock | None = None, declared_ids: frozenset[str] | set[str] = frozenset()):
        self.store = store
        self.runner = runner
        self.clock = clock or scheduler.Clock()
        #: Jobs the config declares (``schedules.jobs``): ensure_declared would re-add a
        #: deleted one at the next start, so the panel offers Pause instead of Delete.
        self.declared_ids = frozenset(declared_ids)

    @classmethod
    def from_config(cls, raw: dict, config_path: str) -> "StoreBackend":
        cfg = (raw or {}).get("schedules") or {}
        clock = scheduler.Clock()
        store = scheduler.ScheduleStore(cfg.get("db_path") or scheduler.DEFAULT_DB, clock=clock)
        try:
            declared = frozenset(job.id for job in scheduler.declared_jobs_from_config(raw))
        except Exception:  # noqa: BLE001 - a broken schedules block must not hide the panel
            declared = frozenset()
        return cls(store, scheduler.make_runner(config_path, clock=clock), clock, declared)

    def list_jobs(self) -> list[scheduler.Job]:
        if not self.store.path.exists():
            return []  # looking at the screen must not create a database
        return self.store.list_jobs()

    def runs(self, job_id: str, limit: int = HISTORY_LIMIT) -> list[scheduler.Run]:
        if not self.store.path.exists():
            return []
        return self.store.runs(job_id, limit)

    def set_enabled(self, job_id: str, enabled: bool) -> scheduler.Job | None:
        return self.store.set_enabled(job_id, enabled)

    def delete(self, job_id: str):
        return self.store.delete(job_id)

    def restore(self, snapshot) -> scheduler.Job:
        return self.store.restore(snapshot)

    def add(self, name: str, prompt: str, schedule: str, tz: str = "local") -> scheduler.Job:
        from .. import tools_schedule

        base = tools_schedule._slug(name)
        job_id, number = base, 1
        while self.store.get(job_id) is not None:
            number += 1
            job_id = f"{base}-{number}"
        return self.store.save(scheduler.Job(
            id=job_id, name=name.strip()[:60], prompt=prompt.strip(), schedule=schedule, channels=("file",),
            runner="llm", tz=tz, missed=scheduler.default_missed("llm"), max_attempts=scheduler.DEFAULT_MAX_ATTEMPTS,
        ))

    def run_now(self, job_id: str) -> scheduler.RunOutcome:
        sched = scheduler.Scheduler(self.store, self.runner, self.clock)
        return sched.run_job(job_id, manual=True)


# ---------------------------------------------------------------------------
# view model (pure)
# ---------------------------------------------------------------------------


@dataclass
class JobRow:
    id: str
    name: str
    when: str
    next_text: str
    last_text: str
    enabled: bool
    running: bool
    declared: bool = False  # set in the config file: Pause is the way out, not Delete


def _t(key: str, language: str, **kw) -> str:
    text = i18n.t(key, language)
    return text.format(**kw) if kw else text


def _local(moment: datetime | None, fmt: str) -> str:
    return moment.astimezone().strftime(fmt) if moment is not None else ""


def format_next(job: scheduler.Job, language: str) -> str:
    if not job.enabled:
        return _t("schedules.next_paused", language)
    if job.running_since:
        return _t("schedules.next_running", language)
    when = _local(job.next_run, "%a %d %b, %H:%M")
    return when or _t("schedules.next_none", language)


def format_last(job: scheduler.Job, language: str) -> str:
    if not job.last_run_at or not job.run_count:
        return _t("schedules.last_never", language)
    stamp = _local(scheduler._parse_iso(job.last_run_at), "%a %H:%M")
    if job.last_status in ("enabled", "cancelled"):  # pause/resume overwrote the result: say when it last ran
        return _t("schedules.last_ran", language, when=stamp)
    if job.last_status == "ok":
        return _t("schedules.last_ok", language, when=stamp)
    if job.last_status == "failed":
        return _t("schedules.last_failed", language, when=stamp)
    return _t("schedules.last_other", language, status=job.last_status, when=stamp)


def job_rows(jobs: list[scheduler.Job], language: str,
             declared_ids: frozenset[str] | set[str] = frozenset()) -> list[JobRow]:
    rows = []
    for job in jobs:
        try:
            when = schedule_parse.describe_schedule(job.schedule, lang="en", tz=job.tz)  # a screen label (UX 14)
        except Exception:  # noqa: BLE001 - one odd row must not blank the list
            when = job.schedule
        rows.append(JobRow(job.id, job.name, when, format_next(job, language), format_last(job, language),
                           job.enabled, bool(job.running_since), job.id in declared_ids))
    return rows


def run_line(run: scheduler.Run, language: str) -> str:
    key = f"schedules.run.{run.status}"
    status = _t(key, language) if i18n.t(key, "en") != key else run.status
    stamp = _local(scheduler._parse_iso(run.started_at), "%a %d %b %H:%M")
    extra = f"  ({run.duration_ms / 1000:.1f} s)" if run.duration_ms else ""
    hand = f"  [{_t('schedules.run.manual', language)}]" if run.manual else ""
    return f"{status}  {stamp}{extra}{hand}"


def run_detail(run: scheduler.Run) -> str:
    body = run.output or run.error or ""
    return body[:MAX_DETAIL]


# ---------------------------------------------------------------------------
# the panel
# ---------------------------------------------------------------------------


class _RunBridge(QObject):
    finished = Signal(str, object)  # job id, RunOutcome or Exception


class SchedulesPanel(QFrame):
    def __init__(
        self,
        backend,
        language: str | None = None,
        parent=None,
        *,
        threaded: bool = True,
        auto_refresh: bool = False,
        undo_seconds: int = UNDO_SECONDS,
        lazy: bool = False,
    ):
        super().__init__(parent)
        self.backend = backend
        self.language = i18n.normalize(language)
        self._threaded = threaded
        self._lazy_pending = bool(lazy)
        self._undo_seconds = undo_seconds
        self._snapshot = None
        self._undo_generation = 0
        self._rows: list[JobRow] = []
        self._preview = None  # the last ParsedWhen
        self._busy: set[str] = set()
        self._bridge = _RunBridge(self)
        self._bridge.finished.connect(self._on_run_finished)
        self.setObjectName("schedulesPanel")

        box = QVBoxLayout(self)
        box.setContentsMargins(4, 8, 4, 8)
        box.setSpacing(8)
        self.title = QLabel()
        self.title.setObjectName("sectionTitle")
        box.addWidget(self.title)
        self.hint = QLabel()
        self.hint.setObjectName("muted")
        self.hint.setWordWrap(True)
        box.addWidget(self.hint)

        self.table = QTableWidget(0, 4)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(120)
        self.table.itemSelectionChanged.connect(self._on_selection)
        box.addWidget(self.table)
        self.empty = QLabel()
        self.empty.setObjectName("muted")
        self.empty.setWordWrap(True)
        box.addWidget(self.empty)

        buttons = QHBoxLayout()
        self.add_button = QPushButton()
        self.add_button.clicked.connect(self._toggle_form)
        self.pause_button = QPushButton()
        self.pause_button.clicked.connect(self.toggle_pause)
        self.run_button = QPushButton()
        self.run_button.clicked.connect(self.run_selected)
        self.delete_button = QPushButton()
        self.delete_button.clicked.connect(self.delete_selected)
        self.refresh_button = QPushButton()
        self.refresh_button.clicked.connect(self.refresh)
        for button in (self.add_button, self.pause_button, self.run_button, self.delete_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        buttons.addWidget(self.refresh_button)
        box.addLayout(buttons)

        undo = QHBoxLayout()
        self.undo_label = QLabel()
        self.undo_label.setObjectName("muted")
        self.undo_button = QPushButton()
        self.undo_button.clicked.connect(self.undo_delete)
        undo.addWidget(self.undo_label, 1)
        undo.addWidget(self.undo_button)
        self.undo_row = QFrame()
        self.undo_row.setLayout(undo)
        self.undo_row.setVisible(False)
        box.addWidget(self.undo_row)

        self.status = QLabel()
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        box.addWidget(self.status)

        # -- add form --
        self.form = QFrame()
        form = QVBoxLayout(self.form)
        form.setContentsMargins(0, 0, 0, 0)
        self.when_edit = QLineEdit()
        self.when_edit.textChanged.connect(self._update_preview)
        self.preview_label = QLabel()
        self.preview_label.setWordWrap(True)
        self.name_edit = QLineEdit()
        self.name_edit.setMaxLength(60)
        self.name_edit.textChanged.connect(self._update_save_enabled)
        self.prompt_edit = QLineEdit()
        self.prompt_edit.setMaxLength(500)
        self.prompt_edit.textChanged.connect(self._update_save_enabled)
        row = QHBoxLayout()
        self.save_button = QPushButton()
        self.save_button.clicked.connect(self.save_new)
        self.cancel_button = QPushButton()
        self.cancel_button.clicked.connect(lambda: self._show_form(False))
        row.addWidget(self.save_button)
        row.addWidget(self.cancel_button)
        row.addStretch(1)
        for widget in (self.when_edit, self.preview_label, self.name_edit, self.prompt_edit):
            form.addWidget(widget)
        form.addLayout(row)
        self.form.setVisible(False)
        box.addWidget(self.form)

        # -- history --
        self.history_title = QLabel()
        self.history_title.setObjectName("sectionTitle")
        box.addWidget(self.history_title)
        self.history = QListWidget()
        self.history.setMaximumHeight(150)
        self.history.itemSelectionChanged.connect(self._on_run_selected)
        box.addWidget(self.history)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setMaximumHeight(110)
        box.addWidget(self.detail)

        self._timer: QTimer | None = None
        if auto_refresh:
            self._timer = QTimer(self)
            self._timer.setInterval(REFRESH_MS)
            self._timer.timeout.connect(self.refresh)
        self.retranslate()
        if not lazy:
            self.refresh()  # lazy panels read the database only when first shown

    @classmethod
    def from_config(cls, raw: dict, config_path: str, language: str | None = None, parent=None) -> "SchedulesPanel":
        return cls(StoreBackend.from_config(raw, config_path), language, parent, auto_refresh=True, lazy=True)

    # -- text ---------------------------------------------------------------------------------

    def _t(self, key: str, **kw) -> str:
        return _t(key, self.language, **kw)

    def set_language(self, language: str | None) -> None:
        self.language = i18n.normalize(language)
        self.retranslate()
        if not self._lazy_pending:
            self.refresh()

    def retranslate(self) -> None:
        self.title.setText(self._t("schedules.title"))
        self.hint.setText(self._t("schedules.hint"))
        self.empty.setText(self._t("schedules.empty"))
        self.table.setHorizontalHeaderLabels([
            self._t("schedules.col.name"), self._t("schedules.col.when"),
            self._t("schedules.col.next"), self._t("schedules.col.last"),
        ])
        self.add_button.setText(self._t("schedules.add"))
        self.run_button.setText(self._t("schedules.run_now"))
        self.delete_button.setText(self._t("schedules.delete"))
        self.refresh_button.setText(self._t("schedules.refresh"))
        self.undo_button.setText(self._t("schedules.undo"))
        self.when_edit.setPlaceholderText(self._t("schedules.when_placeholder"))
        self.name_edit.setPlaceholderText(self._t("schedules.name_placeholder"))
        self.prompt_edit.setPlaceholderText(self._t("schedules.prompt_placeholder"))
        self.save_button.setText(self._t("schedules.save"))
        self.cancel_button.setText(self._t("schedules.cancel"))
        self.history_title.setText(self._t("schedules.history_title"))
        self._set_pause_text(None)
        self._name_widgets()
        self._update_preview()

    def _name_widgets(self) -> None:
        a11y.describe(self.table, self._t("schedules.table"))
        a11y.describe(self.table.horizontalHeader(), self._t("schedules.table"), focus=False)
        a11y.describe(self.table.verticalHeader(), self._t("schedules.table"), focus=False)
        a11y.describe(self.add_button, self._t("schedules.add_name"))
        a11y.describe(self.pause_button, self.pause_button.text())
        a11y.describe(self.run_button, self._t("schedules.run_now"))
        a11y.describe(self.delete_button, self._t("schedules.delete"))
        a11y.describe(self.refresh_button, self._t("schedules.refresh"))
        a11y.describe(self.undo_button, self._t("schedules.undo"))
        a11y.describe(self.when_edit, self._t("schedules.when_placeholder"))
        a11y.describe(self.name_edit, self._t("schedules.name_placeholder"))
        a11y.describe(self.prompt_edit, self._t("schedules.prompt_placeholder"))
        a11y.describe(self.save_button, self._t("schedules.save"))
        a11y.describe(self.cancel_button, self._t("schedules.cancel"))
        a11y.describe(self.history, self._t("schedules.history_name"))
        a11y.describe(self.detail, self._t("schedules.detail_name"))
        a11y.describe(self.status, self.status.text() or self._t("schedules.title"), focus=False)
        self.setAccessibleName(self._t("schedules.name"))

    def _say(self, text: str) -> None:
        self.status.setText(text)
        self.status.setAccessibleName(text)

    # -- list ---------------------------------------------------------------------------------

    def selected_id(self) -> str | None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return None
        index = rows[0].row()
        return self._rows[index].id if 0 <= index < len(self._rows) else None

    def refresh(self) -> None:
        keep = self.selected_id()
        try:
            self._rows = job_rows(self.backend.list_jobs(), self.language,
                                  getattr(self.backend, "declared_ids", frozenset()))
            failed = False
        except Exception as exc:  # noqa: BLE001 - never crash the settings page
            log.warning("schedules: could not read the list: %s", type(exc).__name__)
            self._rows, failed = [], True
        self.table.blockSignals(True)
        self.table.setRowCount(len(self._rows))
        for index, row in enumerate(self._rows):
            for column, text in enumerate((row.name, row.when, row.next_text, row.last_text)):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(index, column, item)
        if keep:
            for index, row in enumerate(self._rows):
                if row.id == keep:
                    self.table.selectRow(index)
        self.table.blockSignals(False)
        self.empty.setText(self._t("schedules.load_failed" if failed else "schedules.empty"))
        self.empty.setVisible(failed or not self._rows)
        self._on_selection()

    def _selected_row(self) -> JobRow | None:
        job_id = self.selected_id()
        return next((r for r in self._rows if r.id == job_id), None)

    def _set_pause_text(self, row: JobRow | None) -> None:
        paused = row is not None and not row.enabled
        self.pause_button.setText(self._t("schedules.resume" if paused else "schedules.pause"))
        a11y.describe(self.pause_button, self.pause_button.text())

    def _on_selection(self) -> None:
        row = self._selected_row()
        self._set_pause_text(row)
        has = row is not None
        declared = bool(row is not None and row.declared)
        for button in (self.pause_button, self.run_button, self.delete_button):
            button.setEnabled(has)
        self.run_button.setEnabled(has and row.id not in self._busy)
        self.delete_button.setEnabled(has and not declared)
        self.hint.setText(self._t("schedules.declared_hint" if declared else "schedules.hint"))
        a11y.describe(self.delete_button,
                      self._t("schedules.declared_hint" if declared else "schedules.delete"))
        self._load_history(row.id if row else None)

    # -- history ------------------------------------------------------------------------------

    def _load_history(self, job_id: str | None) -> None:
        self._runs: list[scheduler.Run] = []
        self.history.blockSignals(True)
        self.history.clear()
        if job_id:
            try:
                self._runs = self.backend.runs(job_id, HISTORY_LIMIT)
            except Exception as exc:  # noqa: BLE001
                log.warning("schedules: could not read the history: %s", type(exc).__name__)
        for run in self._runs:
            self.history.addItem(QListWidgetItem(run_line(run, self.language)))
        self.history.blockSignals(False)
        if not self._runs:
            self.detail.setPlainText(self._t("schedules.history_empty" if job_id else "schedules.history_pick"))
        else:
            self.detail.setPlainText(self._t("schedules.history_pick"))

    def _on_run_selected(self) -> None:
        index = self.history.currentRow()
        if 0 <= index < len(self._runs):
            self.detail.setPlainText(run_detail(self._runs[index]) or "-")

    # -- actions ------------------------------------------------------------------------------

    def toggle_pause(self) -> None:
        row = self._selected_row()
        if row is None:
            self._say(self._t("schedules.select_first"))
            return
        self.backend.set_enabled(row.id, not row.enabled)
        self._say(self._t("schedules.resumed" if not row.enabled else "schedules.paused", name=row.name))
        self.refresh()

    def run_selected(self) -> None:
        row = self._selected_row()
        if row is None:
            self._say(self._t("schedules.select_first"))
            return
        if row.id in self._busy:
            return
        self._busy.add(row.id)
        self.run_button.setEnabled(False)
        self._say(self._t("schedules.running", name=row.name))
        if not self._threaded:
            self._finish_run(row.id, self._run_safely(row.id))
            return

        def work() -> None:
            self._bridge.finished.emit(row.id, self._run_safely(row.id))

        threading.Thread(target=work, name="schedules-run", daemon=True).start()

    def _run_safely(self, job_id: str):
        try:
            return self.backend.run_now(job_id)
        except Exception as exc:  # noqa: BLE001 - the thread must never raise into Qt
            log.warning("schedules: run failed: %s", type(exc).__name__)
            return exc

    def _on_run_finished(self, job_id: str, result: object) -> None:
        self._finish_run(job_id, result)

    def _finish_run(self, job_id: str, result: object) -> None:
        self._busy.discard(job_id)
        name = next((r.name for r in self._rows if r.id == job_id), job_id)
        if isinstance(result, Exception):
            self._say(self._t("schedules.run_failed", name=name, error=type(result).__name__))
        elif getattr(result, "status", "") == "ok":
            self._say(self._t("schedules.run_ok", name=name))
        elif getattr(result, "status", "") == "skipped":
            self._say(self._t("schedules.run_skipped", name=name, reason=getattr(result, "skipped_reason", "")))
        else:
            self._say(self._t("schedules.run_failed", name=name, error=str(getattr(result, "error", ""))[:120]))
        self.refresh()

    def delete_selected(self) -> None:
        row = self._selected_row()
        if row is None:
            self._say(self._t("schedules.select_first"))
            return
        if row.declared:  # the channel/CLI check can delete it; here Pause is the honest action
            self._say(self._t("schedules.declared_delete", name=row.name))
            return
        self._snapshot = self.backend.delete(row.id)
        if self._snapshot is None:
            self.refresh()
            return
        self._undo_generation += 1
        generation = self._undo_generation
        self.undo_label.setText(self._t("schedules.deleted", name=row.name))
        self.undo_row.setVisible(True)
        self._say(self._t("schedules.deleted", name=row.name))
        if self._undo_seconds > 0:
            QTimer.singleShot(self._undo_seconds * 1000, lambda: self._expire_undo(generation))
        self.refresh()

    def _expire_undo(self, generation: int) -> None:
        if generation == self._undo_generation:
            self._snapshot = None
            self.undo_row.setVisible(False)

    def undo_delete(self) -> None:
        if self._snapshot is None:
            return
        try:
            job = self.backend.restore(self._snapshot)
        except Exception as exc:  # noqa: BLE001
            self._say(self._t("schedules.save_failed", error=type(exc).__name__))
            return
        self._snapshot = None
        self.undo_row.setVisible(False)
        self._say(self._t("schedules.undone", name=job.name))
        self.refresh()

    # -- add form -----------------------------------------------------------------------------

    def _toggle_form(self) -> None:
        self._show_form(not self.form.isVisible())

    def _show_form(self, show: bool) -> None:
        self.form.setVisible(show)
        if show:
            self.when_edit.setFocus()
        else:
            for edit in (self.when_edit, self.name_edit, self.prompt_edit):
                edit.clear()
        self._update_preview()

    def _update_preview(self) -> None:
        text = self.when_edit.text().strip()
        self._preview = None
        if not text:
            self.preview_label.setText(self._t("schedules.preview_wait"))
        else:
            result = schedule_parse.parse_when(text, lang=self.language, tz="local")
            if result.ok:
                self._preview = result
                lines = [self._t("schedules.preview_ok", echo=result.echo)]
                lines += [self._t("schedules.preview_note", note=note) for note in result.assumptions]
                self.preview_label.setText("\n".join(lines))
            else:
                self.preview_label.setText(self._t("schedules.preview_bad", error=result.error))
        a11y.describe(self.preview_label, self.preview_label.text(), focus=False)
        self._update_save_enabled()

    def _update_save_enabled(self) -> None:
        ready = self._preview is not None and bool(self.name_edit.text().strip()) and bool(self.prompt_edit.text().strip())
        self.save_button.setEnabled(ready)

    def save_new(self) -> None:
        if self._preview is None or not self.name_edit.text().strip() or not self.prompt_edit.text().strip():
            self._say(self._t("schedules.need_fields"))
            return
        try:
            job = self.backend.add(self.name_edit.text(), self.prompt_edit.text(), self._preview.schedule)
        except scheduler.ScheduleError as exc:
            self._say(self._t("schedules.save_failed", error=str(exc)[:160]))
            return
        self._say(self._t("schedules.saved", name=job.name))
        self._show_form(False)
        self.refresh()

    # -- visibility ---------------------------------------------------------------------------

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        try:
            self._lazy_pending = False
            self.refresh()
            if self._timer is not None:
                self._timer.start()
        except Exception as exc:  # noqa: BLE001 - never let an override raise into Qt (it would crash the app)
            log.warning("schedules: show failed: %s", type(exc).__name__)
        super().showEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self._timer is not None:
            self._timer.stop()
        super().hideEvent(event)
