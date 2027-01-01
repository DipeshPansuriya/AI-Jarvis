"""Settings > Schedules panel (row 2399, lane K3). Backend on a temp database + fake clock; no real ~/.jarvis, no model."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QLineEdit, QPushButton  # noqa: E402

from jarvis import i18n  # noqa: E402
from jarvis.scheduler import FakeClock, Job, ScheduleStore  # noqa: E402
from jarvis.ui import schedules_panel as sp  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def make_backend(tmp_path, runner=None):
    clock = FakeClock(datetime(2026, 3, 2, 8, 0, tzinfo=UTC))
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    return sp.StoreBackend(store, runner or (lambda job: f"output of {job.name}"), clock), store, clock


def seed(store):
    store.save(Job(id="digest", name="Morning digest", prompt="p", schedule="daily 07:30", tz="UTC", runner="llm"))
    store.save(Job(id="inbox", name="Inbox", prompt="p", schedule="every 30 minutes", tz="UTC"))


@pytest.fixture()
def panel(qapp, tmp_path):
    backend, store, clock = make_backend(tmp_path)
    seed(store)
    p = sp.SchedulesPanel(backend, "en", threaded=False)
    p.store, p.clock = store, clock
    return p


def select(panel, job_id):
    index = [r.id for r in panel._rows].index(job_id)
    panel.table.selectRow(index)
    return index


def texts(panel, row):
    return [panel.table.item(row, c).text() for c in range(4)]


def test_list_shows_name_plain_when_next_and_last(panel):
    assert panel.table.rowCount() == 2
    rows = {panel.table.item(r, 0).text(): texts(panel, r) for r in range(2)}
    assert "Every day at 7:30 AM (UTC)" in rows["Morning digest"][1]
    assert "Every 30 minutes" in rows["Inbox"][1]
    assert rows["Inbox"][3] == "Not run yet"
    assert rows["Inbox"][2] not in ("", "-")  # a next run is shown


def test_empty_state_has_a_plain_message(qapp, tmp_path):
    backend, _, _ = make_backend(tmp_path)
    p = sp.SchedulesPanel(backend, "en", threaded=False)
    assert p.table.rowCount() == 0 and "No schedules yet" in p.empty.text() and not p.empty.isHidden()


def test_pause_and_resume(panel):
    select(panel, "inbox")
    assert panel.pause_button.text() == "Pause"
    panel.toggle_pause()
    assert panel.store.get("inbox").enabled is False
    assert "Paused" in texts(panel, [r.id for r in panel._rows].index("inbox"))[2]
    assert panel.pause_button.text() == "Resume"
    panel.toggle_pause()
    assert panel.store.get("inbox").enabled is True


def test_run_now_records_a_run_and_shows_history_and_output(panel):
    select(panel, "inbox")
    panel.run_selected()
    assert "finished" in panel.status.text()
    assert panel.store.get("inbox").run_count == 1
    assert panel.history.count() == 1
    assert "OK" in panel.history.item(0).text() and "[by hand]" in panel.history.item(0).text()
    panel.history.setCurrentRow(0)
    assert panel.detail.toPlainText() == "output of Inbox"
    assert panel.table.item([r.id for r in panel._rows].index("inbox"), 3).text().startswith("OK")


def test_failed_run_shows_why(qapp, tmp_path):
    def boom(job):
        raise RuntimeError("model is down")

    backend, store, _ = make_backend(tmp_path, boom)
    seed(store)
    p = sp.SchedulesPanel(backend, "en", threaded=False)
    select(p, "inbox")
    p.run_selected()
    assert "did not work" in p.status.text()
    p.history.setCurrentRow(0)
    assert "model is down" in p.detail.toPlainText() and "Failed" in p.history.item(0).text()


def test_history_is_limited_to_ten(panel):
    for _ in range(14):
        panel.backend.run_now("inbox")
    select(panel, "inbox")
    panel._on_selection()
    assert panel.history.count() == 10


def test_delete_then_undo_restores_job_and_history(panel):
    panel.backend.run_now("inbox")
    select(panel, "inbox")
    panel.delete_selected()
    assert panel.store.get("inbox") is None and panel.table.rowCount() == 1
    assert not panel.undo_row.isHidden() and "Deleted" in panel.undo_label.text()
    panel.undo_delete()
    job = panel.store.get("inbox")
    assert job is not None and job.run_count == 1 and len(panel.store.runs("inbox")) == 1
    assert panel.table.rowCount() == 2 and panel.undo_row.isHidden()


def test_undo_expires(panel):
    select(panel, "inbox")
    panel._undo_seconds = 0
    panel.delete_selected()
    panel._expire_undo(panel._undo_generation)
    assert panel.undo_row.isHidden() and panel._snapshot is None
    panel.undo_delete()  # nothing to restore: harmless
    assert panel.store.get("inbox") is None


def test_add_form_previews_and_saves(panel):
    panel.add_button.click()
    assert not panel.form.isHidden()
    assert not panel.save_button.isEnabled()
    panel.when_edit.setText("every weekday at 9")
    assert "I understood: Every weekday at 9:00 AM (your local time)" in panel.preview_label.text()
    assert not panel.save_button.isEnabled()  # still needs a name and a task
    panel.name_edit.setText("Weekday brief")
    panel.prompt_edit.setText("Summarise my day")
    assert panel.save_button.isEnabled()
    panel.save_button.click()
    job = panel.store.get("weekday-brief")
    assert job.schedule == "0 9 * * 1-5" and job.tz == "local" and job.missed == "skip" and job.max_attempts == 3
    assert panel.form.isHidden() and "Saved" in panel.status.text() and panel.table.rowCount() == 3


def test_add_form_refuses_unclear_words(panel):
    panel.add_button.click()
    panel.when_edit.setText("banana")
    panel.name_edit.setText("x")
    panel.prompt_edit.setText("y")
    assert "did not understand" in panel.preview_label.text()
    assert not panel.save_button.isEnabled()
    panel.save_new()
    assert panel.store.get("x") is None


def test_same_name_gets_a_new_id_not_an_overwrite(panel):
    panel.backend.add("Inbox", "again", "daily 07:00")
    assert panel.store.get("inbox").prompt == "p" and panel.store.get("inbox-2").prompt == "again"


def test_buttons_need_a_selection(panel):
    assert not panel.pause_button.isEnabled() and not panel.run_button.isEnabled() and not panel.delete_button.isEnabled()
    panel.toggle_pause()
    assert "Select a schedule first" in panel.status.text()
    select(panel, "inbox")
    assert panel.pause_button.isEnabled() and panel.run_button.isEnabled() and panel.delete_button.isEnabled()


def test_run_now_goes_on_a_worker_thread_and_does_not_block(qapp, tmp_path):
    gate = threading.Event()
    seen = {}

    def slow(job):
        seen["thread"] = threading.current_thread().name
        gate.wait(3)
        return "late"

    backend, store, _ = make_backend(tmp_path, slow)
    seed(store)
    p = sp.SchedulesPanel(backend, "en", threaded=True)
    select(p, "inbox")
    p.run_selected()  # returns at once
    assert "Running" in p.status.text() and not p.run_button.isEnabled()
    gate.set()
    deadline = time.time() + 5
    while time.time() < deadline and "finished" not in p.status.text():
        qapp.processEvents()
        time.sleep(0.01)
    assert "finished" in p.status.text() and seen["thread"] == "schedules-run"
    assert store.get("inbox").run_count == 1


def test_a_job_already_running_is_not_started_twice(panel):
    select(panel, "inbox")
    panel.store.acquire("inbox", panel.clock.now())  # another process holds the lock
    panel.run_selected()
    assert "was not run (already running)" in panel.status.text()
    assert panel.store.get("inbox").run_count == 0


def test_every_control_has_an_accessible_name_in_both_languages(panel):
    for language in ("en", "hi_en"):
        panel.set_language(language)
        select(panel, "inbox")
        for widget in panel.findChildren(QPushButton) + panel.findChildren(QLineEdit):
            assert widget.accessibleName(), (language, widget.text() if hasattr(widget, "text") else widget)
        assert panel.table.accessibleName() and panel.history.accessibleName() and panel.detail.accessibleName()
        assert panel.accessibleName()


def test_hindi_english_labels_and_plain_when(panel):
    panel.set_language("hi_en")
    assert "शेड्यूल" not in panel.title.text()
    assert not any("हर दिन" in panel.table.item(r, 1).text() for r in (0, 1))  # UX 14
    assert panel.add_button.text() == i18n.t("schedules.add", "hi_en")


def test_catalog_has_every_key_in_both_languages():
    keys = {k for k in i18n.STRINGS["en"] if k.startswith("schedules.")}
    assert keys and keys == {k for k in i18n.STRINGS["hi_en"] if k.startswith("schedules.")}


def test_unreadable_database_shows_a_message_not_a_crash(qapp):
    class Broken:
        def list_jobs(self):
            raise OSError("disk gone")

        def runs(self, *a):
            return []

    p = sp.SchedulesPanel(Broken(), "en", threaded=False)
    assert "Could not read" in p.empty.text() and p.table.rowCount() == 0


def test_pausing_a_job_that_ran_still_says_when_it_last_ran(panel):
    panel.backend.run_now("inbox")
    select(panel, "inbox")
    panel.toggle_pause()
    row = [r.id for r in panel._rows].index("inbox")
    assert panel.table.item(row, 3).text().startswith("Last ran")


def test_from_config_is_lazy_and_never_creates_a_database(qapp, tmp_path):
    db = tmp_path / "never.db"
    p = sp.SchedulesPanel.from_config({"schedules": {"db_path": str(db)}}, "config/jarvis.yaml", "en")
    assert p.table.rowCount() == 0 and not db.exists()  # nothing read until shown
    p.show()
    qapp.processEvents()
    assert not db.exists() and "No schedules yet" in p.empty.text()
    p.hide()


def test_a_config_declared_job_cannot_be_deleted_and_says_pause(panel):
    panel.backend.declared_ids = frozenset({"inbox"})
    panel.refresh()
    select(panel, "inbox")
    assert not panel.delete_button.isEnabled()
    assert "Pause it instead" in panel.hint.text()
    panel.delete_selected()
    assert panel.store.get("inbox") is not None
    assert "Pause it instead" in panel.status.text()
    panel.table.clearSelection()
    panel._on_selection()
    assert "Pause it instead" not in panel.hint.text()


def test_from_config_marks_the_declared_jobs(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    from jarvis.config import JarvisConfig

    repo = Path(__file__).resolve().parents[1]
    cfg = JarvisConfig.load(repo / "config" / "jarvis.yaml", user_config=False)
    raw = cfg.raw
    raw["schedules"] = {
        "enabled": True,
        "db_path": str(tmp_path / "declared.db"),
        "jobs": [{"id": "brief", "name": "Brief", "schedule": "daily 07:30", "prompt": "p"}],
    }
    backend = sp.StoreBackend.from_config(raw, str(repo / "config" / "jarvis.yaml"))
    assert backend.declared_ids == frozenset({"brief"})
