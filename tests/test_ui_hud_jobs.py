"""HUD scheduler page (row 2495): summary, jobs table, recent runs, failing panel.

Every test seeds a temporary SQLite database with ``scheduler.SCHEMA`` - the
exact tables the scheduler writes - so the page reads the real shape through
``job_dashboard.snapshot`` and never the developer's ``~/.jarvis``. The local
zone is pinned so formatted timestamps are deterministic.
"""

import hashlib
import os
import re
import sqlite3
import time as time_module
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("JARVIS_NO_QSETTINGS", "1")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QLabel, QWidget  # noqa: E402

from jarvis import i18n, scheduler  # noqa: E402
from jarvis.job_dashboard import CAP as DASHBOARD_CAP  # noqa: E402
from jarvis.ui import a11y, design, hud_jobs  # noqa: E402
from qt_support import corner_lightness  # noqa: E402
from test_desktop_qt import qapp, pump  # noqa: E402,F401

UI = Path(__file__).resolve().parents[1] / "src" / "jarvis" / "ui"
HEX = re.compile(r"#[0-9a-fA-F]{3,8}\b")

JOB_DEFAULTS = {
    "enabled": 1,
    "channels": '["console"]',
    "runner": "llm",
    "model_profile": "",
    "created_at": "2026-01-01T00:00:00+00:00",
    "updated_at": "2026-01-01T00:00:00+00:00",
    "next_run_at": "",
    "last_run_at": "",
    "last_status": "",
    "last_error": "",
    "run_count": 0,
    "tz": "",
}
RUN_DEFAULTS = {"manual": 0, "output": "", "error": "", "duration_ms": 0}

JOBS = [
    {
        "id": "briefing",
        "name": "Morning briefing",
        "prompt": "Summarise today's calendar and the three most important emails.",
        "schedule": "0 7 * * *",
        "next_run_at": "2026-01-02T02:00:00+00:00",
        "last_run_at": "2026-01-02T02:00:00+00:00",
        "last_status": "ok",
        "run_count": 2,
    },
    {
        "id": "backup",
        "name": "Nightly backup",
        "prompt": "Copy ~/notes to the backup drive.",
        "schedule": "every 6 hours",
        "enabled": 0,
        "next_run_at": "2026-01-01T20:00:00+00:00",
        "last_run_at": "2026-01-02T06:00:00+00:00",
        "last_status": "failed",
        "last_error": "RuntimeError: disk full",
        "run_count": 3,
    },
    {
        "id": "digest",
        "name": "Quiet digest",
        "prompt": "Read the quiet-hours digest.",
        "schedule": "0 9 * * *",
        "next_run_at": "2026-01-02T09:00:00+00:00",
        "last_run_at": "2026-01-02T09:00:00+00:00",
        "last_status": "skipped",
    },
]

RUNS = [
    {"job_id": "briefing", "started_at": "2026-01-02T02:00:00+00:00",
     "finished_at": "2026-01-02T02:00:01+00:00", "status": "ok",
     "output": "9 tasks today", "duration_ms": 1200},
    {"job_id": "backup", "started_at": "2026-01-02T06:00:00+00:00",
     "finished_at": "2026-01-02T06:00:01+00:00", "status": "failed",
     "error": "RuntimeError: disk full", "duration_ms": 300},
    {"job_id": "digest", "started_at": "2026-01-02T09:00:00+00:00",
     "finished_at": "2026-01-02T09:00:00+00:00", "status": "skipped",
     "output": "skipped: quiet hours (22:00-07:00)", "duration_ms": 0},
]

#: The snapshot's recent rows are ``(when, name, status, detail, duration)``.
RECENT = [
    ("2026-01-02T09:00:00+00:00", "Quiet digest", "skipped",
     "skipped: quiet hours (22:00-07:00)", 0),
    ("2026-01-02T06:00:00+00:00", "Nightly backup", "failed",
     "RuntimeError: disk full", 300),
    ("2026-01-02T02:00:00+00:00", "Morning briefing", "ok", "9 tasks today", 1200),
]


@pytest.fixture(autouse=True)
def _kolkata_local(monkeypatch):
    previous = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "Asia/Kolkata")
    time_module.tzset()
    yield
    if previous is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = previous
    time_module.tzset()


@pytest.fixture(autouse=True)
def _temp_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))


def seed(path, jobs=JOBS, runs=RUNS) -> Path:
    """Create ``path`` with the scheduler's own schema and the given rows."""
    conn = sqlite3.connect(path)
    try:
        conn.executescript(scheduler.SCHEMA)
        for job in jobs:
            row = {**JOB_DEFAULTS, **job}
            conn.execute(
                f"INSERT INTO jobs ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})",
                tuple(row.values()),
            )
        for run in runs:
            row = {**RUN_DEFAULTS, **run}
            conn.execute(
                f"INSERT INTO runs ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})",
                tuple(row.values()),
            )
        conn.commit()
    finally:
        conn.close()
    return Path(path)


@pytest.fixture()
def db_path(tmp_path):
    return seed(tmp_path / "scheduler.db")


def make_page(db_path=None, provider=None, language="en"):
    page = hud_jobs.build_page(
        QWidget(), provider=provider, db_path=db_path or "unused.db", language=language
    )
    page.resize(1200, 720)
    return page


def show_page(page, app, predicate, timeout_s=5.0):
    page.show()
    assert pump(app, predicate, timeout_s=timeout_s)
    return page


def chip_text(page, row: int) -> str:
    holder = page.table.cellWidget(row, hud_jobs.COL_ENABLED)
    return holder.findChild(QLabel).text()


# -- palette -----------------------------------------------------------------


def test_no_colour_literal_in_the_page():
    offenders = [
        f"{number}: {line.strip()}"
        for number, line in enumerate((UI / "hud_jobs.py").read_text().splitlines(), 1)
        if HEX.search(line)
    ]
    assert offenders == []


class _Host(QWidget):
    """A window stub with the resolved theme name ``desktop_qt`` keeps."""

    def __init__(self, theme: str):
        super().__init__()
        self._theme_name = theme


def test_page_paints_and_styles_from_its_own_theme(qapp):
    previous = design.active_theme()
    try:
        design.set_active("dark")
        page = make_page(provider=lambda: {})
        page.show()
        pump(qapp)
        page.apply_theme("dark")
        dark = corner_lightness(page)
        assert design.HUD["cyan"] in page.styleSheet()
        assert design.HUD_LIGHT["cyan"] not in page.styleSheet()
        page.apply_theme("light")
        light = corner_lightness(page)
        assert dark < 60.0, dark
        assert light > 180.0, light
        assert light - dark > 100.0, (dark, light)
        assert design.HUD_LIGHT["cyan"] in page.styleSheet()
        assert design.HUD["cyan"] not in page.styleSheet()
        page.hide()
        page.deleteLater()
    finally:
        design.set_active(previous)


def test_show_follows_the_window_theme_switch(qapp):
    previous = design.active_theme()
    host = _Host("dark")
    try:
        design.set_active("dark")
        page = hud_jobs.build_page(host, provider=lambda: {}, db_path="unused.db")
        page.resize(1200, 720)
        page.show()
        pump(qapp)
        assert design.HUD["cyan"] in page.styleSheet()
        assert corner_lightness(page) < 60.0
        host._theme_name = "light"
        page.hide()
        page.show()
        pump(qapp)
        assert design.HUD_LIGHT["cyan"] in page.styleSheet()
        assert design.HUD["cyan"] not in page.styleSheet()
        assert corner_lightness(page) > 180.0
        page.hide()
        page.deleteLater()
    finally:
        design.set_active(previous)


# -- formatting --------------------------------------------------------------


def test_formatting_helpers_are_plain():
    assert hud_jobs.time_text("") == hud_jobs.DASH
    assert hud_jobs.time_text("not a time") == hud_jobs.DASH
    assert hud_jobs.time_text("2026-01-02T02:00:00+00:00") == "07:30"
    assert hud_jobs.time_text("2026-01-02T02:00:00+00:00", with_day=True) == "Fri 02 Jan · 07:30"
    assert hud_jobs.duration_text(300) == "300 ms"
    assert hud_jobs.duration_text(1200) == "1.2 s"
    assert hud_jobs.duration_text(None) == hud_jobs.DASH
    assert hud_jobs.status_text("failed", "en") == "failed"
    assert hud_jobs.status_text("custom", "en") == "custom"
    assert hud_jobs.status_role("ok") == "teal"
    assert hud_jobs.status_role("failed") == "amber"
    assert hud_jobs.status_role("skipped") == "dim"


# -- the page ----------------------------------------------------------------


def test_summary_tiles_and_jobs_table(qapp, db_path):
    page = make_page(db_path)
    show_page(page, qapp, lambda: page.table.rowCount() == 3)
    try:
        assert {key: stat.value_text() for key, stat in page.tiles.items()} == {
            "jobs": "3",
            "enabled": "2",
            "success": "1",
            "failure": "1",
            "skipped": "1",
            "failing": "1",
        }
        assert page.jobs_count.text() == "3"
        assert page.table.rowCount() == 3
        names = [page.table.item(row, hud_jobs.COL_NAME).text() for row in range(3)]
        assert names == ["Morning briefing", "Nightly backup", "Quiet digest"]
        assert page.table.item(0, hud_jobs.COL_WHAT).text().startswith("Summarise today's calendar")
        assert page.table.item(0, hud_jobs.COL_SCHEDULE).text() == "Every day at 7:00 am (UTC)"
        assert page.table.item(0, hud_jobs.COL_NEXT).text() == "Fri 02 Jan · 07:30"
        assert page.table.item(0, hud_jobs.COL_LAST).text() == "Fri 02 Jan · 07:30"
        assert page.table.item(0, hud_jobs.COL_STATUS).text() == "ok"
        assert page.table.item(1, hud_jobs.COL_STATUS).text() == "failed"
        assert page.table.item(0, hud_jobs.COL_ERROR).text() == hud_jobs.DASH
        assert page.table.item(1, hud_jobs.COL_ERROR).text() == "RuntimeError: disk full"
        assert page.jobs_empty.isVisible() is False
        assert page.updated.text() == i18n.t("hudjobs.updated", "en")
    finally:
        page.hide()
        page.deleteLater()


def test_enabled_chip_and_error_tooltip(qapp, db_path):
    page = make_page(db_path)
    show_page(page, qapp, lambda: page.table.rowCount() == 3)
    try:
        assert chip_text(page, 0) == "ON"
        assert chip_text(page, 1) == "OFF"
        enabled_chip = page.table.cellWidget(0, hud_jobs.COL_ENABLED).findChild(QLabel)
        paused_chip = page.table.cellWidget(1, hud_jobs.COL_ENABLED).findChild(QLabel)
        assert enabled_chip.property("online") == "true"
        assert paused_chip.property("online") == "false"
        # the last error is readable from the row, not only as a tooltip
        assert page.table.item(1, hud_jobs.COL_ERROR).toolTip() == "RuntimeError: disk full"
    finally:
        page.hide()
        page.deleteLater()


def test_recent_runs_are_newest_first(qapp, db_path):
    page = make_page(db_path)
    show_page(page, qapp, lambda: page.recent_list.count() == 3)
    try:
        texts = [page.recent_list.item(row).text() for row in range(3)]
        assert "Quiet digest" in texts[0] and "skipped" in texts[0]
        assert "Nightly backup" in texts[1] and "failed" in texts[1]
        assert "Morning briefing" in texts[2] and "ok" in texts[2]
        assert "1.2 s" in texts[2] and "9 tasks today" in texts[2]
        assert "300 ms" in texts[1] and "RuntimeError: disk full" in texts[1]
        assert page.recent_count.text() == "3"
        assert page.recent_empty.isVisible() is False
    finally:
        page.hide()
        page.deleteLater()


def test_failing_panel_lists_the_failed_job(qapp, db_path):
    page = make_page(db_path)
    show_page(page, qapp, lambda: page.failing_list.count() == 1)
    try:
        assert "Nightly backup" in page.failing_list.item(0).text()
        assert "RuntimeError: disk full" in page.failing_list.item(0).text()
        assert page.failing_list.item(0).toolTip() == "RuntimeError: disk full"
        assert page.failing_count.text() == "1"
        assert page.failing_empty.isVisible() is False
    finally:
        page.hide()
        page.deleteLater()


def test_missing_database_shows_a_hint(qapp, tmp_path):
    page = make_page(tmp_path / "no-such-scheduler.db")
    show_page(page, qapp, page.hint.isVisible)
    try:
        assert page.hint.text() == i18n.t("hudjobs.missing", "en")
        assert page.error_label.isVisible() is False
        assert page.table.rowCount() == 0
        assert page.jobs_empty.isVisible() is True
        assert page.jobs_empty.text() == "Nothing scheduled yet. Ask your assistant to do something daily or weekly."
        assert {key: stat.value_text() for key, stat in page.tiles.items()} == {
            "jobs": "0",
            "enabled": "0",
            "success": "0",
            "failure": "0",
            "skipped": "0",
            "failing": "0",
        }
    finally:
        page.hide()
        page.deleteLater()


def test_a_raising_provider_is_a_plain_line(qapp):
    def boom():
        raise RuntimeError("scheduler exploded")

    page = make_page(provider=boom)
    page.show()
    assert pump(qapp, page.error_label.isVisible, timeout_s=4.0)
    try:
        text = page.error_label.text()
        assert text.startswith("Scheduler unavailable: RuntimeError: scheduler exploded")
        assert "Traceback" not in text
        assert page.table.rowCount() == 0
        assert page.updated.text() == hud_jobs.DASH
    finally:
        page.hide()
        page.deleteLater()


def test_injected_provider_shape_is_accepted(qapp):
    fake = {
        "db_path": "fake.db",
        "jobs": [
            {
                "name": "Fake job",
                "what": "Does a fake thing.",
                "schedule": "hourly",
                "enabled": True,
                "next_run_at": "2026-01-02T02:00:00+00:00",
                "last_run_at": "2026-01-02T01:00:00+00:00",
                "last_status": "ok",
                "last_error": "",
            }
        ],
        "summary": {"jobs": 1, "enabled": 1, "success": 4, "failure": 0, "skipped": 0, "failing": 0},
        "recent": [("2026-01-02T01:00:00+00:00", "Fake job", "ok", "done", 400)],
        "reason": "",
        "corrupt_rows": 0,
    }
    page = make_page(provider=lambda: fake)
    show_page(page, qapp, lambda: page.table.rowCount() == 1)
    try:
        assert page.tiles["jobs"].value_text() == "1"
        assert page.tiles["success"].value_text() == "4"
        assert page.table.item(0, hud_jobs.COL_NAME).text() == "Fake job"
        assert page.recent_list.count() == 1 and "done" in page.recent_list.item(0).text()
    finally:
        page.hide()
        page.deleteLater()


def test_the_table_caps_long_lists_and_says_so(qapp, tmp_path):
    jobs = [
        {
            "id": f"job-{index:03d}",
            "name": f"Job {index:03d}",
            "prompt": "Do a thing.",
            "schedule": "daily",
        }
        for index in range(hud_jobs.TABLE_CAP + 10)
    ]
    db = seed(tmp_path / "many.db", jobs=jobs, runs=[])
    page = make_page(db)
    show_page(page, qapp, lambda: page.table.rowCount() == hud_jobs.TABLE_CAP)
    try:
        assert page.table.rowCount() == hud_jobs.TABLE_CAP < DASHBOARD_CAP
        assert page.cap_note.isVisible() is True
        assert page.cap_note.text() == f"Showing first {hud_jobs.TABLE_CAP} of {len(jobs)}"
    finally:
        page.hide()
        page.deleteLater()


def test_the_page_never_writes_the_database(qapp, db_path):
    before = hashlib.sha256(db_path.read_bytes()).hexdigest()
    page = make_page(db_path)
    show_page(page, qapp, lambda: page.table.rowCount() == 3)
    page.refresh()
    assert pump(qapp, lambda: not page._busy, timeout_s=4.0)
    page.hide()
    page.deleteLater()
    pump(qapp)
    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before


# -- language and accessibility ----------------------------------------------


def test_hi_en_translates_headings_headers_and_hint(qapp, db_path):
    page = make_page(db_path, language="hi_en")
    show_page(page, qapp, lambda: page.table.rowCount() == 3)
    try:
        assert page.brand.text() == i18n.t("hudjobs.title", "hi_en")
        assert page.tiles["jobs"].caption_text() == i18n.t("hudjobs.tile.jobs", "hi_en")
        assert page.table.horizontalHeaderItem(0).text() == i18n.t("hudjobs.col.name", "hi_en")
        assert page.table.horizontalHeaderItem(4).text() == i18n.t("hudjobs.col.next", "hi_en")
        assert chip_text(page, 0) == i18n.t("hudjobs.on", "hi_en")
        assert page.refresh_button.text() == i18n.t("hudjobs.refresh", "hi_en")
        page.set_language("en")
        assert page.brand.text() == "SCHEDULER"
        assert page.table.horizontalHeaderItem(0).text() == "Job"
        assert chip_text(page, 0) == "ON"
    finally:
        page.hide()
        page.deleteLater()


def test_hi_en_translates_the_missing_database_hint(qapp, tmp_path):
    page = make_page(tmp_path / "missing.db", language="hi_en")
    show_page(page, qapp, page.hint.isVisible)
    try:
        assert page.hint.text() == i18n.t("hudjobs.missing", "hi_en")
        assert page.jobs_empty.text() == i18n.t("hudjobs.empty_jobs", "hi_en")
    finally:
        page.hide()
        page.deleteLater()


def test_every_control_has_an_accessible_name(qapp, db_path):
    page = make_page(db_path)
    show_page(page, qapp, lambda: page.table.rowCount() == 3)
    try:
        assert a11y.apply_names(page) == []
        assert page.accessibleName() == i18n.t("hudjobs.name.page", "en")
        assert page.table.accessibleName() == i18n.t("hudjobs.name.table", "en")
        assert page.recent_list.accessibleName() == i18n.t("hudjobs.name.recent", "en")
        assert page.failing_list.accessibleName() == i18n.t("hudjobs.name.failing", "en")
        assert page.refresh_button.accessibleName() == i18n.t("hudjobs.name.refresh", "en")
    finally:
        page.hide()
        page.deleteLater()


def test_the_refresh_timer_stops_when_hidden(qapp, db_path):
    page = make_page(db_path)
    show_page(page, qapp, lambda: page.table.rowCount() == 3)
    assert page._refresh_timer.isActive()
    page.hide()
    pump(qapp)
    assert not page._refresh_timer.isActive()
    page.deleteLater()


# -- search (row 2504) -------------------------------------------------------


def search_for(page, text):
    """Type into the shared field and deliver the query at once (no debounce wait)."""
    page.search.set_text(text, notify=True)
    return page


def fake_payload(jobs=None, recent=None):
    jobs = JOBS if jobs is None else jobs
    recent = RECENT if recent is None else recent
    return {
        "db_path": "fake.db",
        "jobs": jobs,
        "recent": recent,
        "summary": {
            "jobs": len(jobs), "enabled": len(jobs), "success": 1,
            "failure": 1, "skipped": 1, "failing": 1,
        },
        "reason": "",
        "corrupt_rows": 0,
    }


def job(name, what="Do a thing.", schedule="daily", status="ok", **extra):
    row = {
        "name": name, "what": what, "schedule": schedule, "enabled": True,
        "next_run_at": "2026-01-02T02:00:00+00:00",
        "last_run_at": "2026-01-02T02:00:00+00:00",
        "last_status": status, "last_error": "",
    }
    row.update(extra)
    return row


def test_search_filters_job_rows_and_recent_runs(qapp):
    page = make_page(provider=lambda: fake_payload())
    show_page(page, qapp, lambda: page.table.rowCount() == 3)
    try:
        search_for(page, "backup")
        assert page.table.rowCount() == 1
        assert page.table.item(0, hud_jobs.COL_NAME).text() == "Nightly backup"
        assert page.recent_list.count() == 1
        assert "Nightly backup" in page.recent_list.item(0).text()
        assert page.search_note.isHidden()

        search_for(page, "quiet")  # the digest job and its run
        assert page.table.rowCount() == 1
        assert page.table.item(0, hud_jobs.COL_NAME).text() == "Quiet digest"
        assert page.recent_list.count() == 1
        assert "Quiet digest" in page.recent_list.item(0).text()

        search_for(page, "")
        assert page.table.rowCount() == 3
        assert page.recent_list.count() == 3
        assert page.search_note.isHidden()
    finally:
        page.hide()
        page.deleteLater()


def test_search_keeps_the_summary_and_failing_panel(qapp):
    page = make_page(provider=lambda: fake_payload())
    show_page(page, qapp, lambda: page.table.rowCount() == 3)
    try:
        search_for(page, "backup")
        # The table and recent runs are the filtered views; the tiles and the
        # failing panel still describe the snapshot.
        assert page.jobs_count.text() == "3"
        assert page.tiles["jobs"].value_text() == "3"
        assert page.failing_list.count() == 1
        assert page.failing_count.text() == "1"
    finally:
        page.hide()
        page.deleteLater()


def test_no_match_shows_one_plain_line_and_clearing_restores(qapp):
    page = make_page(provider=lambda: fake_payload())
    show_page(page, qapp, lambda: page.table.rowCount() == 3)
    try:
        search_for(page, "zzzz")
        assert page.table.rowCount() == 0
        assert page.recent_list.count() == 0
        assert page.search_note.text() == "No matches for zzzz."
        assert not page.search_note.isHidden()
        assert page.jobs_empty.isHidden()  # the data is not empty
        assert page.recent_empty.isHidden()

        search_for(page, "")
        assert page.table.rowCount() == 3
        assert page.recent_list.count() == 3
        assert page.search_note.isHidden()
    finally:
        page.hide()
        page.deleteLater()


def test_search_never_reads_the_provider(qapp):
    calls = []

    def provider():
        calls.append(1)
        return fake_payload()

    page = make_page(provider=provider)
    show_page(page, qapp, lambda: page.table.rowCount() == 3)
    before = len(calls)
    try:
        search_for(page, "backup")
        search_for(page, "zzzz")
        search_for(page, "")
        assert len(calls) == before  # filtering only re-renders the last snapshot
    finally:
        page.hide()
        page.deleteLater()


def test_search_matches_hinglish_and_devanagari(qapp):
    jobs = [
        job("Yaar dost kahan hai"),
        job("\u0926\u094b\u0938\u094d\u0924 \u0915\u0939\u093e\u0901"),
    ]
    page = make_page(provider=lambda: fake_payload(jobs=jobs, recent=[]))
    show_page(page, qapp, lambda: page.table.rowCount() == 2)
    try:
        search_for(page, "dost")
        assert page.table.rowCount() == 1
        assert page.table.item(0, hud_jobs.COL_NAME).text() == "Yaar dost kahan hai"

        search_for(page, "\u0915\u0939\u093e\u0901")
        assert page.table.rowCount() == 1
        assert page.table.item(0, hud_jobs.COL_NAME).text() == "\u0926\u094b\u0938\u094d\u0924 \u0915\u0939\u093e\u0901"
    finally:
        page.hide()
        page.deleteLater()


def test_search_field_is_named_for_a_screen_reader(qapp):
    page = make_page(provider=lambda: fake_payload())
    show_page(page, qapp, lambda: page.table.rowCount() == 3)
    try:
        assert page.search.edit.placeholderText() == "Search jobs\u2026"
        assert page.search.accessibleName() == "Search jobs"
        assert page.search.edit.accessibleName() == "Search jobs"
        assert "Clear Search jobs" == page.search.clear_button.accessibleName()
        assert a11y.apply_names(page) == []
    finally:
        page.hide()
        page.deleteLater()
