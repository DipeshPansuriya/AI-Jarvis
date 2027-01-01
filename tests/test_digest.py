"""Row 2491: daily brief sections and the done-in-past summary.

All pure functions: timestamps and ``now`` are injected, nothing reads the
clock, the network or the user's home directory.
"""

from datetime import date, datetime, timedelta, timezone

from jarvis.digest import DailyDigest, done_in_past, format_text

UTC = timezone.utc
IST = timezone(timedelta(hours=5, minutes=30))
NOW = datetime(2026, 12, 19, 9, 0, tzinfo=UTC)


def _iso(hours: int = 0, day: int = 19) -> str:
    return f"2026-12-{day:02d}T{hours:02d}:00:00+00:00"


def _calendar(n: int = 8) -> list[dict]:
    return [
        {"title": f"Event {i}", "start": _iso(hours=10 + i)} for i in range(n)
    ]


def _due_tasks(n: int = 8) -> list[dict]:
    return [
        {"title": f"Due {i}", "status": "todo", "due_utc": _iso(hours=12 + i)}
        for i in range(n)
    ]


def _overdue_tasks(n: int = 8) -> list[dict]:
    return [
        {"title": f"Late {i}", "status": "todo", "due_utc": _iso(hours=i, day=17)}
        for i in range(n)
    ]


def _failed_jobs(n: int = 8) -> list[dict]:
    return [
        {
            "name": f"Job {i}",
            "last_status": "failed",
            "last_error": f"boom {i}",
            "last_run_at": _iso(hours=1 + i),
        }
        for i in range(n)
    ]


def _projects(n: int = 8) -> list[dict]:
    return [{"name": f"Project {i}", "open_count": i} for i in range(n)]


def _memory(n: int = 8) -> list[dict]:
    return [{"text": f"Fact {i}", "source": "notes"} for i in range(n)]


# ------------------------------------------------------------------ full brief


def test_build_returns_every_section_in_order_with_caps():
    cal = [
        {"title": "Standup", "start": _iso(hours=10)},
        {"title": "Already happened", "start": _iso(hours=8)},
        {"title": "Review", "start": _iso(hours=11)},
    ]
    tasks = [
        {"title": "Ship digest", "status": "todo", "due_utc": _iso(hours=12)},
        {"title": "Old miss", "status": "todo", "due_utc": _iso(hours=8, day=18)},
        {"title": "Finished", "status": "done", "due_utc": _iso(hours=13)},
    ]
    jobs = [
        {"name": "Backup", "last_status": "failed", "last_error": "disk full",
         "last_run_at": _iso(hours=7)},
        {"name": "Sync", "last_status": "ok", "last_run_at": _iso(hours=8)},
    ]

    d = DailyDigest(now=NOW).build(
        calendar=cal,
        tasks=tasks,
        jobs=jobs,
        projects=[{"name": "HUD 8", "open_count": 4}],
        memory=[{"text": "prefers terse briefs", "source": "profile"}],
    )

    assert list(d) == [
        "calendar", "tasks_due", "tasks_overdue", "jobs_failed",
        "jobs_recent", "projects_open", "memory_hits",
    ]
    assert [e["title"] for e in d["calendar"]] == ["Standup", "Review"]
    assert [t["title"] for t in d["tasks_due"]] == ["Ship digest"]
    assert [t["title"] for t in d["tasks_overdue"]] == ["Old miss"]
    assert [j["name"] for j in d["jobs_failed"]] == ["Backup"]
    assert [j["name"] for j in d["jobs_recent"]] == ["Sync", "Backup"]
    assert d["projects_open"] == [{"name": "HUD 8", "open": 4}]
    assert d["memory_hits"] == [{"text": "prefers terse briefs", "source": "profile"}]


def test_caps_and_ordering():
    d = DailyDigest(now=NOW).build(
        calendar=_calendar(8),
        tasks=_due_tasks(8) + _overdue_tasks(8),
        jobs=_failed_jobs(8),
        projects=_projects(8),
        memory=_memory(8),
    )

    assert len(d["calendar"]) == 5
    assert [e["title"] for e in d["calendar"]] == [f"Event {i}" for i in range(5)]

    assert len(d["tasks_due"]) == 5
    assert [t["title"] for t in d["tasks_due"]] == [f"Due {i}" for i in range(5)]

    assert len(d["tasks_overdue"]) == 5
    assert [t["title"] for t in d["tasks_overdue"]] == [f"Late {i}" for i in range(5)]

    assert len(d["jobs_failed"]) == 5
    # newest failure first
    assert [j["name"] for j in d["jobs_failed"]] == [f"Job {i}" for i in range(7, 2, -1)]

    assert len(d["jobs_recent"]) == 3
    assert [j["name"] for j in d["jobs_recent"]] == ["Job 7", "Job 6", "Job 5"]

    assert len(d["projects_open"]) == 5
    assert [p["open"] for p in d["projects_open"]] == [7, 6, 5, 4, 3]

    assert len(d["memory_hits"]) == 3
    assert [m["text"] for m in d["memory_hits"]] == ["Fact 0", "Fact 1", "Fact 2"]


def test_zero_open_projects_are_not_open():
    d = DailyDigest(now=NOW).build(projects=[{"name": "Idle", "open_count": 0}])
    assert d["projects_open"] == []


def test_empty_build_has_all_sections_empty():
    d = DailyDigest(now=NOW).build()
    assert set(d) == {
        "calendar", "tasks_due", "tasks_overdue", "jobs_failed",
        "jobs_recent", "projects_open", "memory_hits",
    }
    assert all(v == [] for v in d.values())


def test_accepts_task_and_job_objects():
    from jarvis.scheduler import Job
    from jarvis.tasks import Task

    d = DailyDigest(now=NOW).build(
        tasks=[Task(id=1, title="Object task", due_utc=_iso(hours=12))],
        jobs=[Job(id="j1", name="Object job", prompt="", schedule="daily 07:00",
                  last_status="failed", last_error="nope", last_run_at=_iso(hours=6))],
    )
    assert [t["title"] for t in d["tasks_due"]] == ["Object task"]
    assert [j["name"] for j in d["jobs_failed"]] == ["Object job"]


def test_a_recovered_job_is_not_failed():
    d = DailyDigest(now=NOW).build(jobs=[{
        "name": "Sync", "last_status": "ok", "last_error": "old transient",
        "last_run_at": _iso(hours=8),
    }])
    assert d["jobs_failed"] == []
    assert [j["name"] for j in d["jobs_recent"]] == ["Sync"]


def test_bad_item_types_never_raise():
    d = DailyDigest(now=NOW).build(
        calendar=[None, "junk", 3, {"title": None}],
        tasks=[None, 4, {"title": "No due"}],
        jobs=[object(), {"name": None}],
        projects=[None, {"name": "Broken", "open_count": "many"}],
        memory=[None, {"text": None}],
    )
    assert all(isinstance(d[k], list) for k in d)
    assert d["calendar"] == []
    assert d["tasks_due"] == [] and d["tasks_overdue"] == []
    assert d["jobs_failed"] == [] and d["jobs_recent"] == []
    assert d["projects_open"] == []
    assert d["memory_hits"] == []


# ------------------------------------------------------------------ format_text


def test_format_text_has_greeting_headers_and_nothing_lines():
    text = format_text(DailyDigest(now=NOW).build())
    lines = text.splitlines()

    assert lines[0] == "Good morning"
    for header in ("Calendar", "Tasks due", "Tasks overdue", "Jobs failed",
                   "Recent jobs", "Open projects", "Memory"):
        assert any(line == header or line.startswith(f"{header}:") for line in lines)
    assert text.count("nothing") == 7


def test_format_text_full_brief_bullets():
    d = DailyDigest(now=NOW).build(
        calendar=[{"title": "Standup", "start": _iso(hours=10)}],
        tasks=[{"title": "Ship digest", "status": "todo", "due_utc": _iso(hours=12)}],
        projects=[{"name": "HUD 8", "open_count": 4}],
        memory=[{"text": "prefers terse briefs", "source": "profile"}],
    )
    text = format_text(d, max_lines=40)

    assert "Standup" in text
    assert "Ship digest" in text
    assert "HUD 8" in text and "4 open" in text
    assert "prefers terse briefs" in text
    bullets = [line for line in text.splitlines() if line.lstrip().startswith("- ")]
    assert len(bullets) == 4


def test_format_text_caps_every_line_at_140_chars():
    long = "x" * 400
    d = DailyDigest(now=NOW).build(
        calendar=[{"title": long, "start": _iso(hours=10)}],
        memory=[{"text": long, "source": long}],
    )
    text = format_text(d, max_lines=40)

    assert text.splitlines()
    assert all(len(line) <= 140 for line in text.splitlines())
    assert "…" in text


def test_format_text_respects_max_lines():
    d = DailyDigest(now=NOW).build(
        calendar=_calendar(5),
        tasks=_due_tasks(5),
        memory=_memory(3),
    )
    assert len(format_text(d, max_lines=5).splitlines()) <= 5
    assert len(format_text(d, max_lines=14).splitlines()) <= 14
    assert format_text(d, max_lines=1).splitlines() == ["Good morning"]


def test_format_text_never_raises_on_bad_input():
    for bad in (None, [], "junk", 42, {"calendar": "not-a-list"},
                {"tasks_due": [None, 3, "x"]}, {"jobs_failed": {"a": 1}}):
        text = format_text(bad)
        assert isinstance(text, str) and text

    assert isinstance(format_text(None, max_lines=None), str)
    assert isinstance(format_text(None, max_lines="nope"), str)
    assert isinstance(format_text(None, max_lines=-3), str)


def test_format_text_accepts_partial_digest():
    text = format_text({"calendar": [{"title": "Only this", "when": _iso(hours=10)}]})
    assert "Only this" in text
    assert text.count("nothing") == 6


# ---------------------------------------------------------------- done_in_past

NOW_DONE = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)


def test_done_in_past_groups_and_sorts_newest_first():
    items = [
        {"title": "A", "done_at": "2026-12-19T09:00:00+00:00", "owner": "me"},
        {"title": "B", "done_at": "2026-12-19T10:00:00+00:00", "owner": "you"},
        {"title": "C", "done_at": "2026-12-18T10:00:00+00:00", "owner": "me"},
        {"title": "D", "done_at": "2026-12-13T10:00:00+00:00", "owner": "me"},
    ]
    out = done_in_past(items, days=7, now=NOW_DONE)

    assert out["total"] == 4
    assert [day for day, _, _ in out["days"]] == [
        date(2026, 12, 19), date(2026, 12, 18), date(2026, 12, 13),
    ]
    today, count, shown = out["days"][0]
    assert (today, count) == (date(2026, 12, 19), 2)
    assert [i["title"] for i in shown] == ["B", "A"]
    assert shown[0]["owner"] == "you"
    assert out["days"][1][1] == 1


def test_done_in_past_window_excludes_older_and_future():
    items = [
        {"title": "edge", "done_at": "2026-12-13T00:00:00+00:00"},
        {"title": "too old", "done_at": "2026-12-12T23:59:59+00:00"},
        {"title": "future", "done_at": "2026-12-19T12:00:01+00:00"},
    ]
    out = done_in_past(items, days=7, now=NOW_DONE)

    assert out["total"] == 1
    assert out["days"][0][0] == date(2026, 12, 13)


def test_done_in_past_days_one_is_today_only():
    items = [
        {"title": "today", "done_at": "2026-12-19T01:00:00+00:00"},
        {"title": "yesterday", "done_at": "2026-12-18T23:00:00+00:00"},
    ]
    out = done_in_past(items, days=1, now=NOW_DONE)
    assert out == {"days": [(date(2026, 12, 19), 1, [{"title": "today",
                                                      "done_at": "2026-12-19T01:00:00+00:00",
                                                      "owner": ""}])],
                   "total": 1}


def test_done_in_past_ignores_malformed_entries():
    items = [
        {"title": "ok", "done_at": "2026-12-19T09:00:00Z"},
        {"title": "bad", "done_at": "yesterday-ish"},
        {"title": "missing"},
        None,
        "junk",
        {"title": "bad type", "done_at": object()},
    ]
    out = done_in_past(items, days=7, now=NOW_DONE)
    assert out["total"] == 1
    assert out["days"][0][2][0]["title"] == "ok"


def test_done_in_past_caps_items_per_day_but_counts_all():
    items = [
        {"title": f"T{i}", "done_at": f"2026-12-19T0{i}:00:00+00:00", "owner": ""}
        for i in range(7)
    ]
    out = done_in_past(items, days=7, now=NOW_DONE)
    _, count, shown = out["days"][0]
    assert count == 7
    assert out["total"] == 7
    assert len(shown) == 5
    assert shown[0]["title"] == "T6"


def test_done_in_past_bad_arguments_return_empty():
    assert done_in_past(None, days=7, now=NOW_DONE) == {"days": [], "total": 0}
    assert done_in_past([], days=0, now=NOW_DONE) == {"days": [], "total": 0}
    assert done_in_past([], days="x", now=NOW_DONE) == {"days": [], "total": 0}
    assert done_in_past([], days=7, now=None) is not None


def test_done_in_past_uses_now_timezone_for_day_boundaries():
    now_ist = datetime(2026, 12, 19, 9, 0, tzinfo=IST)
    items = [{"title": "late UTC", "done_at": "2026-12-18T20:00:00+00:00"}]
    out = done_in_past(items, days=7, now=now_ist)
    assert out["days"][0][0] == date(2026, 12, 19)


# -------------------------------------------------------------------- no network


def test_no_network(monkeypatch):
    import socket

    def boom(*args, **kwargs):
        raise AssertionError("digest must not touch the network")

    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "create_connection", boom)

    d = DailyDigest(now=NOW).build(calendar=_calendar(2), tasks=_due_tasks(2))
    format_text(d)
    done_in_past([{"title": "x", "done_at": _iso()}], now=NOW)
