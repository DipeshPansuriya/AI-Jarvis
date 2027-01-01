"""Code review 2026-12-24, HUD quick actions (H6, L1). No real calendar or store."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

from jarvis import calendar as jcal
from jarvis.reminders import ReminderStore
from jarvis.ui.hud_command import HudCommandPage


def page(raw):
    return SimpleNamespace(_config=lambda: SimpleNamespace(raw=raw))


def test_h6_the_add_event_quick_action_sends_local_aware_times(monkeypatch):
    requests = []

    class Manager:
        def __init__(self, backend, add_event_enabled):
            pass

        def add_event(self, request):
            requests.append(request)
            return SimpleNamespace(title=request.title, calendar="")

    monkeypatch.setattr(jcal, "build_calendar_backend", lambda _cfg: object())
    monkeypatch.setattr(jcal, "CalendarManager", Manager)
    start, end = datetime(2027, 1, 5, 10, 0), datetime(2027, 1, 5, 11, 0)  # what the dialog returns
    out = HudCommandPage._default_event(
        page({"calendar": {"add_event": True}}),
        {"title": "Review", "start": start, "end": end, "calendar": "(primary)"},
    )
    assert "Review" in out
    assert requests[0].start.utcoffset() is not None and requests[0].end.utcoffset() is not None
    assert requests[0].start.replace(tzinfo=None) == start  # same wall-clock time


def test_l1_the_reminder_quick_action_uses_the_configured_store(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    db = tmp_path / "custom.db"
    HudCommandPage._default_reminder(
        page({"tools": {"reminders_db": str(db)}}),
        {"text": "stretch", "fire_at": datetime(2027, 1, 5, 10, 0)},
    )
    assert db.exists()
    assert [r.text for r in ReminderStore(db).list_pending()] == ["stretch"]
