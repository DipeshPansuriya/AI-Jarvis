"""Battery, disk and load alerts show a silent banner: no sound, no speech, same limits as before."""

from __future__ import annotations

from datetime import datetime, timezone

from jarvis import proactive, reminders

RAW = {
    "app": {"name": "Friday"},
    "proactive": {"enabled": True, "alerts": {"enabled": True},
                  "quiet_hours": {"enabled": True, "start": "22:00", "end": "07:00"}},
}


def engine(tmp_path, banners):
    raw = {**RAW, "proactive": {**RAW["proactive"], "state_path": str(tmp_path / "s.json")}}
    eng = proactive.from_config(raw, tz=timezone.utc, banner=banners.append)
    eng.run = lambda *a, **k: type("R", (), {"returncode": 0, "stdout": "Now drawing from 'Battery Power'\n 9%; discharging;"})()
    eng.disk_usage = lambda _p: type("U", (), {"free": 10**12})()
    eng.loadavg, eng.cpu_count = lambda: (0.1, 0.1, 0.1), lambda: 8
    return eng


def test_an_alert_shows_one_banner_and_is_never_spoken(tmp_path):
    banners = []
    eng = engine(tmp_path, banners)
    noon = datetime(2026, 1, 5, 12, 0, tzinfo=timezone.utc)
    (event,) = eng._maybe_alerts(noon)
    assert banners == [event.text] and event.speak is False
    assert eng._maybe_alerts(noon.replace(minute=10)) == [] and len(banners) == 1  # cool-down


def test_quiet_hours_show_no_banner(tmp_path):
    banners = []
    assert engine(tmp_path, banners)._maybe_alerts(datetime(2026, 1, 5, 23, 0, tzinfo=timezone.utc)) == []
    assert banners == []


def test_the_banner_is_silent_and_carries_the_assistant_name(monkeypatch):
    calls = []
    monkeypatch.setattr(reminders.sys, "platform", "darwin")
    monkeypatch.setattr(reminders.subprocess, "run", lambda argv, **kw: calls.append(argv))
    proactive.silent_banner(RAW)("Battery is at 9 percent.")
    (argv,) = calls
    assert argv[-2:] == ["Battery is at 9 percent.", "Friday alert"]
    assert not any("sound" in part for part in argv)


def test_alerts_stay_off_by_default():
    from jarvis.config import JarvisConfig

    section = JarvisConfig.load("config/jarvis.yaml").raw["proactive"]
    assert not section["enabled"] and not section["alerts"]["enabled"]
