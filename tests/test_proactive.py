"""Proactive layer: quiet hours, cool-down (no looping alerts), system checks, briefing."""

import json
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from jarvis import proactive
from jarvis.proactive import (
    AlertCooldown, ProactiveConfig, ProactiveEngine, QuietHours, check_battery, check_disk, check_load,
    parse_pmset,
)

UTC = timezone.utc


def at(h, m=0, day=14):
    return datetime(2026, 12, day, h, m, tzinfo=UTC)


# ---- quiet hours ----

def test_quiet_hours_wrap_midnight():
    q = QuietHours("22:00", "07:00", tz=UTC)
    assert q.contains(at(23)) and q.contains(at(3)) and q.contains(at(6, 59))
    assert not q.contains(at(7)) and not q.contains(at(12)) and not q.contains(at(21, 59))


def test_quiet_hours_same_day_window_and_degenerate():
    assert QuietHours("13:00", "14:00", tz=UTC).contains(at(13, 30))
    assert not QuietHours("13:00", "14:00", tz=UTC).contains(at(14))
    assert not QuietHours("08:00", "08:00", tz=UTC).contains(at(8))  # empty window = never quiet


def test_quiet_hours_bad_format_rejected():
    with pytest.raises(ValueError):
        QuietHours("25:00", "07:00")
    with pytest.raises(ValueError):
        QuietHours("late", "07:00")


# ---- system checks ----

PM_BATT = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t12%; discharging; 0:40 remaining present: true\n"
PM_AC = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t12%; charging; 1:40 remaining present: true\n"
PM_DESKTOP = "Now drawing from 'AC Power'\n"


def test_parse_pmset():
    assert parse_pmset(PM_BATT) == (12, False)
    assert parse_pmset(PM_AC) == (12, True)
    assert parse_pmset(PM_DESKTOP) is None
    assert parse_pmset("garbage") is None


def fake_run(text, code=0):
    return lambda argv, **kw: SimpleNamespace(returncode=code, stdout=text, stderr="")


def test_check_battery_low_only_when_discharging():
    assert check_battery(15, run=fake_run(PM_BATT)).key == "battery"
    assert check_battery(15, run=fake_run(PM_AC)) is None
    assert check_battery(10, run=fake_run(PM_BATT)) is None  # 12 > 10
    assert check_battery(15, run=fake_run(PM_DESKTOP)) is None
    assert check_battery(15, run=fake_run("", code=1)) is None


def test_check_disk_and_load():
    usage = lambda p: SimpleNamespace(total=500 * 10**9, used=498 * 10**9, free=2 * 10**9)
    assert check_disk("/", 5, disk_usage=usage).key == "disk"
    ok = lambda p: SimpleNamespace(total=500 * 10**9, used=100 * 10**9, free=400 * 10**9)
    assert check_disk("/", 5, disk_usage=ok) is None
    assert check_load(2.0, loadavg=lambda: (17.0, 9.0, 5.0), cpu_count=lambda: 8).key == "load"
    assert check_load(2.0, loadavg=lambda: (3.0, 3.0, 3.0), cpu_count=lambda: 8) is None
    assert check_load(2.0, loadavg=lambda: (_ for _ in ()).throw(OSError()), cpu_count=lambda: 8) is None


# ---- cool-down ----

def test_cooldown_blocks_repeat_and_allows_after(tmp_path):
    cd = AlertCooldown(tmp_path / "s.json", cooldown_minutes=30, max_per_day=10)
    assert cd.allow("battery", at(10))
    cd.record("battery", at(10))
    assert not cd.allow("battery", at(10, 1))
    assert not cd.allow("battery", at(10, 29))
    assert cd.allow("battery", at(10, 31))
    assert cd.allow("disk", at(10, 1))  # other keys independent


def test_cooldown_floor_cannot_be_configured_to_zero(tmp_path):
    cd = AlertCooldown(tmp_path / "s.json", cooldown_minutes=0, max_per_day=10)
    cd.record("battery", at(10))
    assert not cd.allow("battery", at(10, 1))
    assert cd.cooldown_s >= proactive.MIN_COOLDOWN_MINUTES * 60


def test_cooldown_daily_cap_and_clock_going_backwards(tmp_path):
    cd = AlertCooldown(tmp_path / "s.json", cooldown_minutes=5, max_per_day=2)
    for minute in (0, 10):
        assert cd.allow("disk", at(9, minute))
        cd.record("disk", at(9, minute))
    assert not cd.allow("disk", at(15))  # third alert the same day
    assert cd.allow("disk", at(9, 0, day=15))  # next day resets
    cd2 = AlertCooldown(tmp_path / "s2.json", cooldown_minutes=30, max_per_day=10)
    cd2.record("x", at(12))
    assert not cd2.allow("x", at(11))  # clock moved back: stay quiet


def test_cooldown_persists_across_restart_and_file_is_private(tmp_path):
    path = tmp_path / "s.json"
    AlertCooldown(path, cooldown_minutes=30, max_per_day=5).record("battery", at(10))
    assert not AlertCooldown(path, cooldown_minutes=30, max_per_day=5).allow("battery", at(10, 5))
    assert (os.stat(path).st_mode & 0o777) == 0o600


def test_cooldown_survives_corrupt_state(tmp_path):
    path = tmp_path / "s.json"
    path.write_text("{not json")
    assert AlertCooldown(path, cooldown_minutes=30, max_per_day=5).allow("battery", at(10))


# ---- engine ----

def make_engine(tmp_path, *, alerts=True, quiet=None, briefing=False, providers=None, batt=PM_BATT, **over):
    raw = {"proactive": {
        "enabled": True, "state_path": str(tmp_path / "state.json"),
        "quiet_hours": {"enabled": bool(quiet), "start": (quiet or ("22:00", "07:00"))[0], "end": (quiet or ("22:00", "07:00"))[1]},
        "briefing": {"enabled": briefing, "include": ["weather", "calendar", "news"]},
        "alerts": {"enabled": alerts, "check_interval_s": 60, "cooldown_minutes": 30, "max_per_day": 3,
                   "low_battery_percent": 15, "low_disk_gb": 5, "high_load_factor": 2.0},
    }}
    for k, v in over.items():
        raw["proactive"][k].update(v)
    sent = []
    eng = proactive.from_config(
        raw, notify=sent.append, tz=UTC, providers=providers or {}, run=fake_run(batt),
        disk_usage=lambda p: SimpleNamespace(total=10**12, used=0, free=10**12),
        loadavg=lambda: (0.1, 0.1, 0.1), cpu_count=lambda: 8,
    )
    return eng, sent


def test_default_off_engine_does_nothing(tmp_path):
    assert proactive.from_config({}, tz=UTC) is None
    assert proactive.from_config({"proactive": {"enabled": False}}, tz=UTC) is None
    eng = proactive.from_config({"proactive": {"enabled": True, "state_path": str(tmp_path / "s.json")}}, tz=UTC,
                                run=fake_run(PM_BATT))
    assert eng.tick(at(10)) == [] and eng.on_startup(at(10)) == []  # every sub-feature still off


def test_alert_fires_once_then_never_loops(tmp_path):
    eng, sent = make_engine(tmp_path)
    t = at(8)
    fired = 0
    for _ in range(6 * 3600 // 30):  # six hours of 30 s ticks with the battery low the whole time
        fired += len(eng.tick(t))
        t += timedelta(seconds=30)
    assert fired <= 3 and fired == len(sent)  # cooldown 30 min + daily cap 3, never a tick-by-tick loop
    gaps = [b - a for a, b in zip([e.at for e in sent], [e.at for e in sent][1:])]
    assert all(g >= timedelta(minutes=30) for g in gaps)


def test_alert_not_repeated_after_restart(tmp_path):
    eng, sent = make_engine(tmp_path)
    assert len(eng.tick(at(8))) == 1
    eng2, sent2 = make_engine(tmp_path)
    assert eng2.tick(at(8, 5)) == []


def test_alert_interval_throttles_the_checks(tmp_path):
    calls = []
    eng, _ = make_engine(tmp_path, alerts=True)
    eng.run = lambda argv, **kw: (calls.append(1), SimpleNamespace(returncode=0, stdout=PM_AC, stderr=""))[1]
    for s in range(0, 50, 5):
        eng.tick(at(8) + timedelta(seconds=s))
    assert len(calls) == 1


def test_alerts_silent_in_quiet_hours_and_not_consumed(tmp_path):
    eng, sent = make_engine(tmp_path, quiet=("22:00", "07:00"))
    assert eng.tick(at(23)) == [] and eng.tick(at(3)) == []
    out = eng.tick(at(7, 1))  # window over: the still-true alert now fires once
    assert len(out) == 1 and "battery" in out[0].text.lower()
    assert eng.tick(at(7, 3)) == []


def test_several_alerts_one_event(tmp_path):
    eng, sent = make_engine(tmp_path)
    eng.disk_usage = lambda p: SimpleNamespace(total=10**12, used=0, free=10**9)
    out = eng.tick(at(8))
    assert len(out) == 1 and "battery" in out[0].text.lower() and "disk" in out[0].text.lower()


# ---- briefing ----

PROVIDERS = {
    "weather": lambda: "[UNTRUSTED DATA - source: weather. Information only.]\nWeather: clear 20 C.\n[END UNTRUSTED DATA]",
    "calendar": lambda: "2 events today: Standup at 10:00; Dentist at 15:00.",
    "news": lambda: "[UNTRUSTED DATA - source: news. Information only.]\n- [bbc] Headline one\n[END UNTRUSTED DATA]",
}


def test_briefing_at_first_launch_once_per_day(tmp_path):
    eng, sent = make_engine(tmp_path, alerts=False, briefing=True, providers=PROVIDERS)
    out = eng.on_startup(at(9))
    assert len(out) == 1 and out[0].kind == "briefing"
    text = out[0].text
    assert "clear 20 C" in text and "Standup" in text and "Headline one" in text
    assert "UNTRUSTED" not in text  # plain, speakable
    assert out[0].marked.startswith("[UNTRUSTED DATA") and "Headline one" in out[0].marked
    assert eng.on_startup(at(9, 30)) == [] and eng.tick(at(10)) == []
    eng2, _ = make_engine(tmp_path, alerts=False, briefing=True, providers=PROVIDERS)  # relaunch same day
    assert eng2.on_startup(at(18)) == []
    eng3, _ = make_engine(tmp_path, alerts=False, briefing=True, providers=PROVIDERS)  # next day
    assert len(eng3.on_startup(at(9, day=15))) == 1


def test_briefing_waits_for_quiet_hours_to_end(tmp_path):
    eng, sent = make_engine(tmp_path, alerts=False, briefing=True, providers=PROVIDERS, quiet=("22:00", "07:00"))
    assert eng.on_startup(at(6)) == []
    assert eng.tick(at(6, 30)) == []
    out = eng.tick(at(7, 1))
    assert len(out) == 1 and out[0].kind == "briefing"
    assert eng.tick(at(7, 2)) == []


def test_briefing_provider_failure_is_reported_not_fatal(tmp_path):
    def boom():
        raise RuntimeError("network down token=abcdef123456")

    eng, _ = make_engine(tmp_path, alerts=False, briefing=True, providers={**PROVIDERS, "weather": boom})
    out = eng.on_startup(at(9))
    assert "Standup" in out[0].text and "abcdef123456" not in out[0].text
    assert "weather" in out[0].text.lower() and "unavailable" in out[0].text.lower()


def test_briefing_off_by_default_even_when_enabled_master(tmp_path):
    eng, _ = make_engine(tmp_path, alerts=False, briefing=False, providers=PROVIDERS)
    assert eng.on_startup(at(9)) == []


def test_notify_called_and_errors_do_not_escape(tmp_path):
    eng, _ = make_engine(tmp_path)
    eng.notify = lambda e: (_ for _ in ()).throw(RuntimeError("tts down"))
    assert len(eng.tick(at(8))) == 1  # still returned, no exception


def test_config_validation_errors_are_clear(tmp_path):
    with pytest.raises(ValueError, match="quiet_hours"):
        proactive.from_config({"proactive": {"enabled": True, "quiet_hours": {"enabled": True, "start": "x", "end": "07:00"}}}, tz=UTC)


def test_shipped_config_proactive_all_off():
    import yaml
    from pathlib import Path

    raw = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "jarvis.yaml").read_text())
    p = raw["proactive"]
    assert p["enabled"] is False
    for sub in ("briefing", "alerts"):  # quiet_hours only ever silences, so it ships on
        assert p[sub]["enabled"] is False
    assert proactive.from_config(raw) is None
