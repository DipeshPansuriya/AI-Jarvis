"""Round-2 review F11, F12, F25: NaN cooldown, bad clocks, shared store, briefing after delivery, logged errors."""

import json
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from jarvis import proactive
from jarvis.proactive import AlertCooldown, StateStore

from tests.test_proactive import PM_BATT, PROVIDERS, at, make_engine

UTC = timezone.utc


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), "nan"])
def test_nan_cooldown_does_not_refire_after_one_second(tmp_path, bad):
    cd = AlertCooldown(tmp_path / "s.json", cooldown_minutes=bad, max_per_day=10)
    assert cd.cooldown_s == cd.cooldown_s and cd.cooldown_s < float("inf")  # finite
    cd.record("battery", at(10))
    assert not cd.allow("battery", at(10, 0) + timedelta(seconds=1))


def test_from_config_rejects_non_finite_numbers(tmp_path):
    raw = {"proactive": {"enabled": True, "state_path": str(tmp_path / "s.json"),
                         "alerts": {"enabled": True, "cooldown_minutes": float("nan")}}}
    with pytest.raises(ValueError, match="finite"):
        proactive.from_config(raw, tz=UTC)
    raw["proactive"]["alerts"] = {"enabled": True, "check_interval_s": float("nan")}
    with pytest.raises(ValueError, match="finite"):
        proactive.from_config(raw, tz=UTC)


def _write(path, last, **extra):
    path.write_text(json.dumps({"alerts": {"battery": {"last": last, "day": "2026-12-14", "count": 1, **extra}}}))


def test_future_last_is_stale_not_blocked_for_30_days(tmp_path):
    path = tmp_path / "s.json"
    _write(path, (at(10) + timedelta(days=30)).isoformat())
    assert AlertCooldown(path, cooldown_minutes=30, max_per_day=5).allow("battery", at(10))


def test_slightly_future_last_still_blocks_within_a_day(tmp_path):
    path = tmp_path / "s.json"
    _write(path, (at(10) + timedelta(minutes=5)).isoformat())
    assert not AlertCooldown(path, cooldown_minutes=30, max_per_day=5).allow("battery", at(10))


def test_naive_timestamp_does_not_raise(tmp_path):
    path = tmp_path / "s.json"
    _write(path, "2026-12-14T09:50:00")
    cd = AlertCooldown(path, cooldown_minutes=30, max_per_day=5)
    assert cd.allow("battery", at(10)) is False  # naive read as UTC, 10 minutes ago: inside the cool-down
    cd.record("battery", at(11))  # and record does not raise either


def test_garbage_count_does_not_raise(tmp_path):
    path = tmp_path / "s.json"
    _write(path, at(8).isoformat(), count="many")
    cd = AlertCooldown(path, cooldown_minutes=30, max_per_day=5)
    cd.allow("battery", at(10))
    cd.record("battery", at(10))


def test_engine_tick_survives_naive_state(tmp_path):
    eng, _ = make_engine(tmp_path)
    _write(tmp_path / "state.json", "2026-12-14T07:00:00")
    eng.tick(at(8))  # must not raise TypeError


def test_cooldown_and_engine_share_one_store(tmp_path):
    eng, _ = make_engine(tmp_path)
    assert eng.cooldown.store is eng.state


def test_briefing_and_alert_updates_do_not_lose_each_other(tmp_path):
    eng, _ = make_engine(tmp_path, briefing=True, providers=PROVIDERS)
    eng.on_startup(at(9))
    eng.tick(at(9, 5))
    data = StateStore(tmp_path / "state.json").load()
    assert data.get("briefing_date") and "battery" in data.get("alerts", {})


def test_briefing_not_marked_done_when_delivery_fails_then_retried(tmp_path):
    eng, _ = make_engine(tmp_path, alerts=False, briefing=True, providers=PROVIDERS)
    calls = []

    def flaky(event):
        calls.append(event)
        if len(calls) == 1:
            raise RuntimeError("speaker down")

    eng.notify = flaky
    eng.on_startup(at(9))
    assert "briefing_date" not in StateStore(tmp_path / "state.json").load()
    eng.tick(at(9, 1))  # retried, this time delivered
    assert len(calls) == 2
    assert StateStore(tmp_path / "state.json").load().get("briefing_date") == "2026-12-14"
    assert eng.tick(at(9, 2)) == []


def test_briefing_gives_up_after_three_failed_deliveries(tmp_path):
    eng, _ = make_engine(tmp_path, alerts=False, briefing=True, providers=PROVIDERS)
    count = []
    eng.notify = lambda e: (count.append(1), (_ for _ in ()).throw(RuntimeError("down")))
    eng.on_startup(at(9))
    for m in range(1, 10):
        eng.tick(at(9, m))
    assert len(count) == 3


def test_notify_failure_logged_by_type_without_message(tmp_path, caplog):
    eng, _ = make_engine(tmp_path)
    eng.notify = lambda e: (_ for _ in ()).throw(RuntimeError("secret token=abcdef123456"))
    with caplog.at_level(logging.WARNING):
        eng.tick(at(8))
    assert "RuntimeError" in caplog.text and "abcdef123456" not in caplog.text


def test_scheduler_logs_proactive_failure_by_type(caplog):
    from jarvis.scheduler import Scheduler

    sch = Scheduler.__new__(Scheduler)
    sch.proactive = SimpleNamespace(tick=lambda m: (_ for _ in ()).throw(ValueError("token=abcdef123456")))
    sch.proactive_events = []
    sch.speaker = None
    with caplog.at_level(logging.WARNING):
        sch._proactive_call("tick", at(8))
    assert "ValueError" in caplog.text and "abcdef123456" not in caplog.text
