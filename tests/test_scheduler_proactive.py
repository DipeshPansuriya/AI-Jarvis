"""Scheduler <-> proactive layer: delivery through the speaker, quiet hours, no repeated sound."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from jarvis import proactive
from jarvis.scheduler import FakeClock, Job, Scheduler, ScheduleStore

START = datetime(2026, 12, 14, 9, 0, tzinfo=UTC)
PM_BATT = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t9%; discharging; 0:20 remaining present: true\n"


def engine(tmp_path, *, quiet=False, briefing=False, alerts=False, silence_tts=False):
    raw = {"proactive": {
        "enabled": True, "state_path": str(tmp_path / "p.json"),
        "quiet_hours": {"enabled": quiet, "start": "08:00", "end": "10:00", "silence_scheduled_tts": silence_tts},
        "briefing": {"enabled": briefing, "include": ["weather"]},
        "alerts": {"enabled": alerts, "check_interval_s": 30, "cooldown_minutes": 30, "max_per_day": 3},
    }}
    return proactive.from_config(
        raw, tz=UTC, providers={"weather": lambda: "Weather: clear."},
        run=lambda argv, **kw: SimpleNamespace(returncode=0, stdout=PM_BATT, stderr=""),
        disk_usage=lambda p: SimpleNamespace(free=10**12), loadavg=lambda: (0.0, 0, 0), cpu_count=lambda: 4,
    )


def make(tmp_path, eng, *, triggers=False):
    clock = FakeClock(START)
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    spoken = []
    sched = Scheduler(store, lambda job: "job output", clock, outbox_dir=tmp_path / "out",
                      speaker=spoken.append, triggers_enabled=triggers, proactive=eng)
    return sched, store, clock, spoken


def test_no_proactive_means_no_change(tmp_path):
    sched, _s, _c, spoken = make(tmp_path, None)
    assert sched.run_startup() == [] and sched.tick() == [] and spoken == [] and sched.proactive_events == []


def test_startup_briefing_spoken_even_when_job_triggers_are_off(tmp_path):
    sched, _s, _c, spoken = make(tmp_path, engine(tmp_path, briefing=True), triggers=False)
    assert sched.run_startup() == []  # job outcomes unchanged
    assert len(spoken) == 1 and "clear" in spoken[0] and "UNTRUSTED" not in spoken[0]
    assert sched.proactive_events[0].kind == "briefing"
    sched.run_startup()
    assert len(spoken) == 1


def test_alerts_are_rate_limited_over_hours_of_ticks_and_never_spoken(tmp_path):
    sched, _s, clock, spoken = make(tmp_path, engine(tmp_path, alerts=True))
    for _ in range(4 * 3600 // 30):
        sched.tick()
        clock.advance(30)
    assert spoken == []  # a banner only, never speech
    assert 1 <= len([e for e in sched.proactive_events if e.kind == "alert"]) <= 3


def test_quiet_hours_silence_alerts_and_briefing(tmp_path):
    sched, _s, clock, spoken = make(tmp_path, engine(tmp_path, quiet=True, briefing=True, alerts=True))
    sched.run_startup()
    sched.tick()
    assert spoken == []  # 09:00 is inside 08:00-10:00
    clock.advance(3700)  # 10:01
    sched.tick()
    kinds = sorted(e.kind for e in sched.proactive_events)
    assert kinds == ["alert", "briefing"]
    assert len(spoken) == 1  # the briefing; an alert is never spoken


def test_scheduled_tts_muted_in_quiet_hours_only_when_configured(tmp_path):
    for silence, expect in ((True, 0), (False, 1)):
        sched, store, clock, spoken = make(tmp_path, engine(tmp_path, quiet=True, silence_tts=silence))
        job = store.save(Job(id=f"j{silence}", name="j", prompt="p", schedule="every 1 hours", channels=("tts",)))
        outcome = sched.run_job(job.id, now=START, manual=True)
        assert len(spoken) == expect, outcome.channels
        if silence:
            assert "quiet" in outcome.channels["tts"]


def test_proactive_failure_never_breaks_tick(tmp_path):
    eng = engine(tmp_path, alerts=True)
    eng.tick = lambda now: (_ for _ in ()).throw(RuntimeError("boom"))
    sched, store, clock, spoken = make(tmp_path, eng)
    store.save(Job(id="j", name="j", prompt="p", schedule="every 1 minutes", channels=("file",)))
    clock.advance(120)
    assert [o.status for o in sched.tick()] == ["ok"]


def test_speaker_failure_is_swallowed(tmp_path):
    sched, _s, _c, _spoken = make(tmp_path, engine(tmp_path, alerts=True))
    sched.speaker = lambda text: (_ for _ in ()).throw(RuntimeError("tts down"))
    sched.tick()
    assert len(sched.proactive_events) == 1
