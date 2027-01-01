"""Row 2417 (lane S2): the scheduler itself boxes in jobs the assistant made, and scrubs failure text."""

from datetime import timedelta

import pytest

from jarvis import scheduler as sch
from jarvis.scheduler import FakeClock, Job, ScheduleError, ScheduleStore, Scheduler

START = "2026-03-02T00:00:00+00:00"


def model_job(**kw):
    base = dict(id="m1", name="M1", prompt="ping", schedule="every 30 minutes", channels=("file",), runner="llm",
                tz="local", source="model")
    base.update(kw)
    return Job(**base)


def make(tmp_path, runner=None):
    clock = FakeClock(START)
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    runs = []

    def run(job):
        runs.append(job.id)
        return "done"

    return clock, store, Scheduler(store, runner or run, clock, outbox_dir=tmp_path / "out"), runs


@pytest.mark.parametrize("schedule", ["every 1 minute", "* * * * *", "every 2 minutes", "*/5 * * * *", "0,1 * * * *",
                                      "every 14 minutes", "when idle 5 minutes", "on startup"])
def test_store_refuses_a_too_frequent_or_trigger_model_job(tmp_path, schedule):
    _, store, _, _ = make(tmp_path)
    with pytest.raises(ScheduleError):
        store.save(model_job(schedule=schedule))


def test_person_jobs_keep_their_old_freedom(tmp_path):
    _, store, _, _ = make(tmp_path)
    assert store.save(Job(id="p", name="P", prompt="x", schedule="every 1 minute")).source == ""


def test_model_job_must_be_an_llm_job_with_known_source(tmp_path):
    _, store, _, _ = make(tmp_path)
    with pytest.raises(ScheduleError):
        store.save(model_job(runner="digest"))
    with pytest.raises(ScheduleError):
        store.save(model_job(source="robot"))


def test_floor_cron_hourly_and_daily_are_fine(tmp_path):
    _, store, _, _ = make(tmp_path)
    for i, schedule in enumerate(["every 15 minutes", "*/15 * * * *", "0 * * * *", "daily 09:00", "0 9 * * 1-5"]):
        assert store.save(model_job(id=f"j{i}", schedule=schedule)).source == "model"


def test_helpers_min_gap_and_runs_per_day():
    assert sch.min_gap_seconds("every 2 minutes") == 120
    assert sch.min_gap_seconds("* * * * *") == 60
    assert sch.min_gap_seconds("0,1 * * * *") == 60
    assert sch.min_gap_seconds("daily 07:30") == 86400
    assert sch.min_gap_seconds("on startup") is None
    assert sch.runs_per_day("every 30 minutes") == 48
    assert sch.runs_per_day("daily 07:30") == 1
    assert sch.runs_per_day("0 9 * * 1-5") == 1


def test_daily_cap_skips_extra_runs_and_moves_on(tmp_path):
    clock, store, scheduler, runs = make(tmp_path)
    store.save(model_job(daily_cap=3))
    ran = 0
    for _ in range(8):
        clock.advance(31 * 60)
        ran += sum(1 for o in scheduler.tick() if o.status == "ok")
    assert ran == 3 and len(runs) == 3  # only three of the eight due slots ran inside 24 hours
    notes = [r for r in store.runs("m1", 50) if r.status == "missed"]
    assert notes and "daily run cap reached (3 runs in 24 hours)" in notes[0].error
    assert store.get("m1").next_run > clock.now()  # it moved to the next slot, no busy loop
    clock.advance(24 * 3600)
    assert any(o.status == "ok" for o in scheduler.tick())  # a day later it runs again


def test_default_cap_is_24_and_manual_runs_are_not_capped(tmp_path):
    clock, store, scheduler, runs = make(tmp_path)
    store.save(model_job())  # daily_cap 0 -> default 24
    for _ in range(30):
        clock.advance(60)
        scheduler.run_job("m1", manual=True)
    assert len(runs) == 30
    skipped = scheduler.run_job("m1")
    assert skipped.status == "skipped" and skipped.skipped_reason == "daily cap"
    assert len(runs) == 30


def test_max_runs_turns_the_job_off(tmp_path):
    clock, store, scheduler, runs = make(tmp_path)
    store.save(model_job(max_runs=2))
    for _ in range(4):
        clock.advance(31 * 60)
        scheduler.tick()
    job = store.get("m1")
    assert len(runs) == 2 and job.enabled is False and "run limit" in job.last_error
    assert job.last_status == "ok" and job.next_run_at == ""


def test_person_job_is_never_capped(tmp_path):
    clock, store, scheduler, runs = make(tmp_path)
    store.save(Job(id="p", name="P", prompt="x", schedule="every 1 minute", tz="local"))
    for _ in range(40):
        clock.advance(61)
        scheduler.tick()
    assert len(runs) == 40


def test_failure_text_is_scrubbed_before_store_and_notice(tmp_path):
    secret = "sk-ABCDEFGHIJKLMNOP1234"
    notices = []

    class Engine:
        def job_failed(self, job_id, name, error, moment, tries):
            notices.append(error)
            return []

    def boom(job):
        raise RuntimeError(f"401 for key {secret} and token ghp_abcdefghijklmnopqrstuvwx")

    clock, store, _, _ = make(tmp_path)
    scheduler = Scheduler(store, boom, clock, outbox_dir=tmp_path / "out", proactive=Engine())
    store.save(Job(id="f", name="F", prompt="x", schedule="every 10 minutes", max_attempts=1))
    clock.advance(11 * 60)
    out = scheduler.tick()[0]
    assert out.status == "failed"
    stored = store.runs("f", 1)[0].error + store.get("f").last_error
    for text in (out.error, stored, *notices):
        assert secret not in text and "ghp_abcdef" not in text and "[redacted]" in text
    assert notices


def test_channel_error_note_is_scrubbed(tmp_path):
    secret = "sk-ABCDEFGHIJKLMNOP1234"

    def speaker(text):
        raise RuntimeError(f"bad key {secret}")

    clock = FakeClock(START)
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    scheduler = Scheduler(store, lambda j: "hi", clock, outbox_dir=tmp_path / "out", speaker=speaker)
    store.save(Job(id="t", name="T", prompt="x", schedule="every 10 minutes", channels=("tts",)))
    out = scheduler.run_job("t")
    assert secret not in out.channels["tts"] and "[redacted]" in out.channels["tts"]


def test_model_job_refuses_paid_and_cloud_profiles_at_run_time(tmp_path, monkeypatch):
    cfg = tmp_path / "jarvis.yaml"
    cfg.write_text("x: 1\n")

    class Cfg:
        raw = {"llm": {"active_profile": "paid", "profiles": {
            "paid": {"base_url": "https://api.example.com/v1", "model": "big"},
            "cloudtag": {"base_url": "http://localhost:11434", "model": "kimi:cloud"},
            "local": {"base_url": "http://127.0.0.1:8000/v1", "model": "qwen"},
        }}}

    monkeypatch.setattr(sch.JarvisConfig, "load", classmethod(lambda cls, path, user_config=True: Cfg()))
    runner = sch.LLMJobRunner(cfg)
    with pytest.raises(ScheduleError, match="not a local model"):
        runner(model_job(model_profile="paid"))
    with pytest.raises(ScheduleError, match="cloud-hosted"):
        runner(model_job(model_profile="cloudtag"))
    with pytest.raises(ScheduleError, match="not a local model"):
        runner(model_job(model_profile=""))  # empty = the active profile, which is paid here
    # a person's job keeps working on whatever profile they chose: the check only boxes in the assistant's jobs
    built = []
    import jarvis.stages as stages

    class FakeLlm:
        def complete(self, messages):
            return type("R", (), {"text": "ok"})()

    monkeypatch.setattr(stages, "build_llm", lambda profile: built.append(profile) or FakeLlm())
    assert runner(Job(id="p", name="P", prompt="x", schedule="every 1 hour", model_profile="paid")) == "ok"
    assert built
