"""Rows 2399 + 2417 (lanes K3, S2): add_schedule is confirmed by the person's dialog, never by the model."""

import pytest

from jarvis import tools
from jarvis.scheduler import FakeClock, ScheduleStore
from jarvis.tools_schedule import make_add_schedule

LOCAL = {"stage": "openai_compatible", "base_url": "http://127.0.0.1:8000/v1", "model": "qwen-local"}
CFG = {"llm": {"active_profile": "splash", "profiles": {
    "splash": LOCAL,
    "paid": {"stage": "openai_compatible", "base_url": "https://api.example.com/v1", "model": "big"},
    "cloudtag": {"stage": "ollama_native", "base_url": "http://localhost:11434", "model": "kimi:cloud"},
}}}


class Reg:
    """A registry stand-in: ``confirm`` is the UI dialog."""

    def __init__(self, answer=True):
        self.answer, self.seen = answer, []
        if answer is not None:
            self.confirm = self._confirm

    def _confirm(self, action, detail):
        self.seen.append((action, detail))
        return self.answer


def make(tmp_path, answer=True, cfg=None):
    store = ScheduleStore(tmp_path / "s.db", clock=FakeClock("2026-03-01T00:00:00+00:00"))
    reg = Reg(answer)
    return store, reg, make_add_schedule(cfg if cfg is not None else CFG, store=store, registry=reg)


def test_the_model_has_no_confirm_argument(tmp_path):
    registry = tools.ToolRegistry()
    registry.app_cfg = dict(CFG, schedules={"db_path": str(tmp_path / "x.db")})
    tools.register_plugin_tools(registry, "jarvis.tools_schedule:register_tools")
    assert "confirm" not in registry._specs["add_schedule"].parameters["properties"]
    _, _, add = make(tmp_path)
    with pytest.raises(TypeError):
        add(when="daily 07:30", prompt="x", confirm=True)  # a model-set confirm is not even accepted


def test_no_dialog_handler_refuses_and_saves_nothing(tmp_path):
    store, _, add = make(tmp_path, answer=None)
    text = add(when="daily 07:30", prompt="Summarise my unread email", name="Inbox")
    assert "without a confirmation window" in text
    assert store.list_jobs() == []


def test_dialog_no_saves_nothing_and_dialog_error_saves_nothing(tmp_path):
    store, reg, add = make(tmp_path, answer=False)
    assert "did not approve" in add(when="daily 07:30", prompt="x")
    assert store.list_jobs() == []
    reg.confirm = lambda action, detail: (_ for _ in ()).throw(RuntimeError("dialog crashed"))
    assert "did not approve" in add(when="daily 07:30", prompt="x")
    assert store.list_jobs() == []
    reg.confirm = lambda action, detail: "yes"  # only a real True counts
    assert "did not approve" in add(when="daily 07:30", prompt="x")
    assert store.list_jobs() == []


def test_dialog_text_shows_schedule_profile_channels_and_runs_per_day(tmp_path):
    store, reg, add = make(tmp_path)
    text = add(when="every weekday at 9", prompt="Summarise my unread email", name="Inbox")
    assert text.startswith("Saved.")
    action, detail = reg.seen[0]
    assert action == "add_schedule"
    assert "Every weekday at 9:00 AM" in detail and "'splash'" in detail and "file" in detail
    assert "1 run(s) a day" in detail and "never more than 24" in detail


def test_confirmed_job_is_boxed_in(tmp_path):
    store, _, add = make(tmp_path)
    add(when="roz subah 8 baje", prompt="Read me the news headlines", name="News")
    job = store.get("news")
    assert job.schedule == "daily 08:00" and job.tz == "local" and job.channels == ("file",)
    assert job.source == "model" and job.model_profile == "splash"  # pinned to the local profile
    assert job.max_runs == 100 and job.daily_cap == 24
    assert job.missed == "skip" and job.max_attempts == 3 and job.runner == "llm"


@pytest.mark.parametrize("when", ["every minute", "* * * * *", "every 2 minutes", "*/5 * * * *", "0,1 * * * *",
                                  "every 14 minutes"])
def test_too_frequent_schedules_are_refused_before_the_dialog(tmp_path, when):
    store, reg, add = make(tmp_path)
    text = add(when=when, prompt="ping")
    assert "too often" in text and "Nothing was saved" in text
    assert reg.seen == [] and store.list_jobs() == []


def test_fifteen_minutes_is_the_floor_and_allowed(tmp_path):
    store, _, add = make(tmp_path)
    assert add(when="every 15 minutes", prompt="ping", name="Ping").startswith("Saved.")
    assert store.get("ping").source == "model"


@pytest.mark.parametrize("profile", ["paid", "cloudtag", "missing"])
def test_non_local_profile_is_refused(tmp_path, profile):
    store, reg, add = make(tmp_path)
    text = add(when="daily 07:30", prompt="x", profile=profile)
    assert "nothing was saved" in text.lower()
    assert reg.seen == [] and store.list_jobs() == []


def test_active_paid_profile_is_refused_and_no_config_is_refused(tmp_path):
    cfg = {"llm": {"active_profile": "paid", "profiles": CFG["llm"]["profiles"]}}
    store, _, add = make(tmp_path, cfg=cfg)
    assert "not on this Mac" in add(when="daily 07:30", prompt="x")
    store2, _, add2 = make(tmp_path / "two", cfg={})
    assert "could not find a local model profile" in add2(when="daily 07:30", prompt="x")
    assert store.list_jobs() == [] and store2.list_jobs() == []


def test_tts_channel_is_named_in_the_dialog_and_other_channels_refused(tmp_path):
    store, reg, add = make(tmp_path)
    assert add(when="daily 07:30", prompt="x", name="Loud", channels=["tts"]).startswith("Saved.")
    assert "SPEAK ALOUD" in reg.seen[0][1]
    assert store.get("loud").channels == ("tts",)
    assert "cannot send output to" in add(when="daily 07:30", prompt="x", name="Mail", channels=["email"])
    reg.answer = False
    assert "did not approve" in add(when="daily 08:30", prompt="y", name="Loud2", channels=["tts"])
    assert store.get("loud2") is None


def test_config_sets_cap_and_max_runs(tmp_path):
    cfg = dict(CFG, schedules={"model_job_daily_cap": 3, "model_job_max_runs": 5})
    store, reg, add = make(tmp_path, cfg=cfg)
    add(when="every 30 minutes", prompt="x", name="Few")
    job = store.get("few")
    assert (job.daily_cap, job.max_runs) == (3, 5)
    assert "never more than 3 a day" in reg.seen[0][1] and "stops after 5 runs" in reg.seen[0][1]


def test_unclear_when_is_refused_with_a_hint(tmp_path):
    store, _, add = make(tmp_path)
    text = add(when="whenever", prompt="x")
    assert "could not set that up" in text and "every weekday at 9" in text
    assert store.list_jobs() == []


def test_one_time_things_are_sent_to_reminders(tmp_path):
    _, _, add = make(tmp_path)
    assert "reminder" in add(when="tomorrow at 9", prompt="x").lower()


def test_missing_prompt_and_too_long_prompt(tmp_path):
    store, _, add = make(tmp_path)
    assert "What should Jarvis do" in add(when="daily 07:30", prompt="  ")
    assert "too long" in add(when="daily 07:30", prompt="x" * 600)
    assert store.list_jobs() == []


def test_an_existing_name_is_not_overwritten(tmp_path):
    store, _, add = make(tmp_path)
    add(when="daily 07:30", prompt="first", name="Digest")
    text = add(when="daily 09:30", prompt="second", name="Digest")
    assert "already exists" in text
    assert store.get("digest").prompt == "first"


def test_registered_through_the_plugin_hook_and_not_read_only(tmp_path):
    registry = tools.ToolRegistry()
    registry.app_cfg = {"schedules": {"db_path": str(tmp_path / "x.db")}}
    assert "add_schedule" in tools.register_plugin_tools(registry, "jarvis.tools_schedule:register_tools")
    assert "jarvis.tools_schedule:register_tools" in tools.DEFAULT_PLUGIN_PROVIDERS
    spec = registry._specs["add_schedule"]
    assert spec.read_only is False  # it changes the schedule: remote channels must not get it
    assert spec.parameters["required"] == ["when", "prompt"]


def test_registered_handler_reads_the_registry_dialog_at_call_time(tmp_path):
    registry = tools.ToolRegistry()
    registry.app_cfg = dict(CFG, schedules={"db_path": str(tmp_path / "x.db")})
    tools.register_plugin_tools(registry, "jarvis.tools_schedule:register_tools")
    handler = registry._specs["add_schedule"].handler
    assert "without a confirmation window" in handler(when="daily 07:30", prompt="x", name="A")
    registry.confirm = lambda action, detail: True  # the UI sets this after registration
    assert handler(when="daily 07:30", prompt="x", name="A").startswith("Saved.")
