"""Trigger rules engine (row 2487, F-04): event -> condition -> allowlisted action.

Temp files only, fake clock, fake runners. No network and no shell: one test
installs a tripwire over socket/subprocess/os.system and another scans the
module source, so a regression that reaches for either fails here.
"""

import json
import os
import socket
import stat
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from jarvis import triggers
from jarvis.triggers import ActionRunners, RuleError, TriggerEngine, TriggerRule

START = datetime(2026, 12, 19, 9, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self):
        self.now = START

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)


def make_runners(log, presets=("morning-digest-mac", "deep-research")):
    def build(kind):
        def run(**kwargs):
            log.append((kind, kwargs))
            return f"{kind} done"

        return run

    return ActionRunners(
        notify=build("notify"),
        task_create=build("task_create"),
        reminder_create=build("reminder_create"),
        preset_run=build("preset_run"),
        presets=presets,
    )


def rule_dict(**over):
    base = {
        "id": "r1",
        "name": "Notify on failure",
        "event": "build.failed",
        "when": {"status": "failed"},
        "action": {"type": "notify", "params": {"title": "Build", "text": "the build failed"}},
        "cooldown_s": 0,
        "enabled": True,
    }
    base.update(over)
    return base


def write_rules(tmp_path, rules, name="triggers.json"):
    path = tmp_path / name
    payload = rules if isinstance(rules, list) else {"rules": rules}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def engine(tmp_path, rules, *, clock=None, log=None, presets=None, dry_run=False, state_path=None):
    path = write_rules(tmp_path, rules)
    log = log if log is not None else []
    runners = make_runners(log) if presets is None else make_runners(log, presets=presets)
    return TriggerEngine(path, runners, dry_run=dry_run, state_path=state_path, clock=clock or Clock()), log


# ----------------------------------------------------------------- matching


def test_equals_contains_and_regex_match(tmp_path):
    rules = [
        rule_dict(id="eq", when={"status": "failed"}),
        rule_dict(id="contains", when={"message": {"contains": "disk full"}}),
        rule_dict(id="regex", when={"path": {"regex": r"^/tmp/.*\.log$"}}),
    ]
    eng, log = engine(tmp_path, rules)
    payload = {"status": "failed", "message": "the disk full again", "path": "/tmp/build.log"}
    assert [r.rule for r in eng.evaluate("build.failed", payload)] == ["eq", "contains", "regex"]
    assert len(log) == 3


def test_matchers_do_not_match_wrong_values(tmp_path):
    rules = [
        rule_dict(id="eq", when={"status": "failed"}),
        rule_dict(id="contains", when={"message": {"contains": "disk full"}}),
        rule_dict(id="regex", when={"path": {"regex": r"^/tmp/.*\.log$"}}),
    ]
    eng, log = engine(tmp_path, rules)
    payload = {"status": "ok", "message": "all good", "path": "/var/build.log"}
    assert eng.evaluate("build.failed", payload) == []
    assert log == []


def test_contains_works_on_a_list_and_equals_on_scalars(tmp_path):
    rules = [
        rule_dict(id="tags", when={"tags": {"contains": "urgent"}}),
        rule_dict(id="n", when={"attempts": 3}),
        rule_dict(id="b", when={"flag": True}),
    ]
    eng, _log = engine(tmp_path, rules)
    assert [r.rule for r in eng.evaluate("build.failed", {"tags": ["urgent", "ci"], "attempts": 3, "flag": True})] == ["tags", "n", "b"]
    # bool is not the number 1, and a string "3" is not the number 3
    assert eng.evaluate("build.failed", {"tags": ["ci"], "attempts": "3", "flag": 1}) == []


def test_dotted_fields_and_missing_fields(tmp_path):
    rules = [rule_dict(id="dot", when={"email.subject": {"contains": "invoice"}})]
    eng, _log = engine(tmp_path, rules)
    assert [r.rule for r in eng.evaluate("build.failed", {"email": {"subject": "Invoice 42"}})] == []
    assert [r.rule for r in eng.evaluate("build.failed", {"email": {"subject": "invoice 42"}})] == ["dot"]
    assert eng.evaluate("build.failed", {}) == []
    assert eng.evaluate("build.failed", {"email": "not-a-dict"}) == []


def test_empty_when_always_matches(tmp_path):
    eng, _log = engine(tmp_path, [rule_dict(id="any", when={})])
    assert [r.rule for r in eng.evaluate("build.failed", {})] == ["any"]


def test_disabled_rule_never_runs(tmp_path):
    eng, log = engine(tmp_path, [rule_dict(id="off", enabled=False)])
    assert eng.evaluate("build.failed", {"status": "failed"}) == []
    assert log == []


def test_event_mismatch_returns_nothing(tmp_path):
    eng, log = engine(tmp_path, [rule_dict()])
    assert eng.evaluate("build.ok", {"status": "failed"}) == []
    assert log == []


# ----------------------------------------------------------------- regex caps


def test_regex_is_refused_when_too_long_or_too_complex(tmp_path):
    long_pattern = "a" * (triggers.MAX_REGEX_CHARS + 1)
    with pytest.raises(RuleError, match="too long"):
        TriggerRule.from_dict(rule_dict(when={"path": {"regex": long_pattern}}))
    with pytest.raises(RuleError, match="too complex"):
        TriggerRule.from_dict(rule_dict(when={"path": {"regex": "(" * (triggers.MAX_REGEX_WEIGHT + 1)}}))
    with pytest.raises(RuleError, match="too many groups"):
        TriggerRule.from_dict(rule_dict(when={"path": {"regex": "(" * 20 + "a" + ")" * 20}}))
    with pytest.raises(RuleError, match="not valid"):
        TriggerRule.from_dict(rule_dict(when={"path": {"regex": "(unclosed"}}))
    with pytest.raises(RuleError, match="nested repetition"):
        TriggerRule.from_dict(rule_dict(when={"path": {"regex": "(a+)+$"}}))
    with pytest.raises(RuleError, match="nested repetition"):
        TriggerRule.from_dict(rule_dict(when={"path": {"regex": "(ab*c)*"}}))
    # a normal pattern is accepted and compiled once at load
    rule = TriggerRule.from_dict(rule_dict(when={"path": {"regex": r"^/tmp/.*\.log$"}}))
    assert rule.matches({"path": "/tmp/x.log"})
    assert TriggerRule.from_dict(rule_dict(when={"path": {"regex": "(foo|bar)"}})).matches({"path": "bar"})


# ----------------------------------------------------------------- cooldown


def test_cooldown_skips_until_it_elapses(tmp_path):
    clock = Clock()
    eng, log = engine(tmp_path, [rule_dict(cooldown_s=60)], clock=clock)
    assert [r.ok for r in eng.evaluate("build.failed", {"status": "failed"})] == [True]

    clock.advance(30)
    skipped = eng.evaluate("build.failed", {"status": "failed"})
    assert len(skipped) == 1
    assert skipped[0].ok is False
    assert skipped[0].skipped_reason == "cooldown"
    assert "30s" in skipped[0].detail
    assert len(log) == 1  # the action did not run again

    clock.advance(31)
    assert [r.ok for r in eng.evaluate("build.failed", {"status": "failed"})] == [True]
    assert len(log) == 2


def test_cooldown_is_per_rule(tmp_path):
    rules = [rule_dict(id="a", cooldown_s=600), rule_dict(id="b", cooldown_s=0)]
    eng, log = engine(tmp_path, rules)
    assert [r.rule for r in eng.evaluate("build.failed", {"status": "failed"})] == ["a", "b"]
    second = eng.evaluate("build.failed", {"status": "failed"})
    assert [(r.rule, r.skipped_reason) for r in second] == [("a", "cooldown"), ("b", None)]
    assert len(log) == 3


def test_failed_action_still_starts_the_cooldown(tmp_path):
    clock = Clock()
    path = write_rules(tmp_path, [rule_dict(cooldown_s=60)])
    log = []

    def explode(**kwargs):
        log.append(kwargs)
        raise RuntimeError("boom")

    eng = TriggerEngine(path, ActionRunners(notify=explode), clock=clock)
    first = eng.evaluate("build.failed", {"status": "failed"})
    assert first[0].ok is False and first[0].skipped_reason == "action_failed"
    second = eng.evaluate("build.failed", {"status": "failed"})
    assert second[0].skipped_reason == "cooldown"
    assert len(log) == 1


# ----------------------------------------------------------------- action allowlist


def test_unknown_action_type_is_refused_at_load(tmp_path):
    with pytest.raises(RuleError) as info:
        TriggerRule.from_dict(rule_dict(action={"type": "shell", "params": {"cmd": "rm -rf /"}}))
    message = str(info.value)
    assert "unknown action type 'shell'" in message
    assert "notify" in message and "preset_run" in message


def test_unknown_action_type_is_refused_at_run_time(tmp_path):
    eng, log = engine(tmp_path, [rule_dict()])
    smuggled = TriggerRule(
        id="smuggled",
        name="Smuggled",
        event="build.failed",
        when={},
        action={"type": "shell", "params": {"cmd": "echo pwned"}},
        cooldown_s=0,
        enabled=True,
    )
    eng._rules = (smuggled,)
    results = eng.evaluate("build.failed", {"status": "failed"})
    assert len(results) == 1
    assert results[0].ok is False
    assert "refused unknown action type 'shell'" in results[0].detail
    assert log == []


def test_all_four_action_types_run_with_injected_runners(tmp_path):
    rules = [
        rule_dict(id="n", action={"type": "notify", "params": {"title": "Build", "text": "failed"}}),
        rule_dict(id="t", action={"type": "task_create", "params": {"title": "Fix build"}}),
        rule_dict(id="r", action={"type": "reminder_create", "params": {"text": "retry build", "when": "2026-12-19T18:00"}}),
        rule_dict(id="p", action={"type": "preset_run", "params": {"name": "morning-digest-mac"}}),
    ]
    eng, log = engine(tmp_path, rules)
    results = eng.evaluate("build.failed", {"status": "failed"})
    assert [r.ok for r in results] == [True, True, True, True]
    assert [kind for kind, _kw in log] == ["notify", "task_create", "reminder_create", "preset_run"]
    assert log[1][1] == {"title": "Fix build", "note": ""}  # note defaulted
    assert log[3][1] == {"name": "morning-digest-mac"}


def test_preset_run_name_must_be_offered_at_load(tmp_path):
    rules = [rule_dict(id="p", action={"type": "preset_run", "params": {"name": "code-assistant"}})]
    path = write_rules(tmp_path, rules)
    with pytest.raises(RuleError, match="code-assistant"):
        TriggerEngine(path, make_runners([], presets=("morning-digest-mac",)))


def test_preset_run_name_is_rechecked_at_run_time(tmp_path):
    eng, log = engine(tmp_path, [rule_dict()])
    smuggled = TriggerRule(
        id="p",
        name="Preset",
        event="build.failed",
        when={},
        action={"type": "preset_run", "params": {"name": "code-assistant"}},
        cooldown_s=0,
    )
    eng._rules = (smuggled,)
    results = eng.evaluate("build.failed", {})
    assert results[0].ok is False
    assert "not offered by the runner" in results[0].detail
    assert log == []


def test_one_malformed_rule_does_not_hide_the_others(tmp_path):
    eng, log = engine(tmp_path, [rule_dict(id="good")])
    broken = TriggerRule(id="broken", name="Broken", event="build.failed", when={}, action="notify", cooldown_s=0)
    eng._rules = (broken, TriggerRule.from_dict(rule_dict(id="good")))
    results = eng.evaluate("build.failed", {"status": "failed"})
    assert [(r.rule, r.ok) for r in results] == [("broken", False), ("good", True)]
    assert "rule failed: AttributeError" in results[0].detail
    assert len(log) == 1


def test_engine_accepts_a_plain_runner_mapping(tmp_path):
    calls = []
    path = write_rules(tmp_path, [rule_dict()])
    eng = TriggerEngine(path, {"notify": lambda **kw: calls.append(kw) or "ok", "presets": ["morning-digest-mac"]})
    assert [r.ok for r in eng.evaluate("build.failed", {"status": "failed"})] == [True]
    assert calls == [{"title": "Build", "text": "the build failed"}]
    with pytest.raises(triggers.TriggerError, match="unknown runner key"):
        TriggerEngine(path, {"shell": lambda **kw: None})
    with pytest.raises(triggers.TriggerError, match="must be callable"):
        TriggerEngine(path, {"notify": "not-a-function"})


def test_missing_runner_is_a_result_not_a_crash(tmp_path):
    path = write_rules(tmp_path, [rule_dict()])
    eng = TriggerEngine(path, ActionRunners())  # notify not wired
    result = eng.evaluate("build.failed", {"status": "failed"})[0]
    assert result.ok is False
    assert "no runner wired" in result.detail
    assert result.skipped_reason == "action_failed"


# ----------------------------------------------------------------- dry run


def test_dry_run_reports_but_never_runs_or_writes_state(tmp_path):
    clock = Clock()
    eng, log = engine(tmp_path, [rule_dict(cooldown_s=600)], clock=clock, dry_run=True)
    results = eng.evaluate("build.failed", {"status": "failed"})
    assert len(results) == 1
    assert results[0].skipped_reason == "dry_run"
    assert results[0].detail.startswith("would run notify(")
    assert log == []
    assert eng.history() == ()
    assert not (tmp_path / "triggers.state.json").exists()

    # A dry run must not consume the cooldown: the same rule runs for real immediately.
    eng.dry_run = False
    eng._rules = (TriggerRule.from_dict(rule_dict(id="r1", cooldown_s=600)),)
    assert [r.ok for r in eng.evaluate("build.failed", {"status": "failed"})] == [True]
    assert len(log) == 1


# ----------------------------------------------------------------- history


def test_history_is_capped_at_one_hundred_runs(tmp_path):
    clock = Clock()
    eng, _log = engine(tmp_path, [rule_dict()], clock=clock)
    for _ in range(triggers.MAX_HISTORY + 20):
        clock.advance(1)
        assert eng.evaluate("build.failed", {"status": "failed"})[0].ok is True
    history = eng.history()
    assert len(history) == triggers.MAX_HISTORY
    assert history[-1].time.startswith("2026-12-19T09:02")  # the newest run is kept
    assert history[0].time > START.isoformat()  # the oldest 20 were dropped
    assert all(entry.rule == "r1" and entry.event == "build.failed" and entry.ok for entry in history)
    # the persisted copy is capped too
    stored = json.loads((tmp_path / "triggers.state.json").read_text())
    assert len(stored["history"]) == triggers.MAX_HISTORY


def test_history_view_is_read_only(tmp_path):
    eng, _log = engine(tmp_path, [rule_dict()])
    eng.evaluate("build.failed", {"status": "failed"})
    history = eng.history()
    assert isinstance(history, tuple)
    assert isinstance(history[0], triggers.HistoryEntry)
    with pytest.raises(Exception):
        history[0].detail = "edited"  # frozen dataclass
    for name in ("append", "clear", "delete", "pop"):
        assert not hasattr(history, name)


# ----------------------------------------------------------------- persistence


def test_cooldown_and_history_survive_a_reload(tmp_path):
    clock = Clock()
    rules = [rule_dict(cooldown_s=600)]
    first, _log = engine(tmp_path, rules, clock=clock)
    assert first.evaluate("build.failed", {"status": "failed"})[0].ok is True

    clock.advance(10)
    second, log2 = engine(tmp_path, rules, clock=clock)
    assert [entry.rule for entry in second.history()] == ["r1"]
    blocked = second.evaluate("build.failed", {"status": "failed"})
    assert blocked[0].skipped_reason == "cooldown"
    assert log2 == []

    clock.advance(600)
    third, log3 = engine(tmp_path, rules, clock=clock)
    assert [r.ok for r in third.evaluate("build.failed", {"status": "failed"})] == [True]
    assert len(log3) == 1
    assert len(third.history()) == 2


def test_rules_are_held_in_memory_and_reload_picks_up_edits(tmp_path):
    path = write_rules(tmp_path, [rule_dict(id="first")])
    eng = TriggerEngine(path, make_runners([]))
    assert [rule.id for rule in eng.rules] == ["first"]
    path.write_text(json.dumps({"rules": [rule_dict(id="second")]}), encoding="utf-8")
    assert eng.reload()[0].id == "second"


def test_missing_rules_file_means_no_rules(tmp_path):
    eng = TriggerEngine(tmp_path / "absent.json", make_runners([]))
    assert eng.rules == ()
    assert eng.evaluate("build.failed", {"status": "failed"}) == []


def test_bare_list_rules_file_is_accepted(tmp_path):
    path = write_rules(tmp_path, [rule_dict()])
    assert [rule.id for rule in triggers.load_rules(path)] == ["r1"]


# ----------------------------------------------------------------- validation


def test_rule_round_trips_through_to_dict(tmp_path):
    raw = rule_dict(cooldown_s=30)
    rule = TriggerRule.from_dict(raw)
    again = TriggerRule.from_dict(rule.to_dict())
    assert again.to_dict() == rule.to_dict()
    assert rule.when == {"status": "failed"}


@pytest.mark.parametrize(
    "override, message",
    [
        ({"cooldown_s": -1}, "cooldown_s must be >= 0"),
        ({"cooldown_s": "60"}, "cooldown_s must be a number"),
        ({"cooldown_s": True}, "cooldown_s must be a number"),
        ({"cooldown_s": float("nan")}, "finite"),
        ({"enabled": "true"}, "enabled must be true or false"),
        ({"event": ""}, "event is required"),
        ({"id": ""}, "id is required"),
        ({"id": "bad id!"}, "id must be"),
        ({"when": {"status": {"startswith": "f"}}}, "unknown matcher"),
        ({"when": {"status": {"equals": "x", "contains": "y"}}}, "exactly one"),
        ({"action": {"type": "notify", "params": {"title": "t"}}}, "notify.text is required"),
        ({"action": {"type": "notify", "params": {"title": "t", "text": "x", "extra": 1}}}, "unknown notify parameter"),
        ({"action": {"type": "task_create", "params": {"note": "no title"}}}, "task_create.title is required"),
        ({"action": {"type": "reminder_create", "params": {"text": "x"}}}, "reminder_create.when is required"),
        ({"action": {"type": "preset_run", "params": {"name": ""}}}, "preset_run.name is required"),
        ({"action": {"type": "notify"}}, "notify.title is required"),
    ],
)
def test_rule_validation_has_clear_errors(override, message):
    with pytest.raises(RuleError) as info:
        TriggerRule.from_dict(rule_dict(**override))
    assert message in str(info.value)


def test_rules_file_validation_errors(tmp_path):
    with pytest.raises(RuleError, match="not valid JSON"):
        bad = tmp_path / "bad.json"
        bad.write_text("{nope", encoding="utf-8")
        TriggerEngine(bad, make_runners([]))

    duplicate = tmp_path / "dup.json"
    duplicate.write_text(json.dumps({"rules": [rule_dict(id="same"), rule_dict(id="same")]}), encoding="utf-8")
    with pytest.raises(RuleError, match="duplicate id"):
        TriggerEngine(duplicate, make_runners([]))

    with pytest.raises(RuleError, match="'rules' must be a list"):
        wrong = tmp_path / "wrong.json"
        wrong.write_text(json.dumps({"rules": "nope"}), encoding="utf-8")
        TriggerEngine(wrong, make_runners([]))

    with pytest.raises(RuleError, match="unknown top-level"):
        extra = tmp_path / "extra.json"
        extra.write_text(json.dumps({"rules": [], "surprise": 1}), encoding="utf-8")
        TriggerEngine(extra, make_runners([]))


def test_rule_limit_is_two_hundred(tmp_path):
    two_hundred = [rule_dict(id=f"r{n}") for n in range(triggers.MAX_RULES)]
    assert len(triggers.load_rules(write_rules(tmp_path, two_hundred))) == 200
    too_many = [rule_dict(id=f"r{n}") for n in range(triggers.MAX_RULES + 1)]
    with pytest.raises(RuleError, match="maximum is 200"):
        triggers.load_rules(write_rules(tmp_path, too_many, name="too-many.json"))


# ----------------------------------------------------------------- never raises


def test_evaluate_never_raises(tmp_path):
    clock = Clock()

    def bad_clock():
        raise RuntimeError("clock is broken")

    path = write_rules(tmp_path, [rule_dict()])
    eng = TriggerEngine(path, make_runners([]))
    assert eng.evaluate("build.failed", {"status": "failed"})[0].ok is True

    assert eng.evaluate(None, {})[0].skipped_reason == "bad_event"
    assert eng.evaluate("build.failed", ["not", "a", "mapping"])[0].skipped_reason == "bad_payload"

    broken = TriggerEngine(path, make_runners([]), clock=bad_clock)
    results = broken.evaluate("build.failed", {"status": "failed"})
    assert results[0].skipped_reason == "engine_error"
    assert "clock is broken" in results[0].detail

    failing = TriggerEngine(path, ActionRunners(notify=lambda **kw: (_ for _ in ()).throw(ValueError("nope"))))
    result = failing.evaluate("build.failed", {"status": "failed"})[0]
    assert result.ok is False
    assert "runner failed: ValueError: nope" in result.detail


def test_a_broken_state_file_does_not_break_the_engine(tmp_path):
    path = write_rules(tmp_path, [rule_dict()])
    (tmp_path / "triggers.state.json").write_text("{not json", encoding="utf-8")
    eng = TriggerEngine(path, make_runners([]))
    assert [r.ok for r in eng.evaluate("build.failed", {"status": "failed"})] == [True]
    assert len(eng.history()) == 1


def test_an_unwritable_state_path_does_not_break_a_run(tmp_path):
    blocker = tmp_path / "blocked"
    blocker.write_text("i am a file, not a folder", encoding="utf-8")
    eng, log = engine(tmp_path, [rule_dict()], state_path=blocker / "state.json")
    results = eng.evaluate("build.failed", {"status": "failed"})
    assert [r.ok for r in results] == [True]
    assert len(log) == 1


# ----------------------------------------------------------------- atomic json


def test_state_is_written_atomically_and_privately(tmp_path):
    eng, _log = engine(tmp_path, [rule_dict()])
    eng.evaluate("build.failed", {"status": "failed"})
    state = tmp_path / "triggers.state.json"
    assert state.exists()
    assert stat.S_IMODE(state.stat().st_mode) == 0o600
    payload = json.loads(state.read_text())
    assert payload["version"] == 1
    assert payload["cooldowns"]["r1"]
    assert payload["history"][0]["rule"] == "r1"
    assert not list(tmp_path.glob(".triggers-*"))  # no temp file left behind


# ----------------------------------------------------------------- no network / shell


def test_engine_runs_with_network_and_shell_tripwired(tmp_path, monkeypatch):
    def tripwire(*args, **kwargs):
        raise AssertionError("the trigger engine must not use the network or a shell")

    monkeypatch.setattr(socket, "socket", tripwire)
    monkeypatch.setattr(socket, "create_connection", tripwire)
    monkeypatch.setattr(subprocess, "run", tripwire)
    monkeypatch.setattr(subprocess, "Popen", tripwire)
    monkeypatch.setattr(os, "system", tripwire)
    monkeypatch.setattr(os, "popen", tripwire)

    rules = [
        rule_dict(id="n", action={"type": "notify", "params": {"title": "Build", "text": "failed"}}),
        rule_dict(id="t", action={"type": "task_create", "params": {"title": "Fix build"}}),
        rule_dict(id="r", action={"type": "reminder_create", "params": {"text": "retry", "when": "18:00"}}),
        rule_dict(id="p", action={"type": "preset_run", "params": {"name": "deep-research"}}),
    ]
    eng, log = engine(tmp_path, rules)
    results = eng.evaluate("build.failed", {"status": "failed"})
    assert [r.ok for r in results] == [True, True, True, True]
    assert len(log) == 4


def test_module_source_imports_no_shell_or_network():
    source = Path(triggers.__file__).read_text(encoding="utf-8")
    for forbidden in ("import socket", "import subprocess", "os.system", "os.popen", "import shlex", "import requests", "urllib.request"):
        assert forbidden not in source
