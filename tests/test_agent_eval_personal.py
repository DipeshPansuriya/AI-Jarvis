"""Personal regression set + eval history/compare/trend (row 2387, W4). No model, no network."""

import json
import os
import stat

import pytest

from jarvis import agent_eval, cli
from jarvis.agent_eval import AgentOutput, EvalTask, check_output
from jarvis.feedback import FeedbackStore


@pytest.fixture
def fb(tmp_path):
    return FeedbackStore(tmp_path / "fb.db")


def _task(**kw):
    base = dict(id="p1", prompt="q", match="personal")
    base.update(kw)
    return EvalTask(**base)


# -- the personal check -------------------------------------------------------


def test_down_case_fails_when_the_bad_reply_comes_back():
    task = _task(avoid="The capital of France is Lyon.")
    ok, why = check_output(task, "The capital of France is Lyon.")
    assert not ok and "not helpful" in why
    ok, _ = check_output(task, "Paris is the capital of France.")
    assert ok


def test_down_case_with_expected_words():
    task = _task(avoid="Lyon", expect="Paris | France")
    assert check_output(task, "It is Paris, in France.")[0]
    ok, why = check_output(task, "Something else entirely")
    assert not ok and "missing" in why


def test_up_case_keeps_the_good_reply_close():
    task = _task(keep="Your meeting is at three pm in the blue room")
    assert check_output(task, "Your meeting is at three pm in the blue room.")[0]
    ok, why = check_output(task, "Bananas are yellow")
    assert not ok and "liked" in why


def test_empty_reply_never_passes_a_personal_case():
    assert check_output(_task(avoid="x"), "   ")[0] is False


# -- from feedback rows to tasks ---------------------------------------------------


def test_only_marked_turns_become_tasks(fb):
    a = fb.record("down", "capital of France?", "Lyon.")
    fb.record("down", "not marked", "no")
    c = fb.record("up", "time?", "It is three pm.")
    fb.mark_for_eval(a, expected="Paris")
    fb.mark_for_eval(c)
    tasks = {t.id: t for t in agent_eval.load_personal_tasks(fb)}
    assert set(tasks) == {f"personal-{a}", f"personal-{c}"}
    down, up = tasks[f"personal-{a}"], tasks[f"personal-{c}"]
    assert down.match == "personal" and down.avoid == "Lyon." and down.expect == "Paris"
    assert up.keep == "It is three pm." and up.avoid == ""
    assert "personal" in down.tags and "down" in down.tags


def test_no_feedback_gives_no_tasks(fb):
    assert agent_eval.load_personal_tasks(fb) == []


# -- history, compare, trend ----------------------------------------------------------


def _report(passes: dict[str, bool]):
    tasks = [EvalTask(id=i, prompt="p", expect="ok") for i in passes]
    outs = {i: ("ok" if v else "no") for i, v in passes.items()}
    return agent_eval.run_eval(tasks, lambda t: outs[t.id], agent_name="x")


def test_summary_history_roundtrip_is_private_and_capped(tmp_path, monkeypatch):
    path = tmp_path / "h" / "hist.jsonl"
    monkeypatch.setattr(agent_eval, "HISTORY_MAX", 3)
    for n in range(5):
        agent_eval.append_history(path, agent_eval.summarize(_report({"a": n % 2 == 0}), label="L"))
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    rows = agent_eval.load_history(path)
    assert len(rows) == 3 and rows[-1]["label"] == "L"
    assert "output" not in json.dumps(rows)  # no model text in the history


def test_history_ignores_bad_lines(tmp_path):
    path = tmp_path / "h.jsonl"
    path.write_text('not json\n{"label": "L", "tasks": {"a": true}}\n[1]\n')
    assert len(agent_eval.load_history(path)) == 1


def test_compare_finds_fixed_and_newly_failing():
    prev = agent_eval.summarize(_report({"a": True, "b": False, "c": True}), label="L")
    cur = agent_eval.summarize(_report({"a": False, "b": True, "c": True, "d": True}), label="L")
    cmp = agent_eval.compare_runs(prev, cur)
    assert cmp.fixed == ["b"] and cmp.newly_failing == ["a"] and cmp.added == ["d"]
    assert cmp.accuracy_delta == pytest.approx(0.75 - 2 / 3, abs=1e-5)
    text = agent_eval.render_comparison(cmp)
    assert "newly failing" in text and "a" in text and "fixed" in text


def test_compare_with_no_previous_run_says_so():
    cur = agent_eval.summarize(_report({"a": True}), label="L")
    assert "first run" in agent_eval.render_comparison(agent_eval.compare_runs(None, cur)).lower()


def test_trend_line_shows_pass_rates_oldest_first():
    rows = [{"accuracy": 0.0}, {"accuracy": 0.5}, {"accuracy": 1.0}]
    line = agent_eval.trend_line(rows)
    assert line.startswith("trend: ") and "0%" in line and "100%" in line
    assert line.index("0%") < line.index("100%")
    assert agent_eval.trend_line([]) == "trend: no earlier runs"


# -- combined run ---------------------------------------------------------------------


def test_run_personal_runs_personal_and_suite_and_tracks_history(fb, tmp_path):
    fid = fb.record("down", "capital of France?", "Lyon.")
    fb.mark_for_eval(fid, expected="Paris")
    suite = agent_eval.load_tasks(agent_eval.DEFAULT_TASKS)
    hist = tmp_path / "hist.jsonl"
    reply = {"capital of France?": "Paris."}
    agent = lambda t: reply.get(t.prompt, t.fake_reply or "i do not know")  # noqa: E731
    first = agent_eval.run_personal(fb, suite, agent, history_path=hist, agent_name="stub")
    assert first.report.total == len(suite) + 1
    assert first.personal_total == 1 and first.personal_passed == 1
    assert first.comparison.previous is None
    reply["capital of France?"] = "Lyon."  # the model regresses
    second = agent_eval.run_personal(fb, suite, agent, history_path=hist, agent_name="stub")
    assert second.comparison.newly_failing == [f"personal-{fid}"]
    assert second.comparison.previous is not None
    text = agent_eval.render_personal(second)
    assert "My checks: 0/1" in text and "newly failing" in text and "trend:" in text
    assert len(agent_eval.load_history(hist)) == 2


def test_run_personal_without_marked_turns_still_runs_the_suite(fb, tmp_path):
    suite = agent_eval.load_tasks(agent_eval.DEFAULT_TASKS)
    res = agent_eval.run_personal(fb, suite, agent_eval.FakeAgent(), history_path=tmp_path / "h.jsonl")
    assert res.personal_total == 0 and res.report.total == len(suite)
    assert "No personal checks yet" in agent_eval.render_personal(res)


def test_no_history_flag_writes_nothing(fb, tmp_path):
    hist = tmp_path / "h.jsonl"
    suite = agent_eval.load_tasks(agent_eval.DEFAULT_TASKS)
    agent_eval.run_personal(fb, suite, agent_eval.FakeAgent(), history_path=None)
    assert not hist.exists()


# -- the local agent only talks to this Mac ---------------------------------------------


class _Llm:
    def __init__(self):
        self.seen = []

    def complete(self, messages, tools=None, timeout_s=None):
        from jarvis.stages.base import LlmReply

        self.seen.append([m.content for m in messages])
        return LlmReply(text="Paris.", model="m")


def test_local_agent_uses_the_configured_model():
    llm = _Llm()
    agent = agent_eval.LocalLlmAgent(llm=llm, base_url="http://127.0.0.1:8000/v1", system_prompt="be brief")
    out = agent(EvalTask(id="t", prompt="capital of France?"))
    assert out.text == "Paris." and llm.seen[0] == ["be brief", "capital of France?"]


@pytest.mark.parametrize("url", ["https://api.openai.com/v1", "http://10.0.0.5:8000/v1", "http://example.com"])
def test_local_agent_refuses_a_remote_model(url):
    with pytest.raises(agent_eval.EvalError):
        agent_eval.LocalLlmAgent(llm=_Llm(), base_url=url)


@pytest.mark.parametrize("url", ["http://localhost:11434", "http://127.0.0.1:8000/v1", "http://[::1]:8000/v1"])
def test_local_agent_accepts_loopback(url):
    agent_eval.LocalLlmAgent(llm=_Llm(), base_url=url)


# -- CLI --------------------------------------------------------------------------------


def test_cli_eval_personal(fb, tmp_path, capsys):
    fid = fb.record("down", "capital of France?", "Lyon.")
    fb.mark_for_eval(fid)
    hist = tmp_path / "hist.jsonl"
    argv = ["eval", "--personal", "--feedback-db", str(fb.path), "--history", str(hist)]
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "My checks: 1/1" in out and "first run" in out.lower()
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "no change" in out.lower() or "same as last run" in out.lower()
    assert len(agent_eval.load_history(hist)) == 2


def test_cli_eval_personal_json(fb, tmp_path, capsys):
    fb.mark_for_eval(fb.record("down", "q", "bad"))
    argv = ["eval", "--personal", "--json", "--feedback-db", str(fb.path), "--no-history"]
    assert cli.main(argv) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["personal"]["total"] == 1 and data["comparison"]["previous"] is None


def test_plain_eval_is_unchanged(capsys):
    assert cli.main(["eval"]) == 0
    assert "5/8 passed" in capsys.readouterr().out


# -- lane X1 (row 2394): rows 18 and 19 ---------------------------------------------------


@pytest.mark.parametrize("url", ["http://evil.localhost:8000/v1", "http://localhost.evil.com/v1", "http://a.b.localhost"])
def test_localhost_lookalikes_are_not_loopback(url):
    assert not agent_eval._is_loopback_url(url)
    with pytest.raises(agent_eval.EvalError):
        agent_eval.LocalLlmAgent(llm=_Llm(), base_url=url)


@pytest.mark.parametrize("profile", [
    {"base_url": "http://127.0.0.1:8000/v1", "fallback_base_url": "https://api.openai.com/v1"},
    {"base_url": "http://127.0.0.1:8000/v1", "fallback": "cloud"},
    {"base_url": "http://127.0.0.1:8000/v1", "fallbacks": ["http://127.0.0.1:1", "https://x.example.com"]},
    {"base_url": "http://127.0.0.1:8000/v1", "extra": {"endpoint": "https://api.example.com/v1"}},
    {"base_url": "http://127.0.0.1:8000/v1", "proxy_url": "http://10.0.0.5:3128"},
    {"base_url": "http://127.0.0.1:8000/v1", "api_host": "api.example.com"},
    {"base_url": ""},
])
def test_every_hop_of_a_profile_must_be_this_mac(profile):
    with pytest.raises(agent_eval.EvalError):
        agent_eval.assert_profile_is_local(profile)


def test_a_plain_local_profile_passes_the_hop_check():
    agent_eval.assert_profile_is_local({
        "stage": "openai_compatible", "base_url": "http://127.0.0.1:8000/v1", "model": "m",
        "fallback": None, "fallbacks": [], "api_key": None,
    })
    agent_eval.assert_profile_is_local({"base_url": "http://[::1]:8000/v1", "extra_url": "http://localhost:1/x"})


def test_a_model_object_with_a_fallback_chain_is_refused():
    class Chained(_Llm):
        fallback = object()

    with pytest.raises(agent_eval.EvalError):
        agent_eval.LocalLlmAgent(llm=Chained(), base_url="http://127.0.0.1:8000/v1")


def test_from_config_refuses_a_remote_fallback(tmp_path):
    import shutil

    import yaml

    cfg = yaml.safe_load((agent_eval.REPO_ROOT / "config" / "jarvis.yaml").read_text())
    cfg["llm"]["profiles"]["splash"]["fallback_base_url"] = "https://api.example.com/v1"
    path = tmp_path / "jarvis.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(agent_eval.EvalError):
        agent_eval.LocalLlmAgent.from_config(path, "splash")
    cfg["llm"]["profiles"]["splash"].pop("fallback_base_url")
    path.write_text(yaml.safe_dump(cfg))
    agent_eval.LocalLlmAgent.from_config(path, "splash")  # clean local profile still loads
