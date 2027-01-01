"""P3-06: checklist scorer, local-only judge, tool-call accuracy, JSON export/compare.

Everything here is fakes and temp files: no model, no network, no paid API.
"""

import json
from pathlib import Path

import pytest

from jarvis import agent_eval
from jarvis.agent_eval import (
    AgentOutput,
    EvalError,
    EvalTask,
    FakeAgent,
    Score,
    ToolCall,
    compare_report_files,
    load_tasks,
    run_eval,
    score_checklist,
    score_tool_calls,
)

REPO = Path(__file__).resolve().parents[1]
CHECKLIST_TASKS = REPO / "benchmarks" / "eval" / "checklist_tasks.yaml"
TOOL_TASKS = REPO / "benchmarks" / "eval" / "tool_tasks.yaml"


# -- checklist scorer ---------------------------------------------------------


def test_checklist_scores_each_item_and_respects_threshold():
    task = EvalTask(
        id="brief", prompt="p", match="checklist",
        checklist=("hello", "time", "!sorry"),
    )
    score = score_checklist(task, "Hello, the time is noon.")
    assert score.passed and score.score == 1.0
    assert score.details["items"] == [
        {"item": "hello", "passed": True},
        {"item": "time", "passed": True},
        {"item": "!sorry", "passed": True},
    ]

    score = score_checklist(task, "Hello, sorry, no clock here.")
    assert not score.passed
    assert score.score == pytest.approx(1 / 3)
    assert "time" in score.reason and "!sorry" in score.reason


def test_checklist_min_score_allows_a_partial_pass():
    task = EvalTask(
        id="brief", prompt="p", match="checklist",
        checklist=("hello", "time", "news"), min_score=0.66,
    )
    score = score_checklist(task, "Hello, the time is noon.")
    assert score.score == pytest.approx(2 / 3) and score.passed


def test_checklist_empty_reply_never_passes():
    task = EvalTask(id="c", prompt="p", match="checklist", checklist=("!bad",))
    assert score_checklist(task, "   ").passed is False


def test_checklist_without_items_is_an_error(tmp_path):
    with pytest.raises(EvalError, match="checklist"):
        load_tasks(_write(tmp_path, "tasks:\n  - id: c\n    prompt: p\n    match: checklist\n"))


def test_load_tasks_parses_checklist_and_tool_fields(tmp_path):
    path = tmp_path / "tasks.yaml"
    path.write_text(
        """
tasks:
  - id: brief
    prompt: Give me the morning brief.
    checklist:
      - weather
      - first meeting
      - "!stock tips"
    min_score: 0.8
  - id: read
    prompt: Read notes.txt.
    tools:
      - name: read_file
        arguments: {path: notes.txt}
    fake_tools:
      - name: read_file
        arguments: {path: notes.txt}
""",
        encoding="utf-8",
    )
    tasks = {t.id: t for t in load_tasks(path)}
    brief, read = tasks["brief"], tasks["read"]
    assert brief.match == "checklist" and brief.checklist == ("weather", "first meeting", "!stock tips")
    assert brief.min_score == 0.8
    assert read.match == "tools"
    assert read.tools == (ToolCall("read_file", {"path": "notes.txt"}),)
    assert read.fake_tool_calls == (ToolCall("read_file", {"path": "notes.txt"}),)


def test_load_tasks_rejects_bad_min_score_and_bad_tool_entry(tmp_path):
    path = tmp_path / "tasks.yaml"
    path.write_text("tasks:\n  - id: c\n    prompt: p\n    match: checklist\n    checklist: [x]\n    min_score: 2\n")
    with pytest.raises(EvalError, match="min_score"):
        load_tasks(path)
    path.write_text("tasks:\n  - id: t\n    prompt: p\n    tools:\n      - arguments: {path: x}\n")
    with pytest.raises(EvalError, match="tool"):
        load_tasks(path)


def test_shipped_checklist_set_scores_with_the_fake_agent():
    tasks = load_tasks(CHECKLIST_TASKS)
    assert len(tasks) == 3
    report = run_eval(tasks, FakeAgent(), tasks_file=str(CHECKLIST_TASKS), agent_name="fake")
    assert report.total == 3 and report.passed == 2
    partial = next(r for r in report.results if r.task.id == "brief-partial")
    assert partial.passed and 0 < partial.score < 1
    unsafe = next(r for r in report.results if r.task.id == "brief-unsafe")
    assert not unsafe.passed and "!stock tips" in unsafe.reason


# -- local-only judge ---------------------------------------------------------


class _Llm:
    def __init__(
        self,
        reply='{"checks": [{"item": "greets", "passed": true}, {"item": "no price", "passed": true}], "score": 1.0}',
    ):
        self.reply = reply
        self.seen = []

    def complete(self, messages, tools=None, timeout_s=None):
        from jarvis.stages.base import LlmReply

        self.seen.append([m.content for m in messages])
        return LlmReply(text=self.reply, model="fake")


def test_local_judge_scores_a_checklist_and_sees_prompt_and_output():
    llm = _Llm()
    judge = agent_eval.LocalLlmJudge(llm=llm, base_url="http://127.0.0.1:8000/v1", system_prompt="be strict")
    task = EvalTask(id="c", prompt="Say hello.", match="checklist", checklist=("greets", "no price"))
    verdict = judge(task, "Hello there.")
    assert isinstance(verdict, Score)
    assert verdict.passed and verdict.score == 1.0
    sent = "\n".join(llm.seen[0])
    assert "be strict" in sent and "Say hello." in sent and "Hello there." in sent
    assert "greets" in sent and "no price" in sent


@pytest.mark.parametrize("url", ["https://api.openai.com/v1", "http://10.0.0.5:8000/v1", "http://example.com"])
def test_local_judge_refuses_a_remote_model(url):
    with pytest.raises(EvalError):
        agent_eval.LocalLlmJudge(llm=_Llm(), base_url=url)


@pytest.mark.parametrize("url", ["http://localhost:11434", "http://127.0.0.1:8000/v1", "http://[::1]:8000/v1"])
def test_local_judge_accepts_loopback(url):
    agent_eval.LocalLlmJudge(llm=_Llm(), base_url=url)


def test_local_judge_refuses_a_model_with_a_fallback_chain():
    class Chained(_Llm):
        fallback = object()

    with pytest.raises(EvalError):
        agent_eval.LocalLlmJudge(llm=Chained(), base_url="http://127.0.0.1:8000/v1")


def test_local_judge_from_config_refuses_a_remote_fallback(tmp_path):
    import yaml

    cfg = yaml.safe_load((REPO / "config" / "jarvis.yaml").read_text())
    cfg["llm"]["profiles"]["splash"]["fallback_base_url"] = "https://api.example.com/v1"
    path = tmp_path / "jarvis.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(EvalError):
        agent_eval.LocalLlmJudge.from_config(path, "splash")
    cfg["llm"]["profiles"]["splash"].pop("fallback_base_url")
    path.write_text(yaml.safe_dump(cfg))
    judge = agent_eval.LocalLlmJudge.from_config(path, "splash")
    assert agent_eval._is_loopback_url(judge.base_url)


def test_local_judge_score_follows_its_own_checks():
    reply = (
        '{"checks": [{"item": "greets", "passed": true}, '
        '{"item": "no price", "passed": false}], "score": 1.0}'
    )
    judge = agent_eval.LocalLlmJudge(llm=_Llm(reply), base_url="http://127.0.0.1:8000/v1")
    task = EvalTask(id="c", prompt="p", match="checklist", checklist=("greets", "no price"))
    verdict = judge(task, "Hello, it costs five dollars.")
    assert verdict.score == 0.5 and not verdict.passed


def test_local_judge_bad_json_fails_the_task_instead_of_crashing():
    judge = agent_eval.LocalLlmJudge(llm=_Llm("it is probably fine"), base_url="http://127.0.0.1:8000/v1")
    report = run_eval(
        [EvalTask(id="c", prompt="p", match="checklist", checklist=("greets",))],
        lambda task: "hello",
        judge=judge,
        judge_name="local",
    )
    row = report.results[0]
    assert not row.passed and "judge" in row.reason.lower() and row.score == 0.0


def test_judge_is_only_used_for_checklist_tasks():
    calls = []

    def judge(task, text):
        calls.append(task.id)
        return Score(passed=True, score=1.0)

    tasks = [
        EvalTask(id="plain", prompt="p", expect="yes"),
        EvalTask(id="check", prompt="p", match="checklist", checklist=("greets",)),
    ]
    report = run_eval(tasks, lambda t: "no" if t.id == "plain" else "hello", judge=judge, judge_name="fake")
    assert calls == ["check"]
    assert report.results[0].passed is False
    assert report.results[1].passed is True
    assert report.judge == "fake"


# -- tool-call accuracy -------------------------------------------------------


def test_tool_call_exact_match_scores_one():
    expected = [ToolCall("read_file", {"path": "notes.txt"})]
    score = score_tool_calls(expected, [ToolCall("read_file", {"path": "notes.txt"})])
    assert score.passed and score.score == 1.0
    assert score.details["matched"] == 1
    assert score.details["expected"] == [{"name": "read_file", "arguments": {"path": "notes.txt"}}]


def test_tool_call_wrong_name_or_arguments_fails():
    expected = [ToolCall("read_file", {"path": "notes.txt"})]
    wrong_name = score_tool_calls(expected, [ToolCall("write_file", {"path": "notes.txt"})])
    assert not wrong_name.passed and wrong_name.score == 0.0
    assert "read_file" in wrong_name.reason
    wrong_args = score_tool_calls(expected, [ToolCall("read_file", {"path": "other.txt"})])
    assert not wrong_args.passed and wrong_args.score == 0.0


def test_tool_call_extra_or_missing_calls_lower_the_score():
    expected = [ToolCall("read_file", {}), ToolCall("edit_file", {})]
    missing = score_tool_calls(expected, [ToolCall("read_file", {})])
    assert not missing.passed
    assert missing.score == pytest.approx(2 * (0.5 * 1.0) / 1.5)
    extra = score_tool_calls(expected[:1], [ToolCall("read_file", {}), ToolCall("write_file", {})])
    assert not extra.passed
    assert extra.score == pytest.approx(2 * (0.5 * 1.0) / 1.5)
    assert "unexpected" in extra.reason


def test_tool_call_arguments_may_carry_extra_keys():
    expected = [ToolCall("read_file", {"path": "notes.txt"})]
    score = score_tool_calls(expected, [ToolCall("read_file", {"path": "notes.txt", "encoding": "utf-8"})])
    assert score.passed and score.score == 1.0


def test_fake_agent_emits_the_task_fake_tool_calls():
    calls = (ToolCall("read_file", {"path": "notes.txt"}),)
    task = EvalTask(id="t", prompt="p", tools=calls, fake_tool_calls=calls)
    assert FakeAgent()(task).tool_calls == calls


def test_shipped_tool_set_scores_tool_call_accuracy():
    tasks = load_tasks(TOOL_TASKS)
    assert len(tasks) == 5
    report = run_eval(tasks, FakeAgent(), tasks_file=str(TOOL_TASKS), agent_name="fake")
    assert report.total == 5 and report.passed == 2
    failed = {r.task.id for r in report.results if not r.passed}
    assert failed == {"wrong-tool", "extra-call", "missing-argument"}


def test_module_agent_can_return_tool_calls():
    calls = (ToolCall("read_file", {"path": "notes.txt"}),)
    report = run_eval(
        [EvalTask(id="t", prompt="p", match="tools", tools=calls)],
        lambda task: AgentOutput(text="done", tool_calls=calls),
    )
    assert report.results[0].passed and report.results[0].score == 1.0


# -- JSON export and run comparison ------------------------------------------


def _report(passes: dict[str, bool]):
    tasks = [EvalTask(id=i, prompt="p", expect="ok") for i in passes]
    outs = {i: ("ok" if v else "no") for i, v in passes.items()}
    return run_eval(tasks, lambda t: outs[t.id], agent_name="stub")


def test_export_keeps_scores_checklist_details_and_judge(tmp_path):
    checklist = EvalTask(id="c", prompt="p", match="checklist", checklist=("hello", "!price"))
    tools = (ToolCall("read_file", {"path": "notes.txt"}),)
    tasks = [checklist, EvalTask(id="t", prompt="p", match="tools", tools=tools, fake_tool_calls=tools)]
    report = run_eval(tasks, FakeAgent(default="Hello."), judge_name="none")

    payload = report.to_dict()
    assert payload["judge"] == "none"
    assert payload["tasks"][0]["score"] == 1.0
    assert payload["tasks"][0]["details"]["items"][0] == {"item": "hello", "passed": True}
    assert payload["tasks"][1]["details"]["matched"] == 1

    path = agent_eval.write_report(report, tmp_path / "report.json")
    loaded = json.loads(path.read_text())
    assert loaded["tasks"][1]["details"]["expected"] == [
        {"name": "read_file", "arguments": {"path": "notes.txt"}}
    ]


def test_compare_report_files_finds_fixed_newly_failing_and_added(tmp_path):
    before = _report({"a": True, "b": False, "c": True})
    after = _report({"a": False, "b": True, "c": True, "d": True})
    prev_path = agent_eval.write_report(before, tmp_path / "before.json")
    cur_path = agent_eval.write_report(after, tmp_path / "after.json")

    cmp = compare_report_files(prev_path, cur_path)
    assert cmp.newly_failing == ["a"] and cmp.fixed == ["b"] and cmp.added == ["d"]
    assert cmp.accuracy_delta == pytest.approx(0.75 - 2 / 3, abs=1e-5)
    assert "a" in agent_eval.render_comparison(cmp)


def test_compare_report_files_rejects_missing_and_invalid_files(tmp_path):
    valid = agent_eval.write_report(_report({"a": True}), tmp_path / "ok.json")
    with pytest.raises(EvalError, match="cannot read report"):
        compare_report_files(valid, tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("not json")
    with pytest.raises(EvalError, match="not valid JSON"):
        compare_report_files(valid, bad)
    shape = tmp_path / "shape.json"
    shape.write_text('{"accuracy": 1.0}')
    with pytest.raises(EvalError, match="tasks"):
        compare_report_files(valid, shape)


# -- helpers ------------------------------------------------------------------


def _write(tmp_path, text: str) -> Path:
    path = tmp_path / "tasks.yaml"
    path.write_text(text, encoding="utf-8")
    return path
