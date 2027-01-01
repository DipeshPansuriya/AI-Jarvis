"""Local-first eval harness: checks, metrics (accuracy/latency/$/energy), CLI.

Synthetic tasks and fake agents only - no model, no network, no live calls.
"""

import json
from pathlib import Path

import pytest

from jarvis import agent_eval, cli
from jarvis.agent_eval import (
    EnergyModel,
    Pricing,
    check_output,
    load_agent,
    load_tasks,
    run_eval,
)

REPO = Path(__file__).resolve().parents[1]
TASKS = REPO / "benchmarks" / "eval" / "synthetic_tasks.yaml"


def test_synthetic_benchmark_scores_five_of_eight():
    tasks = load_tasks(TASKS)
    assert len(tasks) == 8
    report = run_eval(tasks, agent_eval.FakeAgent(), tasks_file=str(TASKS), agent_name="fake")
    assert report.total == 8 and report.passed == 5
    assert report.accuracy == 0.625
    failed = {row.task.id for row in report.results if not row.passed}
    assert failed == {"regex-format", "wrong-answer", "empty-reply"}
    # The empty fake reply is a real empty output, not the default text.
    empty = next(row for row in report.results if row.task.id == "empty-reply")
    assert empty.output == ""


def test_check_kinds():
    ok, reason = check_output(
        agent_eval.EvalTask(id="t", prompt="p", expect="alpha\nbeta", match="contains"),
        "Alpha and beta are here",
    )
    assert ok and reason == ""
    assert not check_output(
        agent_eval.EvalTask(id="t", prompt="p", expect="alpha\ngamma", match="contains"), "alpha beta"
    )[0]
    assert check_output(
        agent_eval.EvalTask(id="t", prompt="p", expect="  hello  ", match="exact"), "hello"
    )[0]
    assert not check_output(
        agent_eval.EvalTask(id="t", prompt="p", expect="hello", match="exact"), "hello!"
    )[0]
    assert check_output(
        agent_eval.EvalTask(id="t", prompt="p", expect=r"^ERROR: disk full", match="regex"), "ERROR: disk full on /"
    )[0]
    assert not check_output(
        agent_eval.EvalTask(id="t", prompt="p", expect=r"^ERROR", match="regex"), "all good"
    )[0]
    assert not check_output(
        agent_eval.EvalTask(id="t", prompt="p", expect='{"status": "ok"}', match="json"),
        '{"status": "ok", "n": 1}',
    )[0]
    assert check_output(
        agent_eval.EvalTask(id="t", prompt="p", expect='{"status": "ok"}', match="json"),
        '{"status": "ok"}',
    )[0]
    passed, reason = check_output(
        agent_eval.EvalTask(id="t", prompt="p", expect="x", match="magic"), "x"
    )
    assert not passed and "unknown match kind" in reason


def test_percentile_nearest_rank():
    assert agent_eval.percentile([1, 2, 3, 4], 50) == 2
    assert agent_eval.percentile([1, 2, 3, 4], 95) == 4
    assert agent_eval.percentile([1, 2, 3, 4], 100) == 4
    assert agent_eval.percentile([], 95) == 0.0
    assert agent_eval.percentile([7], 50) == 7


def test_latency_cost_energy_are_first_class():
    tasks = [
        agent_eval.EvalTask(id="a", prompt="one two", expect="yes", fake_reply="yes"),
        agent_eval.EvalTask(id="b", prompt="three four five", expect="no", fake_reply="no"),
    ]
    pricing = Pricing(input_per_1k_usd=2.0, output_per_1k_usd=4.0, source="test")
    energy = EnergyModel(params=1_000_000_000, joules_per_flop=2e-12)
    report = run_eval(tasks, agent_eval.FakeAgent(), pricing=pricing, energy=energy)

    # Token counts are whitespace estimates: 2 in / 1 out for task a, 3/1 for b.
    assert report.results[0].input_tokens == 2
    assert report.results[0].output_tokens == 1
    expected_cost = (2 / 1000 * 2.0) + (1 / 1000 * 4.0) + (3 / 1000 * 2.0) + (1 / 1000 * 4.0)
    assert report.total_cost_usd == pytest.approx(expected_cost)
    expected_flops = 2 * 1_000_000_000 * (2 + 1 + 3 + 1)
    assert report.total_flops == expected_flops
    assert report.total_energy_j == pytest.approx(expected_flops * 2e-12)
    assert report.latency_p50_ms <= report.latency_p95_ms <= report.latency_max_ms
    assert report.total_latency_ms == pytest.approx(sum(r.latency_ms for r in report.results))


def test_agent_error_is_a_failed_task_and_still_counts_in_accuracy():
    def broken(task):
        raise RuntimeError("model exploded")

    report = run_eval(
        [agent_eval.EvalTask(id="ok", prompt="p", expect="x"), agent_eval.EvalTask(id="bad", prompt="p", expect="x")],
        lambda task: "x" if task.id == "ok" else (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert report.accuracy == 0.5
    failed = next(row for row in report.results if row.task.id == "bad")
    assert not failed.passed and "RuntimeError: boom" in failed.error
    assert failed.latency_ms >= 0


def test_report_to_dict_shape_and_rounding():
    report = run_eval(
        load_tasks(TASKS)[:2],
        agent_eval.FakeAgent(),
        pricing=Pricing(input_per_1k_usd=1.0, output_per_1k_usd=2.0, source="test"),
    )
    payload = report.to_dict()
    assert payload["tasks_total"] == 2 and payload["tasks_passed"] == 2
    assert set(payload["latency"]) == {"p50_ms", "p95_ms", "max_ms", "total_ms"}
    assert set(payload["cost"]) == {"total_usd", "input_per_1k_usd", "output_per_1k_usd", "source"}
    assert set(payload["energy"]) == {
        "total_j", "total_flops", "params", "joules_per_flop", "flops_per_param", "note",
    }
    for row in payload["tasks"]:
        assert {"id", "passed", "latency_ms", "cost_usd", "energy_j", "flops", "output"} <= set(row)
        assert isinstance(row["flops"], int)


def test_load_agent_module_and_errors(tmp_path, monkeypatch):
    module = tmp_path / "my_agent.py"
    module.write_text(
        "def respond(task):\n    return 'answer for ' + task.id\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    agent = load_agent("module:my_agent:respond")
    assert agent(load_tasks(TASKS)[0]) == "answer for greeting"

    with pytest.raises(agent_eval.EvalError, match="cannot load agent"):
        load_agent("module:no_such_module:run")
    with pytest.raises(agent_eval.EvalError, match="unknown agent"):
        load_agent("gpt-4")


def test_cli_eval_writes_json_report_and_honours_fail_under(tmp_path, capsys):
    out = tmp_path / "report.json"
    assert cli.main(["eval", "--tasks", str(TASKS), "--json", "--out", str(out),
                     "--input-price-per-1k", "0.5", "--output-price-per-1k", "1.5"]) == 0
    payload = json.loads(out.read_text())
    assert payload["accuracy"] == 0.625
    assert payload["cost"]["input_per_1k_usd"] == 0.5
    assert payload["cost"]["source"] == "CLI flags"
    assert payload["energy"]["total_flops"] > 0

    # --json prints the report itself; text mode prints the table.
    assert cli.main(["eval", "--tasks", str(TASKS), "--limit", "2"]) == 0
    text = capsys.readouterr().out
    assert "accuracy:" in text and "greeting" in text

    assert cli.main(["eval", "--tasks", str(TASKS), "--fail-under", "1.0"]) == 1
    capsys.readouterr()
    assert cli.main(["eval", "--tasks", str(TASKS), "--fail-under", "0.5"]) == 0


def test_cli_eval_missing_tasks_is_clean_error(tmp_path, capsys):
    assert cli.main(["eval", "--tasks", str(tmp_path / "nope.yaml")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:")
    assert "Traceback" not in err