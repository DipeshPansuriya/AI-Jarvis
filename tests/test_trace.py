"""Tool-call trace records for the UI trace cards (ledger row 2352 item 3)."""

import json
import threading

from jarvis.tools import ToolRegistry, ToolSpec
from jarvis.trace import TraceRecorder, summarize_args


def _registry():
    reg = ToolRegistry()
    reg.register(ToolSpec("add", "adds", {"type": "object", "properties": {}}, lambda a=0, b=0: a + b))
    reg.register(ToolSpec("boom", "fails", {"type": "object", "properties": {}}, lambda: 1 / 0))
    return reg


def test_wrap_records_name_args_result_and_duration():
    rec = TraceRecorder()
    reg = rec.wrap(_registry())
    assert reg.execute("add", {"a": 2, "b": 3}) == "5"
    (card,) = rec.drain()
    assert card["name"] == "add" and card["ok"] is True
    assert card["args_summary"] == "a=2, b=3"
    assert card["result_summary"] == "5"
    assert card["duration_ms"] >= 0 and card["started_at"]


def test_proxy_is_drop_in_for_the_registry():
    inner = _registry()
    reg = TraceRecorder().wrap(inner)
    assert reg.names() == inner.names()
    assert reg.schemas() == inner.schemas()


def test_failed_and_unknown_tools_are_recorded_as_not_ok():
    rec = TraceRecorder()
    reg = rec.wrap(_registry())
    assert reg.execute("boom", {}).startswith("error:")
    assert reg.execute("nope", {}).startswith("error: unknown tool")
    cards = rec.drain()
    assert [c["ok"] for c in cards] == [False, False]
    assert cards[0]["name"] == "boom"


def test_drain_clears_and_snapshot_does_not():
    rec = TraceRecorder()
    reg = rec.wrap(_registry())
    reg.execute("add", {"a": 1})
    assert len(rec.snapshot()) == 1 and len(rec.snapshot()) == 1
    assert len(rec.drain()) == 1 and rec.drain() == []


def test_secrets_in_args_and_results_are_scrubbed_and_long_text_truncated():
    assert "sk-live" not in summarize_args({"api_key": "sk-live-123456", "q": "hi"})
    assert "q=hi" in summarize_args({"api_key": "sk-live-123456", "q": "hi"})
    assert len(summarize_args({"text": "x" * 1000})) <= 160
    rec = TraceRecorder(env_values=["topsecret-value-77"])
    rec.record("t", {}, "password is topsecret-value-77 " + "y" * 1000, 1.0)
    card = rec.drain()[0]
    assert "topsecret-value-77" not in card["result_summary"]
    assert len(card["result_summary"]) <= 240


def test_ring_buffer_keeps_only_the_latest_and_ids_increase():
    rec = TraceRecorder(max_records=3)
    for i in range(5):
        rec.record("t", {"i": i}, "ok", 0.1)
    cards = rec.drain()
    assert [c["id"] for c in cards] == [3, 4, 5]


def test_thread_safe_and_json_serialisable():
    rec = TraceRecorder(max_records=1000)

    def work():
        for _ in range(50):
            rec.record("t", {}, "ok", 0.1)

    threads = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    cards = rec.drain()
    assert len(cards) == 200 and len({c["id"] for c in cards}) == 200
    json.dumps(cards)


def test_n3_summaries_scrub_free_text_secrets():
    from jarvis.trace import summarize_result

    out = summarize_args({"query": "use sk-abcdefghijklmnopqrstuv1234 and password=hunter2hunter2"})
    assert "sk-abcdef" not in out and "hunter2hunter2" not in out
    res = summarize_result("Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123 token=abcd1234efgh")
    assert "abcdefghijklmnop" not in res and "abcd1234efgh" not in res


def test_j28_hostile_trace_input_is_capped_scrubbed_and_one_line(tmp_path, monkeypatch):
    """J-28: a 1 MB string, control characters and a key-shaped value cannot escape the card caps."""
    monkeypatch.setenv("HOME", str(tmp_path))
    huge = "A" * 1_000_000
    key = "sk-" + "q" * 48
    controls = "start\n\t\x00\x01\x1b[31mred\x1b[0m end"

    card = TraceRecorder().record(
        "hostile",
        {"api_key": key, "text": huge, "control": controls},
        controls + " " + key + " " + huge,
        1.25,
    )
    assert len(card["args_summary"]) <= 160
    assert len(card["result_summary"]) <= 240
    assert key not in card["args_summary"] and key not in card["result_summary"]
    assert "\n" not in card["args_summary"] and "\n" not in card["result_summary"]
    assert "\t" not in card["result_summary"]
    assert card["result_summary"].startswith("start") and "red" in card["result_summary"]
    assert card["result_summary"].endswith("…")  # visibly cut, not silently grown
    assert len(json.dumps(card)) < 4096
