"""P3-01 (C-OJ-07): optional session compression for long chats.

The flag is `chat.compress_after_turns` (default 0 = off). When on, the
oldest turns are replaced by one summary written by a LOCAL LLM (a fake
here) and the newest turns are sent untouched. The summary is a marked
system message, never a fake user/assistant turn.
"""

import copy

import pytest

from jarvis import dashboard_data
from jarvis.config import JarvisConfig
from jarvis.session_compression import (
    SUMMARY_PREFIX,
    SessionCompressor,
    compress_chat_history,
    is_summary_text,
    local_llm_refusal,
    summary_message,
)
from jarvis.stages.base import LlmReply

CONFIG_PATH = dashboard_data.DEFAULT_CONFIG
REPLY = "Here is the answer."


class FakeLocalLlm:
    """A loopback "local" LLM: one summary call, one answer call."""

    base_url = "http://127.0.0.1:8000/v1"
    model = "fake-local-model"

    def __init__(self, summary="The user planned a trip to Kyoto in April.", fail=None, text=None):
        self.summary = summary
        self.fail = fail
        self.text = text
        self.calls: list[list] = []
        self.timeouts: list[float | None] = []

    def complete(self, messages, tools=None, timeout_s=None):
        self.calls.append(list(messages))
        self.timeouts.append(timeout_s)
        first = messages[0].content if messages else ""
        is_summary_call = "You compress a chat transcript" in first
        if is_summary_call:
            if self.fail is not None:
                raise self.fail
            return LlmReply(text=self.summary, model=self.model)
        return LlmReply(text=self.text if self.text is not None else REPLY, model=self.model)


def _history(turns: int) -> list[dict]:
    out: list[dict] = []
    for i in range(turns):
        out.append({"role": "user", "content": f"question {i}"})
        out.append({"role": "assistant", "content": f"answer {i}"})
    return out


def _cfg(**chat) -> JarvisConfig:
    cfg = JarvisConfig.load(CONFIG_PATH, user_config=False)
    raw = copy.deepcopy(cfg.raw)
    raw["chat"] = {
        "compress_after_turns": 0,
        "keep_recent_turns": 4,
        **chat,
    }
    return JarvisConfig.from_dict(raw, cfg.path)


# -- config flag ------------------------------------------------------------


def test_shipped_config_summarises_long_chats():
    cfg = JarvisConfig.load(CONFIG_PATH, user_config=False)
    assert cfg.raw["chat"]["compress_after_turns"] == 20
    assert cfg.chat_cfg()["compress_after_turns"] == 20


def test_missing_chat_section_means_off():
    cfg = JarvisConfig.load(CONFIG_PATH, user_config=False)
    raw = copy.deepcopy(cfg.raw)
    raw.pop("chat", None)
    without = JarvisConfig.from_dict(raw)
    assert without.chat_cfg()["compress_after_turns"] == 0
    assert SessionCompressor.from_config(without.chat_cfg(), FakeLocalLlm()).enabled is False


def test_flag_off_never_calls_the_llm():
    llm = FakeLocalLlm()
    out = compress_chat_history(_history(20), llm, {"compress_after_turns": 0})
    assert out.compressed is False
    assert llm.calls == []
    assert [m.content for m in out.messages] == [
        m["content"] for m in _history(20)
    ]


def test_short_session_is_left_alone():
    llm = FakeLocalLlm()
    out = compress_chat_history(_history(3), llm, {
        "compress_after_turns": 8, "keep_recent_turns": 4,
    })
    assert out.compressed is False
    assert llm.calls == []
    assert len(out.messages) == 6


# -- compression behaviour --------------------------------------------------


def test_oldest_turns_are_summarized_and_recent_turns_untouched():
    llm = FakeLocalLlm()
    history = _history(8)
    out = compress_chat_history(history, llm, {
        "compress_after_turns": 5, "keep_recent_turns": 3,
    })
    assert out.compressed is True
    assert out.summarized_turns == 5 and out.kept_turns == 3
    # one marked summary replaces the five old turns; the three newest ride verbatim
    assert len(out.messages) == 1 + 6
    assert out.messages[0].role == "system"
    assert out.messages[0].content.startswith(SUMMARY_PREFIX)
    assert llm.summary in out.messages[0].content
    assert [(m.role, m.content) for m in out.messages[1:]] == [
        ("user", "question 5"), ("assistant", "answer 5"),
        ("user", "question 6"), ("assistant", "answer 6"),
        ("user", "question 7"), ("assistant", "answer 7"),
    ]
    rendered = "\n".join(m.content for m in out.messages)
    assert "question 0" not in rendered and "answer 0" not in rendered


def test_summary_is_marked_and_returned_as_such():
    llm = FakeLocalLlm(summary="They agreed on a Thursday deadline.")
    out = compress_chat_history(_history(6), llm, {
        "compress_after_turns": 4, "keep_recent_turns": 2,
    })
    assert out.summary == "They agreed on a Thursday deadline."
    assert is_summary_text(out.messages[0].content)
    stored = out.to_history()
    assert stored[0] == {
        "role": "system",
        "content": f"{SUMMARY_PREFIX}\nThey agreed on a Thursday deadline.",
        "summary": True,
    }
    # a client that stores this history gets the summary back in, not counted
    # as a turn and not summarized twice
    second = FakeLocalLlm(summary="They agreed on a Thursday deadline and a venue.")
    out2 = compress_chat_history(stored + _history(4), second, {
        "compress_after_turns": 4, "keep_recent_turns": 2,
    })
    assert out2.compressed is True
    summarizer_text = second.calls[0][-1].content
    assert "Summary so far:" in summarizer_text
    assert "They agreed on a Thursday deadline." in summarizer_text
    assert sum(1 for m in out2.messages if is_summary_text(m.content)) == 1


def test_summary_is_capped_to_summary_max_chars():
    llm = FakeLocalLlm(summary="x" * 5000)
    out = compress_chat_history(_history(6), llm, {
        "compress_after_turns": 4, "keep_recent_turns": 2, "summary_max_chars": 100,
    })
    assert out.compressed is True
    assert out.summary is not None
    assert len(out.summary) == 100


def test_old_transcript_handed_to_summarizer_is_capped():
    llm = FakeLocalLlm()
    history = [{"role": "user", "content": f"u{i} " + "z" * 3000} for i in range(6)]
    out = compress_chat_history(history, llm, {
        "compress_after_turns": 4,
        "keep_recent_turns": 2,
        "summary_input_max_chars": 500,
    })
    assert out.compressed is True
    assert len(llm.calls[0][-1].content) <= 503  # 500 + the "..." marker


def test_summarizer_timeout_is_passed_through():
    llm = FakeLocalLlm()
    compress_chat_history(_history(6), llm, {
        "compress_after_turns": 4, "keep_recent_turns": 2, "summary_timeout_s": 7,
    })
    assert llm.timeouts[0] == 7.0


def test_max_recent_messages_cap_keeps_the_summary():
    llm = FakeLocalLlm()
    out = compress_chat_history(
        _history(12),
        llm,
        {"compress_after_turns": 4, "keep_recent_turns": 10},
        max_recent_messages=12,
    )
    assert out.compressed is True
    assert is_summary_text(out.messages[0].content)
    # whole turns moved into the summary until the recent window fits the cap
    assert out.kept_turns == 6
    assert len(out.messages) == 1 + 12
    assert [m.content for m in out.messages[-12:]] == [
        item for i in range(6, 12) for item in (f"question {i}", f"answer {i}")
    ]


# -- local-only guard -------------------------------------------------------


def test_non_loopback_llm_is_refused():
    llm = FakeLocalLlm()
    llm.base_url = "https://inference-api.nousresearch.com/v1"
    out = compress_chat_history(_history(8), llm, {
        "compress_after_turns": 4, "keep_recent_turns": 2,
    })
    assert out.compressed is False
    assert llm.calls == []
    assert "loopback" in out.reason
    assert local_llm_refusal(llm) is not None


def test_cloud_model_tag_is_refused_even_on_loopback():
    llm = FakeLocalLlm()
    llm.model = "deepseek-v4.1-flash:cloud"
    out = compress_chat_history(_history(8), llm, {
        "compress_after_turns": 4, "keep_recent_turns": 2,
    })
    assert out.compressed is False
    assert llm.calls == []
    assert "cloud" in out.reason


def test_client_without_a_base_url_is_refused():
    class NoUrl:
        model = "something"

        def complete(self, messages, tools=None):
            raise AssertionError("must not be called")

    assert local_llm_refusal(NoUrl()) is not None


# -- best effort ------------------------------------------------------------


def test_failed_summary_leaves_history_unchanged():
    llm = FakeLocalLlm(fail=RuntimeError("model down"))
    history = _history(8)
    out = compress_chat_history(history, llm, {
        "compress_after_turns": 4, "keep_recent_turns": 2,
    })
    assert out.compressed is False
    assert "summary unavailable" in out.reason
    assert [m.content for m in out.messages] == [h["content"] for h in history]


def test_empty_summary_leaves_history_unchanged():
    llm = FakeLocalLlm(summary="   ")
    history = _history(8)
    out = compress_chat_history(history, llm, {
        "compress_after_turns": 4, "keep_recent_turns": 2,
    })
    assert out.compressed is False
    assert [m.content for m in out.messages] == [h["content"] for h in history]


def test_malformed_history_entries_are_ignored():
    llm = FakeLocalLlm()
    history = [
        "junk", 7, {"role": "tool", "content": "x"},
        {"role": "system", "content": "not a summary"},
        {"role": "user", "content": "  "},
        {"role": "user", "content": "kept question"},
        {"role": "assistant", "content": "kept answer"},
    ]
    out = compress_chat_history(history, llm, {"compress_after_turns": 4})
    assert out.compressed is False
    assert [(m.role, m.content) for m in out.messages] == [
        ("user", "kept question"), ("assistant", "kept answer"),
    ]


# -- shared chat path -------------------------------------------------------


def _app(cfg: JarvisConfig) -> dashboard_data.DashboardData:
    app = dashboard_data.DashboardData.__new__(dashboard_data.DashboardData)
    app.cfg = lambda: cfg
    return app


def test_dashboard_chat_compresses_long_history(monkeypatch):
    import jarvis.stages as stages

    llm = FakeLocalLlm(summary="Earlier they chose Lisbon for the offsite.")
    monkeypatch.setattr(stages, "build_llm", lambda profile: llm)
    app = _app(_cfg(compress_after_turns=4, keep_recent_turns=2))

    payload = app.chat("and the venue?", history=_history(5))

    assert payload["ok"] is True
    assert payload["data"]["reply"] == REPLY
    assert payload["data"]["summary"] == {
        "text": "Earlier they chose Lisbon for the offsite.",
        "replaced_turns": 3,
        "kept_turns": 2,
    }
    assert payload["data"]["history"][0]["summary"] is True
    # call 1 is the summary, call 2 is the answer with summary + two recent turns
    assert len(llm.calls) == 2
    answer = llm.calls[1]
    assert answer[0].role == "system"  # the date/honesty system prompt
    assert is_summary_text(answer[1].content)
    assert [m.content for m in answer[2:]] == [
        "question 3", "answer 3", "question 4", "answer 4", "and the venue?",
    ]


def test_dashboard_chat_flag_off_sends_no_summary(monkeypatch):
    import jarvis.stages as stages

    llm = FakeLocalLlm()
    monkeypatch.setattr(stages, "build_llm", lambda profile: llm)
    app = _app(_cfg())  # shipped default: off

    payload = app.chat("hello", history=_history(10))

    assert payload["ok"] is True
    assert "summary" not in payload["data"]
    assert len(llm.calls) == 1
    assert all(not is_summary_text(m.content) for m in llm.calls[0])


def test_dashboard_chat_keeps_history_cap_when_compression_off(monkeypatch):
    import jarvis.stages as stages

    llm = FakeLocalLlm()
    monkeypatch.setattr(stages, "build_llm", lambda profile: llm)
    app = _app(_cfg())

    app.chat("hello", history=_history(20))

    # system prompt + MAX_HISTORY history messages + the new user message
    assert len(llm.calls[0]) == 1 + dashboard_data.MAX_HISTORY + 1


def test_dashboard_chat_failed_summary_still_answers(monkeypatch):
    import jarvis.stages as stages

    llm = FakeLocalLlm(fail=RuntimeError("no model"))
    monkeypatch.setattr(stages, "build_llm", lambda profile: llm)
    app = _app(_cfg(compress_after_turns=4, keep_recent_turns=2))

    payload = app.chat("still there?", history=_history(5))

    assert payload["ok"] is True
    assert payload["data"]["reply"] == REPLY
    assert "summary" not in payload["data"]


def test_summary_message_helper():
    message = summary_message("short recap")
    assert message.role == "system"
    assert message.content == f"{SUMMARY_PREFIX}\nshort recap"
    assert is_summary_text(message.content)
