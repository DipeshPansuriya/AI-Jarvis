"""Row 2327: reasoning/thinking never leaks into a reply or speech.

Covers the pure filter (tagged blocks, unclosed blocks, stray closing tags,
leading prose preambles, partial tags split across deltas) and the
"reasoning-only yields nothing" rule. The LLM/pipeline/UI tests live in
test_llm.py, test_pipeline_e2e.py and test_desktop_qt.py.
"""

import pytest

from jarvis.stages.reasoning import (
    REASONING_FIELDS,
    ReasoningFilter,
    message_text,
    public_reply_text,
    strip_reasoning_preamble,
)


def test_strips_paired_think_block_and_keeps_answer():
    text = "<think>internal chain of thought</think>The answer is 42."
    assert public_reply_text(text) == "The answer is 42."


def test_strips_other_reasoning_tags_case_insensitive():
    for opener, closer in (
        ("<reasoning>", "</reasoning>"),
        ("<thinking>", "</thinking>"),
        ("<thought>", "</thought>"),
        ("<scratchpad>", "</scratchpad>"),
    ):
        text = f"{opener}secret{closer}Visible answer."
        assert public_reply_text(text) == "Visible answer.", opener


def test_strips_unclosed_block_to_end():
    assert public_reply_text("<think>only reasoning, never closed") == ""


def test_strips_stray_closing_tag():
    assert public_reply_text("Visible answer.</think>") == "Visible answer."


def test_reasoning_only_is_empty():
    assert public_reply_text("<think>just thinking</think>") == ""
    assert public_reply_text("") == ""
    assert public_reply_text(None) == ""


def test_strips_leading_prose_preamble():
    assert public_reply_text("Let me think about this. The answer is 42.") == "The answer is 42."
    assert public_reply_text("Reasoning: I need to check the sky. It is sunny.") == (
        "It is sunny."
    )
    assert public_reply_text("Okay, so I will analyze the request. Done.") == "Done."


def test_normal_text_is_untouched():
    assert public_reply_text("I think it's going to rain.") == "I think it's going to rain."
    assert public_reply_text("So, let's go.") == "So, let's go."
    assert public_reply_text("3 < 5 and 2 < 4") == "3 < 5 and 2 < 4"
    assert public_reply_text("Use < as a less-than sign.") == "Use < as a less-than sign."


def test_incremental_filter_handles_partial_tags():
    filt = ReasoningFilter()
    out = []
    for delta in ["<thi", "nk>hidden reasoning", " more</think>", "The answer"]:
        out.append(filt.feed(delta))
    out.append(filt.finish())
    assert "".join(out) == "The answer"


def test_incremental_filter_reasoning_only_emits_nothing():
    filt = ReasoningFilter()
    out = [filt.feed(d) for d in ["<think>se", "cret", " thought</think>"]]
    out.append(filt.finish())
    assert "".join(out) == ""


def test_incremental_filter_plain_stream_is_identity():
    filt = ReasoningFilter()
    out = [filt.feed(d) for d in ["Hello ", "there", "!"]]
    out.append(filt.finish())
    assert "".join(out) == "Hello there!"


def test_message_text_drops_reasoning_fields_without_fallback():
    assert (
        message_text(
            {
                "role": "assistant",
                "content": "Visible.",
                "reasoning_content": "hidden",
                "thinking": "hidden too",
            }
        )
        == "Visible."
    )
    # content empty + reasoning present: no fallback to reasoning
    assert message_text({"role": "assistant", "content": "", "reasoning": "hidden"}) == ""
    assert message_text({"role": "assistant", "content": None}) == ""


def test_message_text_handles_multipart_content():
    assert (
        message_text(
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Visible "},
                    {"type": "text", "text": "answer."},
                ],
            }
        )
        == "Visible answer."
    )


def test_strip_reasoning_preamble_is_idempotent():
    once = strip_reasoning_preamble("Let me think. First.")
    assert once == "First."
    assert strip_reasoning_preamble(once) == "First."


@pytest.mark.parametrize(
    "text,expected",
    [
        ("<think>a</think><think>b</think>Answer.", "Answer."),
        ("Answer.</think><think>c</think>More answer.", "Answer.More answer."),
        ("<reasoning>x</reasoning><reasoning>y</reasoning>Final.", "Final."),
    ],
)
def test_multiple_blocks(text, expected):
    assert public_reply_text(text) == expected

@pytest.mark.parametrize("field", REASONING_FIELDS)
def test_message_text_ignores_every_reasoning_field(field):
    assert message_text({"role": "assistant", "content": "Visible.", field: "hidden"}) == "Visible."
    # Never falls back to a reasoning field when content is empty.
    assert message_text({"role": "assistant", "content": "", field: "hidden"}) == ""


def test_trailing_less_than_sign_is_kept():
    assert public_reply_text("The value is 5 <") == "The value is 5 <"
    assert public_reply_text("10 < 20 and 30 <") == "10 < 20 and 30 <"
