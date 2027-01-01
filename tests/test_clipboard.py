"""Tests for clipboard intelligence (fake pbpaste; no clipboard access)."""

import sys
from subprocess import CompletedProcess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis import clipboard as C  # noqa: E402


def fake_pbpaste(text: str, returncode: int = 0, stderr: str = ""):
    return CompletedProcess(["pbpaste"], returncode, stdout=text, stderr=stderr)


def test_read_clipboard_and_truncation(monkeypatch):
    monkeypatch.setattr(C, "_run_pbpaste", lambda: fake_pbpaste("hello world"))
    clipboard = C.read_clipboard()
    assert clipboard.text == "hello world"
    assert clipboard.char_count == 11
    assert clipboard.truncated is False
    truncated = C.read_clipboard(max_chars=5)
    assert truncated.text == "hello"
    assert truncated.truncated is True
    assert truncated.char_count == 11


def test_read_clipboard_platform_guard(monkeypatch):
    monkeypatch.setattr(C.platform, "system", lambda: "Linux")
    try:
        C.read_clipboard()
    except C.ClipboardError as exc:
        assert "macOS-only" in str(exc)
    else:
        raise AssertionError("non-macOS should be refused")


def test_read_clipboard_reports_pbpaste_failure(monkeypatch):
    monkeypatch.setattr(C, "_run_pbpaste", lambda: fake_pbpaste("", 1, "boom"))
    try:
        C.read_clipboard()
    except C.ClipboardError as exc:
        assert "boom" in str(exc)
    else:
        raise AssertionError("failure should raise")


def test_offer_clipboard_has_actions_and_preview(monkeypatch):
    monkeypatch.setattr(C, "_run_pbpaste", lambda: fake_pbpaste("line one\nline two\nline three"))
    offer = C.offer_clipboard()
    assert offer.char_count == 28
    assert offer.line_count == 3
    assert offer.preview.startswith("line one")
    assert offer.actions == ("summarize", "translate", "explain", "correct")


def test_summarize_extractive_and_llm(monkeypatch):
    text = "The bridge is open. Traffic is light. The ferry runs every twenty minutes. The café serves coffee."
    assert C.transform_clipboard(text, "summarize").method == "extractive"
    llm_calls = []

    class LLM:
        def __call__(self, prompt):
            llm_calls.append(prompt)
            return "The bridge is open and traffic is light."

    result = C.transform_clipboard(text, "summarize", llm=LLM())
    assert result.method == "llm"
    assert result.output == "The bridge is open and traffic is light."
    assert llm_calls and "bridge" in llm_calls[0]


def test_explain_defaults_to_bullets():
    text = "The bridge is open. Traffic is light. The ferry runs often. The café serves coffee."
    result = C.transform_clipboard(text, "explain")
    assert result.method == "extractive"
    assert result.output.startswith("- ")
    assert len(result.output.splitlines()) >= 2


def test_translate_requires_target_and_llm():
    try:
        C.transform_clipboard("hello", "translate")
    except C.ClipboardError as exc:
        assert "target_language" in str(exc)
    else:
        raise AssertionError("translate without target should fail")

    class LLM:
        def __call__(self, prompt):
            assert "Spanish" in prompt
            return "hola"

    result = C.transform_clipboard("hello", "translate", target_language="Spanish", llm=LLM())
    assert result.method == "llm"
    assert result.output == "hola"
    assert result.target_language == "Spanish"


def test_correct_needs_llm_and_uses_it():
    try:
        C.transform_clipboard("teh cat", "correct")
    except C.ClipboardError as exc:
        assert "LLM" in str(exc)
    else:
        raise AssertionError("correction without LLM should fail")

    class LLM:
        def __call__(self, prompt):
            assert "corrected" in prompt.lower()
            return "The cat."

    result = C.transform_clipboard("teh cat", "correct", llm=LLM())
    assert result.method == "llm"
    assert result.output == "The cat."


def test_unknown_action_and_empty_text():
    try:
        C.transform_clipboard("x", "delete")
    except C.ClipboardError as exc:
        assert "unknown action" in str(exc)
    else:
        raise AssertionError("unknown action should fail")
    try:
        C.transform_clipboard("   ", "summarize")
    except C.ClipboardError as exc:
        assert "empty" in str(exc)
    else:
        raise AssertionError("empty text should fail")


def test_tools_expose_offer_and_transform(monkeypatch):
    monkeypatch.setattr(C, "_run_pbpaste", lambda: fake_pbpaste("The bridge is open. Traffic is light."))
    tools = {tool.name: tool for tool in C.build_clipboard_tools()}
    offer = tools["clipboard_offer"].handler()
    assert "clipboard:" in offer and "summarize" in offer
    transformed = tools["clipboard_transform"].handler(
        action="summarize", text="The bridge is open. Traffic is light."
    )
    assert "method: extractive" in transformed
    assert "bridge is open" in transformed
    missing = tools["clipboard_transform"].handler(action="translate")
    assert missing.startswith("error:")


def test_clipboard_tool_can_read_live_clipboard(monkeypatch):
    monkeypatch.setattr(C, "_run_pbpaste", lambda: fake_pbpaste("The bridge is open."))
    tools = {tool.name: tool for tool in C.build_clipboard_tools()}
    out = tools["clipboard_transform"].handler(action="summarize")
    assert "bridge is open" in out

def test_clipboard_tools_redact_secrets(monkeypatch):
    monkeypatch.setattr(
        C, "read_clipboard", lambda max_chars=C.DEFAULT_MAX_CHARS: C.ClipboardText(
            text="password = hunter2pass and sk-abcdefghijklmnop1234", truncated=False, char_count=50
        )
    )
    tools = {tool.name: tool for tool in C.build_clipboard_tools()}
    assert "hunter2pass" not in tools["clipboard_offer"].handler()
    out = tools["clipboard_transform"].handler(action="summarize")
    assert "hunter2pass" not in out and "sk-abcdef" not in out
