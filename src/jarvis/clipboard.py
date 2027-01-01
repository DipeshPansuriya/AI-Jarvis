"""Clipboard intelligence: read the macOS pasteboard and transform it.

Reads via ``pbpaste`` (never writes: this module cannot modify the clipboard).
Offers four actions:

* summarize -- extractive by default, LLM optional;
* explain   -- extractive key points by default, LLM optional;
* correct   -- grammar/spelling correction (needs an LLM; no dictionary fake);
* translate -- needs a target language and an LLM.

Everything is capped in size (default 20k chars) and returns how much was
truncated, so a huge copy cannot silently become a partial answer. No network
and no paid calls unless the injected LLM does it.
"""

from __future__ import annotations

import platform
import re
import subprocess
from dataclasses import dataclass
from typing import Callable

DEFAULT_MAX_CHARS = 20_000

ACTIONS = ("summarize", "translate", "explain", "correct")


class ClipboardError(RuntimeError):
    """The pasteboard could not be read or an action cannot run offline."""


@dataclass
class ClipboardText:
    text: str
    truncated: bool
    source: str = "pbpaste"
    char_count: int = 0

    @property
    def line_count(self) -> int:
        return len(self.text.splitlines())


@dataclass
class ClipboardOffer:
    char_count: int
    line_count: int
    preview: str
    truncated: bool
    actions: tuple[str, ...] = ACTIONS


@dataclass
class TransformResult:
    action: str
    output: str
    method: str  # "llm" | "extractive" | "unavailable"
    source_chars: int
    output_chars: int
    target_language: str | None = None
    note: str = ""


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _run_pbpaste() -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["pbpaste"], capture_output=True, text=True, timeout=10, check=False
        )
    except FileNotFoundError as exc:
        raise ClipboardError("pbpaste not found; this must be macOS") from exc
    except subprocess.TimeoutExpired as exc:
        raise ClipboardError("pbpaste timed out") from exc


def read_clipboard(max_chars: int = DEFAULT_MAX_CHARS) -> ClipboardText:
    """Return the clipboard text, truncated to ``max_chars`` with a flag."""
    if platform.system() != "Darwin":
        raise ClipboardError("clipboard reading uses pbpaste, which is macOS-only")
    completed = _run_pbpaste()
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "unknown error").strip()
        raise ClipboardError(f"pbpaste failed ({completed.returncode}): {detail}")
    raw = completed.stdout or ""
    truncated = len(raw) > max_chars
    text = raw[:max_chars]
    return ClipboardText(
        text=text,
        truncated=truncated,
        char_count=len(raw),
    )


def offer_clipboard(max_chars: int = DEFAULT_MAX_CHARS, preview_chars: int = 300) -> ClipboardOffer:
    """Read the clipboard and describe what transformations are available."""
    clipboard = read_clipboard(max_chars=max_chars)
    preview = clipboard.text[:preview_chars]
    if clipboard.truncated or len(clipboard.text) > len(preview):
        preview = preview.rstrip() + "…"
    return ClipboardOffer(
        char_count=clipboard.char_count,
        line_count=clipboard.line_count,
        preview=preview,
        truncated=clipboard.truncated,
    )


# ---------------------------------------------------------------------------
# Deterministic fallbacks
# ---------------------------------------------------------------------------


def _terms(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+(?:[.'-][a-z0-9]+)*", text.casefold())
        if len(token) > 2 and token not in _STOPWORDS
    ]


_STOPWORDS = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has
    have how i if in into is it its me my no not of on or our shall should
    so that the their them then there these they this those to too was we
    were what when where which who why will with would you your
    """.split()
)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 20]


def extractive_summary(text: str, max_sentences: int = 4) -> str:
    sentences = _sentences(text)
    if not sentences:
        return " ".join(text.split())[:1000]
    frequencies: dict[str, int] = {}
    for sentence in sentences:
        for term in set(_terms(sentence)):
            frequencies[term] = frequencies.get(term, 0) + 1

    def score(sentence: str, index: int) -> float:
        terms = _terms(sentence)
        if not terms:
            return 0.0
        value = sum(frequencies.get(t, 0) for t in terms) / len(terms)
        if index < 2:
            value += 0.5
        return value

    ranked = sorted(enumerate(sentences), key=lambda pair: score(pair[1], pair[0]), reverse=True)
    chosen = sorted(index for index, _ in ranked[:max(1, max_sentences)])
    return " ".join(sentences[i] for i in chosen)


def extractive_explanation(text: str, max_points: int = 5) -> str:
    sentences = _sentences(text)
    if not sentences:
        return "No explanatory content found."
    frequencies: dict[str, int] = {}
    for sentence in sentences:
        for term in set(_terms(sentence)):
            frequencies[term] = frequencies.get(term, 0) + 1
    scored = []
    for index, sentence in enumerate(sentences):
        terms = _terms(sentence)
        if not terms:
            continue
        value = sum(frequencies.get(t, 0) for t in terms) / len(terms)
        if index < 2:
            value += 0.3
        scored.append((value, index, sentence))
    scored.sort(key=lambda item: item[0], reverse=True)
    points = [sentence for _, _, sentence in sorted(scored[:max(1, max_points)], key=lambda p: p[1])]
    return "\n".join(f"- {point}" for point in points)


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


def transform_clipboard(
    text: str,
    action: str,
    *,
    target_language: str | None = None,
    llm: Callable[[str], str] | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> TransformResult:
    """Transform clipboard text. Returns method="unavailable" for a clean refusal."""
    action = (action or "").strip().lower()
    if action not in ACTIONS:
        raise ClipboardError(f"unknown action {action!r}; choose from {', '.join(ACTIONS)}")
    if not text or not text.strip():
        raise ClipboardError("clipboard text is empty")
    if len(text) > max_chars:
        text = text[:max_chars]
    source_chars = len(text)

    if action == "translate":
        if not target_language or not target_language.strip():
            raise ClipboardError("translate requires target_language (e.g. 'es' or 'Spanish')")
        if llm is None:
            raise ClipboardError("translate needs an LLM; no offline translator is bundled")
        prompt = (
            f"Translate the following text to {target_language}. "
            "Preserve formatting, names and numbers. Return only the translation.\n\n"
            f"{text}"
        )
        output = str(llm(prompt)).strip()
        return TransformResult(
            action=action,
            output=output,
            method="llm",
            source_chars=source_chars,
            output_chars=len(output),
            target_language=target_language,
        )

    if action == "correct":
        if llm is None:
            raise ClipboardError(
                "correction needs an LLM (no built-in dictionary); pass llm=... or use a model"
            )
        prompt = (
            "Correct spelling, grammar and punctuation in the text below. "
            "Keep the meaning and formatting; return only the corrected text.\n\n"
            f"{text}"
        )
        output = str(llm(prompt)).strip()
        return TransformResult(
            action=action,
            output=output,
            method="llm",
            source_chars=source_chars,
            output_chars=len(output),
        )

    if action == "summarize":
        if llm is not None:
            prompt = (
                "Summarize the following text in 4-6 sentences. "
                "Keep names, numbers and dates. Return only the summary.\n\n"
                f"{text}"
            )
            try:
                output = str(llm(prompt)).strip()
            except Exception:  # noqa: BLE001 - fall back to extractive
                output = extractive_summary(text, max_sentences=4)
                method = "extractive"
            else:
                method = "llm"
        else:
            output = extractive_summary(text, max_sentences=4)
            method = "extractive"
        return _result(action, output, method, source_chars, target_language)

    # explain
    if llm is not None:
        prompt = (
            "Explain the following text clearly for a general reader. "
            "Use short bullet points; keep names and numbers. "
            "Return only the bullets.\n\n"
            f"{text}"
        )
        try:
            output = str(llm(prompt)).strip()
        except Exception:  # noqa: BLE001
            output = extractive_explanation(text)
            method = "extractive"
        else:
            method = "llm"
    else:
        output = extractive_explanation(text)
        method = "extractive"
    return _result(action, output, method, source_chars, target_language)


def _result(
    action: str,
    output: str,
    method: str,
    source_chars: int,
    target_language: str | None,
    *,
    note: str = "",
) -> TransformResult:
    return TransformResult(
        action=action,
        output=output,
        method=method,
        source_chars=source_chars,
        output_chars=len(output),
        target_language=target_language,
        note=note,
    )


# ---------------------------------------------------------------------------
# Tool exposure
# ---------------------------------------------------------------------------


def build_clipboard_tools(llm: Callable[[str], str] | None = None) -> list:
    """Tools: clipboard_offer and clipboard_transform.

    The transform tool reads the live clipboard when ``text`` is omitted. The
    model chooses an action only after the user asked; it cannot send or write
    the clipboard.
    """
    from .text_redact import redact_free_text
    from .tool_spec import ToolSpec

    def clipboard_offer() -> str:
        try:
            offer = offer_clipboard()
        except ClipboardError as exc:
            return f"error: {exc}"
        return (
            f"clipboard: {offer.char_count} chars, {offer.line_count} lines"
            f"{' (truncated)' if offer.truncated else ''}\n"
            f"preview: {redact_free_text(offer.preview)!r}\n"
            f"actions: {', '.join(offer.actions)}"
        )

    def clipboard_transform(
        action: str,
        text: str | None = None,
        target_language: str | None = None,
    ) -> str:
        try:
            text = redact_free_text(read_clipboard().text if text is None else text)
            result = transform_clipboard(
                text,
                action,
                target_language=target_language,
                llm=llm,
            )
        except ClipboardError as exc:
            return f"error: {exc}"
        header = (
            f"action: {result.action} · method: {result.method} · "
            f"{result.source_chars} -> {result.output_chars} chars"
        )
        if result.target_language:
            header += f" · target: {result.target_language}"
        if result.note:
            header += f" · {result.note}"
        return f"{header}\n\n{redact_free_text(result.output)}"

    return [
        ToolSpec(
            name="clipboard_offer",
            description="Read the macOS clipboard and offer summarize/translate/explain/correct actions.",
            parameters={"type": "object", "properties": {}},
            handler=clipboard_offer,
        ),
        ToolSpec(
            name="clipboard_transform",
            description=(
                "Transform clipboard text: summarize, explain, correct (LLM), "
                "or translate (LLM + target_language). Pass text to test/headless; "
                "omitting it reads the live clipboard."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": list(ACTIONS)},
                    "text": {"type": "string", "description": "optional text; default clipboard"},
                    "target_language": {"type": "string", "description": "required for translate"},
                },
                "required": ["action"],
            },
            handler=clipboard_transform,
        ),
    ]