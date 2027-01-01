"""Pattern-based planning for bounded multi-step team tasks.

A plan is only a *list of requests* that the existing allowlist router can
already handle. This module never executes anything and never invents an
action: it splits a request into clauses (``;``, newline, the word ``then``),
drops nothing silently, and refuses a plan when any clause is not an
allowlisted action with a valid target.

Limitations, deliberately:

* No model call. Planning is pattern/rule based, so it is deterministic and
  testable; a request the router cannot split plannably falls back to the
  single-step path (which then denies or runs exactly as before).
* Max ``MAX_PLAN_STEPS`` clauses. More clauses is a refusal, never a
  silent truncation.
* ``{prev}`` / ``{prev_url}`` in a clause are resolved from the previous
  step's output at execution time. ``{prev_url}`` is the first http(s) URL
  in that output; ``{prev}`` is its detail (bounded). They are the only
  data flow between steps, and the result still has to pass the same
  allowlist and target checks.
"""

from __future__ import annotations

import re
from typing import Iterable

from . import agent

MAX_PLAN_STEPS = 3
MAX_REQUEST_CHARS = 2000
MAX_PREV_DETAIL = 200

_MASK_RE = re.compile(r"\x00(\d+)\x00")
_PLACEHOLDER_RE = re.compile(r"\{(prev|prev_url)\}")
_CLAUSE_SPLIT_RE = re.compile(r"\s*(?:;|\n|\bthen\b)\s*", re.I)
_URL_RE = re.compile(r"https?://[^\s)]+", re.I)


class PlanTooLong(Exception):
    """The request needs more clauses than the configured maximum."""

    def __init__(self, steps: int, max_steps: int) -> None:
        self.steps = steps
        self.max_steps = max_steps
        super().__init__(
            f"the request needs {steps} steps but the maximum is {max_steps}; "
            f"nothing was run"
        )


def plan_clauses(request: str, max_steps: int = MAX_PLAN_STEPS) -> tuple[str, ...] | None:
    """Return the clauses to run, or ``None`` when this is not a plan.

    ``None`` means "not a multi-step request": the caller must use the
    single-step path, which keeps today's behavior for every unsplittable
    request. ``PlanTooLong`` is raised only when the request clearly is a
    multi-step request that exceeds the cap, so nothing runs.
    """
    raw = str(request or "")
    if not raw.strip():
        return None
    if len(" ".join(raw.split())) > MAX_REQUEST_CHARS:
        return None
    clauses = split_clauses(raw)
    if len(clauses) < 2:
        return None
    if len(clauses) > max_steps:
        raise PlanTooLong(len(clauses), max_steps)
    for clause in clauses:
        if _PLACEHOLDER_RE.search(clause):
            # Resolved from the previous result at execution time; the raw
            # clause is not expected to route on its own.
            continue
        intent = agent.route(clause)
        if intent.kind != agent.ACTION:
            # A clause the allowlist cannot act on: not a plan. Fall back to
            # the single-step path so the whole request is denied/parsed as
            # one unit instead of partially executing.
            return None
        ok, _detail = agent.check_target(intent.action_id, intent.params)
        if not ok:
            return None
    return tuple(clauses)


def resolve_placeholders(
    clause: str,
    *,
    prev_detail: str = "",
    prev_url: str = "",
) -> str:
    """Substitute ``{prev}`` / ``{prev_url}`` with the previous step output."""

    def replace(match: re.Match[str]) -> str:
        if match.group(1) == "prev_url":
            return prev_url or ""
        return (prev_detail or "")[:MAX_PREV_DETAIL]

    return _PLACEHOLDER_RE.sub(replace, clause)


def placeholder_missing(
    clause: str, *, prev_detail: str = "", prev_url: str = ""
) -> str | None:
    """The first placeholder in ``clause`` that resolved to an empty value."""
    for match in _PLACEHOLDER_RE.finditer(clause):
        value = prev_url if match.group(1) == "prev_url" else prev_detail
        if not value:
            return match.group(0)
    return None


def first_url(text: str) -> str:
    """The first http(s) URL in ``text``, trimmed of trailing punctuation."""
    match = _URL_RE.search(text or "")
    return match.group(0).rstrip(".,;)") if match else ""


def _url_spans(text: str) -> list[tuple[int, int, str]]:
    """URL spans with trailing separators trimmed, for clause masking."""
    spans: list[tuple[int, int, str]] = []
    for match in _URL_RE.finditer(text):
        start, end = match.start(), match.end()
        while end > start and text[end - 1] in ";,":  # a separator, not part of the URL
            end -= 1
        if end > start:
            spans.append((start, end, text[start:end]))
    return spans


def split_clauses(request: str) -> list[str]:
    """Split a request into clauses on ``;``, newlines and the word ``then``.

    URLs are masked first so a semicolon inside a query string does not split
    the clause. No validation, no caps: helpers and tests use this directly.
    """
    text = str(request or "")
    if not text.strip():
        return []
    # Keep line breaks (they are separators); collapse spaces/tabs per line.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(" ".join(line.split()) for line in text.split("\n"))
    spans = _url_spans(text)
    masked = text
    # Right-to-left keeps the earlier offsets valid.
    for offset in range(len(spans) - 1, -1, -1):
        start, end, _url = spans[offset]
        masked = f"{masked[:start]}\x00{offset}\x00{masked[end:]}"
    clauses: list[str] = []
    for part in _CLAUSE_SPLIT_RE.split(masked):
        part = _MASK_RE.sub(lambda m: spans[int(m.group(1))][2], part)
        part = part.strip(" ,")
        if part:
            clauses.append(part)
    return clauses


def describe_plan(clauses: Iterable[str]) -> str:
    """One-line-per-step description used by --dry-run."""
    return "\n".join(f"{index}. {clause}" for index, clause in enumerate(clauses, 1))