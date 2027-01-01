"""Apple Notes (read-only): list/search titles and short body snippets via osascript.

The query and limits are passed as osascript arguments (``on run argv``), never
spliced into the script text. The script only reads. If macOS Automation
permission is missing (or the prompt is unanswered and osascript times out) the
connector returns a plain status text and closes a PermissionGate, so it never
re-triggers the prompt in a loop.
"""

from __future__ import annotations

import time

from .common import (
    ConnectorError, PermissionGate, clean_text, is_timeout, looks_like_permission_problem, mark_untrusted, run_osascript,
)

PARTIAL = "\x1d"  # the script appends this when it ran out of its own time budget
TIMEOUT_BACKOFF_S = 60.0

_SCRIPT = '''on run argv
  set q to item 1 of argv
  set lim to (item 2 of argv) as integer
  set snip to (item 3 of argv) as integer
  set budget to (item 4 of argv) as integer
  set stopAt to (current date) + budget
  set out to ""
  set cnt to 0
  tell application "Notes"
    repeat with nt in (every note)
      if (current date) > stopAt then
        set out to out & (ASCII character 29)
        exit repeat
      end if
      try
        set t to name of nt
        set b to plaintext of nt
        if q is "" or t contains q or b contains q then
          if (length of b) > snip then set b to text 1 thru snip of b
          set out to out & t & (ASCII character 31) & b & (ASCII character 30)
          set cnt to cnt + 1
          if cnt >= lim then exit repeat
        end if
      end try
    end repeat
  end tell
  return out
end run'''


class NotesConnector:
    def __init__(self, runner=None, gate: PermissionGate | None = None, max_results: int = 5,
                 snippet_chars: int = 300, timeout_s: float = 45.0, clock=None):
        self.runner = runner
        self.gate = gate or PermissionGate("Notes")
        self.max_results = max(1, int(max_results))
        self.snippet_chars = max(40, int(snippet_chars))
        self.timeout_s = max(15.0, float(timeout_s))
        self._clock = clock or time.monotonic
        self._slow_until = 0.0

    @property
    def scan_budget_s(self) -> int:
        """Seconds the script may scan before it stops itself (always well below the process timeout)."""
        return max(5, int(self.timeout_s - 10))

    @classmethod
    def from_config(cls, cfg: dict, **kw) -> "NotesConnector":
        extra = {"timeout_s": cfg["timeout_s"]} if isinstance(cfg.get("timeout_s"), (int, float)) else {}
        return cls(max_results=cfg.get("max_results", 5), snippet_chars=cfg.get("snippet_chars", 300), **extra, **kw)

    def search(self, query: str = "", limit: int | None = None) -> str:
        if not self.gate.allowed():
            return self.gate.status_text()
        lim = max(1, min(int(limit or self.max_results), self.max_results))
        q = str(query or "").strip()[:200]
        if self._clock() < self._slow_until:
            raise ConnectorError("Notes did not answer a moment ago; it is slow or waiting for a prompt. Try again in a minute.")
        code, out, err = run_osascript(
            ["osascript", "-e", _SCRIPT, q, str(lim), str(self.snippet_chars), str(self.scan_budget_s)],
            self.runner, self.timeout_s,
        )
        if is_timeout(code):
            # a slow scan (or an unanswered prompt) is not proof the permission is missing: no 10 minute lock
            self._slow_until = self._clock() + TIMEOUT_BACKOFF_S
            raise ConnectorError(
                f"Notes did not answer within {self.timeout_s:g}s. It may have very many notes or be waiting for "
                "an Automation prompt; try a more specific search in a minute."
            )
        if code != 0:
            if looks_like_permission_problem(code, err, timeout_counts=False):
                self.gate.deny(err)
                return self.gate.status_text()
            raise ConnectorError(f"Notes could not be read: {clean_text(err, 160) or 'osascript failed'}")
        partial = PARTIAL in out
        out = out.replace(PARTIAL, "")
        rows = []
        for record in out.split("\x1e"):
            if not record.strip():
                continue
            title, _, body = record.partition("\x1f")
            snippet = " ".join(body.split())[: self.snippet_chars]
            rows.append(f"- {title.strip() or '(untitled)'}: {snippet}")
        text = "\n".join(rows[:lim]) if rows else "No matching notes."
        if partial:
            text += "\n(search stopped early: Notes has many notes; use a more specific query)"
        return mark_untrusted("Apple Notes", text)
