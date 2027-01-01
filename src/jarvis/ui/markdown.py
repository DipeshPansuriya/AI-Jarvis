"""Markdown -> Qt rich-text HTML for assistant bubbles (row 2597).

The dock and the dashboard show what the model wrote. Model output is untrusted
text, so this module is deliberately strict:

* raw HTML is escaped first, so a model cannot inject markup, scripts or
  event handlers into a bubble;
* only ``http``/``https`` links become clickable anchors - ``javascript:``,
  ``data:`` and friends stay literal text;
* supported: bold, italics, inline code, fenced code blocks, bullet and
  numbered lists, links, and line breaks;
* user messages never go through here (they stay plain, exactly as typed).

Qt's rich-text engine renders the subset we emit (``<p>``, ``<strong>``,
``<em>``, ``<code>``, ``<pre>``, ``<ul>/<ol>``, ``<li>``, ``<a>``, ``<br>``).
"""

from __future__ import annotations

import html
import re
from urllib.parse import urlparse

# A fenced code opener (info string is ignored for rendering).
_FENCE = re.compile(r"^ {0,3}```([A-Za-z0-9_+-]*)\s*$")
_LIST_ITEM = re.compile(r"^ {0,3}(?:[-*+])\s+(.*)$")
_NUMBERED_ITEM = re.compile(r"^ {0,3}\d{1,9}[.)]\s+(.*)$")
_HEADER = re.compile(r"^ {0,3}(#{1,6})\s+(.*)$")
_INLINE_CODE = re.compile(r"`([^`\n]*)`")
_STRONG = re.compile(r"\*\*([^\n*]+)\*\*")
_EMPHASIS = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")
_EMPHASIS_UNDERSCORE = re.compile(r"(?<!\w)_([^_\n]+)_(?!\w)")
_LINK = re.compile(r"\[([^\]\n]{1,300})\]\((https?://[^)\s]+)\)")

_ALLOWED_SCHEMES = ("http", "https")


def _safe_link(url: str) -> bool:
    """Only http/https with a host may become a clickable anchor."""
    try:
        parsed = urlparse(url)
    except ValueError:  # noqa: BLE001 - a malformed URL is not a link
        return False
    return parsed.scheme in _ALLOWED_SCHEMES and bool(parsed.netloc)


def _inline(text: str) -> str:
    """Format one line of already-unescaped text into rich-text HTML."""
    # Escape everything first: any HTML in the model output becomes literal text.
    text = html.escape(text, quote=True)

    def _link(match: "re.Match[str]") -> str:
        label = match.group(1)
        url = match.group(2)
        if not _safe_link(url):
            return match.group(0)
        return (
            f'<a href="{url}">{label}</a>'
        )

    text = _LINK.sub(_link, text)
    text = _INLINE_CODE.sub(lambda m: f"<code>{m.group(1)}</code>", text)
    text = _STRONG.sub(r"<strong>\1</strong>", text)
    text = _EMPHASIS.sub(r"<em>\1</em>", text)
    text = _EMPHASIS_UNDERSCORE.sub(r"<em>\1</em>", text)
    return text


def markdown_to_html(text: str) -> str:
    """Render ``text`` as Qt rich-text HTML (empty string for empty input).

    A paragraph is a run of lines joined with a space; a blank line closes it.
    Lists must be consecutive (a blank line ends the list) and fenced blocks
    are rendered verbatim and monospaced.
    """
    source = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not source.strip():
        return ""

    out: list[str] = []
    para: list[str] = []
    list_kind = ""
    code_lang = ""
    code_lines: list[str] = []
    in_code = False

    def flush_para() -> None:
        nonlocal para
        if para:
            # Consecutive lines inside one paragraph are line breaks, not new
            # paragraphs: a reply wrapped by the model stays readable.
            out.append("<p>" + "<br>".join(_inline(line) for line in para) + "</p>")
            para = []

    def close_list() -> None:
        nonlocal list_kind
        if list_kind:
            out.append(f"</{list_kind}>")
            list_kind = ""

    def flush_code() -> None:
        nonlocal code_lang, code_lines
        body = html.escape("\n".join(code_lines), quote=False)
        lang_attr = f' class="language-{code_lang}"' if code_lang else ""
        out.append(f"<pre><code{lang_attr}>{body}</code></pre>")
        code_lang = ""
        code_lines = []

    for raw in source.split("\n"):
        line = raw.rstrip()
        if in_code:
            if _FENCE.match(line):
                flush_code()
                in_code = False
            else:
                code_lines.append(line)
            continue
        fence = _FENCE.match(line)
        if fence:
            flush_para()
            close_list()
            in_code = True
            code_lang = fence.group(1)
            code_lines = []
            continue
        stripped = line.strip()
        if not stripped:
            flush_para()
            close_list()
            continue

        header = _HEADER.match(stripped)
        if header:
            flush_para()
            close_list()
            out.append("<p><strong>" + _inline(header.group(2)) + "</strong></p>")
            continue

        item = _LIST_ITEM.match(stripped) or _NUMBERED_ITEM.match(stripped)
        if item:
            flush_para()
            kind = "ol" if _NUMBERED_ITEM.match(stripped) else "ul"
            if list_kind != kind:
                close_list()
                out.append(f"<{kind}>")
                list_kind = kind
            out.append("<li>" + _inline(item.group(1)) + "</li>")
            continue

        close_list()
        para.append(stripped)

    if in_code:
        flush_code()
    flush_para()
    return "".join(out)


def looks_like_markdown(text: str) -> bool:
    """True when ``text`` carries markup worth rendering (plain text stays plain)."""
    source = str(text or "")
    if not source.strip():
        return False
    if _FENCE.search(source) or _LINK.search(source):
        return True
    if _HEADER.search(source):
        return True
    if _INLINE_CODE.search(source):
        return True
    if _STRONG.search(source) or _EMPHASIS.search(source):
        return True
    for line in source.split("\n"):
        stripped = line.strip()
        if _LIST_ITEM.match(stripped) or _NUMBERED_ITEM.match(stripped):
            return True
    return False