"""RSS/Atom headlines. Read-only, https, per-config domain allowlist (fail closed).

Parsing uses stdlib ElementTree but refuses any document that declares a DTD
or entities (the defusedxml rule): that closes entity-expansion ("billion
laughs") and external-entity tricks without a third-party package.
"""

from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from typing import Callable
from urllib.parse import urlsplit

from .common import ConnectorError, TTLCache, clean_text, guarded_get, mark_untrusted

_DTD = re.compile(rb"<!\s*(?:doctype|entity|element|attlist|notation)", re.IGNORECASE)
_DECL_ENCODING = re.compile(rb"^\s*<\?xml[^>]{0,200}?encoding\s*=\s*[\"']([^\"']{1,40})[\"']", re.IGNORECASE)
# ASCII-compatible encodings only: the DTD check below can then see every "<!DOCTYPE" byte.
_SAFE_ENCODINGS = {"utf-8", "utf8", "us-ascii", "ascii", "iso-8859-1", "latin-1", "latin1", "windows-1252", "cp1252"}
MAX_FIELD_CHARS = 20_000
ATOM = "{http://www.w3.org/2005/Atom}"


def _text(el) -> str:
    return "".join(el.itertext()).strip() if el is not None else ""


def _drop_tags(text: str) -> str:
    """Remove ``<...>`` runs in one linear pass (no regex backtracking: "<"*200000 is instant).

    A "<" with no later ">" is kept as plain text, and so is everything after it.
    """
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        lt = text.find("<", i)
        if lt < 0:
            out.append(text[i:])
            break
        out.append(text[i:lt])
        gt = text.find(">", lt + 1)
        if gt < 0:
            out.append(text[lt:])
            break
        i = gt + 1
    return "".join(out)


def _strip_html(value: str, limit: int = 200) -> str:
    out = html.unescape(_drop_tags(html.unescape((value or "")[:MAX_FIELD_CHARS])))
    out = " ".join(out.split())
    return out[:limit]


def _check_encoding(body: bytes) -> None:
    """Only UTF-8/ASCII-compatible bodies are parsed; the DOCTYPE guard must see the real bytes."""
    if b"\x00" in body:
        raise ConnectorError("feed refused: only UTF-8/ASCII feeds are accepted (UTF-16/32 is not)")
    declared = _DECL_ENCODING.match(body[:300])
    if declared and declared.group(1).decode("ascii", "ignore").lower() not in _SAFE_ENCODINGS:
        raise ConnectorError("feed refused: only UTF-8/ASCII feeds are accepted (declared encoding differs)")
    if not declared:
        try:
            body.decode("utf-8")
        except UnicodeDecodeError:
            raise ConnectorError("feed refused: only UTF-8/ASCII feeds are accepted") from None


def parse_feed(body: bytes) -> list[dict]:
    body = body or b""
    _check_encoding(body)
    if _DTD.search(body):
        raise ConnectorError("feed refused: it declares a DOCTYPE/entities (entity expansion is not allowed)")
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        raise ConnectorError("feed could not be parsed as XML") from None
    items = []
    for node in list(root.iter("item")) + list(root.iter(ATOM + "entry")):
        title = _strip_html(_text(node.find("title")) or _text(node.find(ATOM + "title")), 200)
        link = _text(node.find("link"))
        if not link:
            for lk in node.findall(ATOM + "link"):
                if lk.get("href") and lk.get("rel", "alternate") == "alternate":
                    link = lk.get("href", "")
                    break
        when = _text(node.find("pubDate")) or _text(node.find(ATOM + "updated")) or _text(node.find(ATOM + "published"))
        summary = _strip_html(_text(node.find("description")) or _text(node.find(ATOM + "summary")))
        if title:
            items.append({"title": title, "link": link, "published": when, "summary": summary})
    return items


class NewsConnector:
    def __init__(
        self,
        feeds: list[str],
        allowed_domains: list[str] | None = None,
        max_items: int = 5,
        cache_ttl_s: float = 900.0,
        fetcher=None,
        clock: Callable[[], float] | None = None,
    ):
        self.feeds = [str(f) for f in (feeds or [])]
        self.allowed_domains = [str(d) for d in (allowed_domains or [])]
        self.max_items = max(1, int(max_items))
        self.fetcher = fetcher
        self.cache = TTLCache(cache_ttl_s, clock)

    @classmethod
    def from_config(cls, cfg: dict, **kw) -> "NewsConnector":
        return cls(
            feeds=cfg.get("feeds") or [], allowed_domains=cfg.get("allowed_domains") or [],
            max_items=cfg.get("max_items", 5), cache_ttl_s=cfg.get("cache_ttl_s", 900), **kw,
        )

    def headlines(self, limit: int | None = None, summaries: bool = True) -> str:
        if not self.allowed_domains:
            raise ConnectorError("news has no domain allowlist: set connectors.news.allowed_domains (fail closed)")
        if not self.feeds:
            raise ConnectorError("news has no feeds: set connectors.news.feeds")
        cap = max(1, min(int(limit or self.max_items), 20))
        lines: list[str] = []
        skipped: list[str] = []
        oldest = None  # wall time of the oldest feed data shown (freshness footer, row 2405)
        for feed in self.feeds:
            host = (urlsplit(feed).hostname or feed).lower()
            cached = self.cache.get(feed)
            try:
                items = cached if cached is not None else parse_feed(
                    guarded_get(feed, self.fetcher, allowed_domains=self.allowed_domains, max_bytes=1_500_000)
                )
            except ConnectorError as exc:
                skipped.append(f"{host}: {clean_text(exc, 160)}")
                continue
            if cached is None:  # a cache hit must not re-stamp (that would slide the TTL and hide the age)
                self.cache.put(feed, items)
            seen = self.cache.stamped(feed)
            if seen is not None and (oldest is None or seen < oldest):
                oldest = seen
            for item in items[:cap]:
                stamp = f" ({item['published']})" if item["published"] else ""
                lines.append(f"- [{host}] {item['title']}{stamp}")
                if summaries and item["summary"]:
                    lines.append(f"  {item['summary']}")
        if skipped:
            lines.append("Skipped feeds: " + "; ".join(skipped))
        if not lines:
            lines.append("No headlines available.")
        return mark_untrusted("news feeds (RSS/Atom)", "\n".join(lines), max_chars=6000, as_of=oldest)
