"""Deep research: PLAN -> INVESTIGATE -> REVIEW -> WRITE -> VERIFY.

A research run is a five-stage pipeline over pluggable sources (local docs and,
optionally, the web). Every finding is a sentence backed by evidence ids and a
heuristic confidence; the VERIFY stage re-checks each claim against the text of
the documents it cites and refuses to report an unsupported claim as verified.

Design rules (enforced by tests):

* Fail closed. If no source yields usable text, the result is ``blocked`` with
  no findings and the reason; the pipeline never invents a summary.
* No hallucinated citations. A claim may only cite documents that exist in the
  run, and a claim is ``supported`` only when its words actually appear in the
  cited text. An LLM may propose a synthesis, but VERIFY discards/downgrades
  anything it cannot trace to evidence.
* Sources are configurable and failures are reported, not swallowed: one dead
  source does not hide the others, and an all-dead run is ``blocked``.
* Confidence is a heuristic support score (0..1), not a probability from a
  model. It is printed next to every claim so a reader can discount it.

The pipeline is pure logic with injected I/O: ``run_research`` takes sources
(usually ``LocalDocsSource``/``WebSource``) and an optional ``llm`` callable
``prompt -> str``. Tests use fakes, so nothing here needs network or a model.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Iterable, Protocol, Sequence

SUPPORTED_LOCAL_EXTENSIONS = (".md", ".txt", ".pdf")

# Content words only; function words inflate every overlap equally and make
# short claims look supported by accident.
_STOPWORDS = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has
    have how i if in into is it its me my no not of on or our shall should
    so that the their them then there these they this those to too was we
    were what when where which who why will with would you your
    """.split()
)

_TERM_RE = re.compile(r"[a-z0-9]+(?:[.'-][a-z0-9]+)*")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_NUMBER_RE = re.compile(r"\d[\d,\.]*(?:\s?(?:%|percent|mb|gb|kb|million|billion|s|m|h))?", re.I)


class ResearchError(RuntimeError):
    """Base class for research failures the caller should show, not trace."""


class SourceUnavailable(ResearchError):
    """A configured source could not be used at all."""


class LLM(Protocol):
    def __call__(self, prompt: str) -> str:
        """Answer one prompt."""


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceDoc:
    """One retrieved document (or one chunk of a local file)."""

    id: str
    title: str
    text: str
    kind: str = "local"  # "local" | "web"
    url: str = ""

    def __post_init__(self) -> None:
        if not self.id or not self.title or not self.text.strip():
            raise ValueError("SourceDoc needs non-empty id, title and text")

    @property
    def label(self) -> str:
        if self.url:
            return f"{self.title} — {self.url}"
        return self.title


@dataclass
class SourceResult:
    docs: list[SourceDoc] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class Source(Protocol):
    name: str

    def fetch(self, query: str, limit: int = 5) -> SourceResult:
        """Results for ``query``, at most ``limit``."""


class LocalDocsSource:
    """Read local .md/.txt/.pdf files under a root (recursive, size-limited).

    PDFs use pypdf when installed; a PDF that cannot be read is recorded as an
    error instead of silently contributing nothing.
    """

    name = "local"

    def __init__(
        self,
        root: str | Path,
        *,
        extensions: Sequence[str] = SUPPORTED_LOCAL_EXTENSIONS,
        max_files: int = 200,
        max_chars_per_file: int = 200_000,
        max_total_chars: int = 2_000_000,
    ):
        self.max_total_chars = max_total_chars
        self.root = Path(root).expanduser()
        self.extensions = tuple(e.lower() for e in extensions)
        self.max_files = max_files
        self.max_chars_per_file = max_chars_per_file

    def fetch(self, query: str, limit: int = 5) -> SourceResult:
        result = SourceResult()
        if not self.root.is_dir():
            result.errors.append(f"local source {self.root}: not a directory")
            return result
        root = self.root.resolve()
        files = sorted(
            p
            for p in self.root.rglob("*")
            if p.is_file()
            and p.suffix.lower() in self.extensions
            and (lambda r: r == root or root in r.parents)(p.resolve())  # no symlink escape
        )
        if len(files) > self.max_files:
            files = files[: self.max_files]
            result.errors.append(f"local source: capped at {self.max_files} files")
        total_chars = 0
        for path in files:
            if total_chars >= self.max_total_chars:
                result.errors.append(f"local source: capped at {self.max_total_chars} total chars")
                break
            try:
                text = _read_local_file(path, self.max_chars_per_file)
                total_chars += len(text)
            except Exception as exc:  # noqa: BLE001 - one bad file must not kill the run
                result.errors.append(f"{path}: {type(exc).__name__}: {exc}")
                continue
            doc_id = _doc_id(path, text)
            result.docs.append(
                SourceDoc(
                    id=doc_id,
                    title=_display_name(path),
                    text=text,
                    kind="local",
                )
            )
        # A relevance cap keeps a huge folder from swamping the plan.
        if len(result.docs) > limit:
            ranked = sorted(
                result.docs,
                key=lambda d: _overlap(_terms(query), _terms(d.text)),
                reverse=True,
            )
            result.docs = ranked[:limit]
        return result


class WebSource:
    """Web search + page fetch, with injectable search/fetch for tests.

    Defaults use DuckDuckGo's HTML endpoint and urllib (no API key, no paid
    service). Both are injectable: tests pass fakes, and a deployment can pass
    a licensed search backend. Failures are collected in ``errors``; zero
    results is a normal (empty) outcome, not an exception.
    """

    name = "web"

    def __init__(
        self,
        *,
        search: Callable[[str], list[dict]] | None = None,
        fetcher: Callable[[str, float], str] | None = None,
        timeout_s: float = 10.0,
        user_agent: str = "Mozilla/5.0 (compatible; AI-OS research)",
    ):
        self._search = search or _duckduckgo_search
        self._fetcher = fetcher or _fetch_url
        self.timeout_s = timeout_s
        self.user_agent = user_agent

    def fetch(self, query: str, limit: int = 5) -> SourceResult:
        result = SourceResult()
        try:
            hits = self._search(query)[:limit]
        except Exception as exc:  # noqa: BLE001 - network/search failure
            result.errors.append(f"web search failed: {type(exc).__name__}: {exc}")
            return result
        for hit in hits:
            url = str(hit.get("url") or "").strip()
            title = str(hit.get("title") or url or "web result")
            if not url.startswith(("http://", "https://")):
                result.errors.append(f"web: skipped non-http URL {url!r}")
                continue
            try:
                text = self._fetcher(url, self.timeout_s)
            except Exception as exc:  # noqa: BLE001 - one dead page is not fatal
                result.errors.append(f"web {url}: {type(exc).__name__}: {exc}")
                continue
            if not text.strip():
                result.errors.append(f"web {url}: empty page")
                continue
            doc_id = _doc_id_from_url(url)
            result.docs.append(
                SourceDoc(
                    id=doc_id,
                    title=_clean_html(title),
                    text=text,
                    kind="web",
                    url=url,
                )
            )
        return result


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    question: str
    queries: tuple[str, ...]
    sources: tuple[str, ...]
    steps: tuple[str, ...] = (
        "PLAN",
        "INVESTIGATE",
        "REVIEW",
        "WRITE",
        "VERIFY",
    )

    def render(self) -> str:
        return "\n".join(
            [
                f"Question: {self.question}",
                f"Queries: {', '.join(self.queries)}",
                f"Sources: {', '.join(self.sources) or '(none)'}",
                "Stages: " + " -> ".join(self.steps),
            ]
        )


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class Finding:
    claim: str
    evidence_ids: list[str]
    confidence: float
    status: str = "supported"  # supported | partial | unsupported
    note: str = ""

    @property
    def citations(self) -> list[str]:
        return list(self.evidence_ids)


@dataclass
class Conflict:
    topic: str
    values: list[str]
    detail: str
    doc_ids: list[str] = field(default_factory=list)


@dataclass
class ResearchResult:
    question: str
    plan: Plan
    sources: list[SourceDoc]
    findings: list[Finding]
    source_errors: list[str]
    status: str  # complete | partial | blocked
    confidence: float
    steps: list[dict]
    conflicts: list[Conflict] = field(default_factory=list)
    summary: str = ""

    @property
    def citations(self) -> dict[int, list[str]]:
        """Map finding index -> cited source ids, for machine consumers."""
        return {i: f.evidence_ids for i, f in enumerate(self.findings)}

    def to_dict(self) -> dict:
        """JSON-safe view for CLI --json (dataclasses/Path/tuples included)."""
        return {
            "question": self.question,
            "status": self.status,
            "confidence": self.confidence,
            "summary": self.summary,
            "plan": {
                "question": self.plan.question,
                "queries": list(self.plan.queries),
                "sources": list(self.plan.sources),
                "steps": list(self.plan.steps),
            },
            "sources": [
                {
                    "id": doc.id,
                    "title": doc.title,
                    "kind": doc.kind,
                    "url": doc.url,
                    "chars": len(doc.text),
                }
                for doc in self.sources
            ],
            "findings": [
                {
                    "claim": f.claim,
                    "evidence_ids": list(f.evidence_ids),
                    "confidence": f.confidence,
                    "status": f.status,
                    "note": f.note,
                }
                for f in self.findings
            ],
            "source_errors": list(self.source_errors),
            "conflicts": [
                {
                    "topic": c.topic,
                    "values": list(c.values),
                    "detail": c.detail,
                    "doc_ids": list(c.doc_ids),
                }
                for c in self.conflicts
            ],
            "steps": list(self.steps),
        }

    def render_markdown(self) -> str:
        lines = [f"# Research: {self.question}", ""]
        lines.append(f"Status: **{self.status}** · confidence: {self.confidence:.2f}")
        lines.append("")
        lines.append("## Plan")
        lines.append(self.plan.render())
        lines.append("")
        lines.append("## Sources")
        if self.sources:
            for doc in self.sources:
                lines.append(f"- [{doc.kind}] {doc.label} (`{doc.id}`)")
        else:
            lines.append("- none")
        if self.source_errors:
            lines.append("")
            lines.append("### Source errors")
            for err in self.source_errors:
                lines.append(f"- {err}")
        lines.append("")
        lines.append("## Findings")
        if not self.findings:
            lines.append("_No findings._")
        for index, finding in enumerate(self.findings, 1):
            cites = ", ".join(f"`{c}`" for c in finding.evidence_ids) or "—"
            flag = "" if finding.status == "supported" else f" — **{finding.status.upper()}**"
            lines.append(f"{index}. {finding.claim}{flag}")
            lines.append(f"   - citations: {cites} · confidence {finding.confidence:.2f}")
            if finding.note:
                lines.append(f"   - note: {finding.note}")
        if self.conflicts:
            lines.extend(["", "## Conflicts"])
            for conflict in self.conflicts:
                lines.append(f"- {conflict.topic}: {' vs '.join(conflict.values)}")
        if self.summary:
            lines.extend(["", "## Summary", self.summary])
        lines.extend(
            [
                "",
                "## Verification",
                f"- supported: {sum(f.status == 'supported' for f in self.findings)}",
                f"- partial: {sum(f.status == 'partial' for f in self.findings)}",
                f"- unsupported: {sum(f.status == 'unsupported' for f in self.findings)}",
                f"- stages: {', '.join(s['stage'] for s in self.steps)}",
                "",
                ("_Confidence is heuristic support (claim words found in cited text), "
                "not a model probability. Unsupported claims are shown, not hidden._"),
                "",
            ]
        )
        from . import freshness

        return freshness.stamp("\n".join(lines))  # when the report was made (row 2405)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _terms(text: str) -> list[str]:
    return [t for t in _TERM_RE.findall(str(text or "").casefold()) if t not in _STOPWORDS]


def _doc_id(path: Path, text: str) -> str:
    digest = hashlib.sha256(f"{path.resolve()}|{text[:2000]}".encode()).hexdigest()[:12]
    return f"local-{digest}"


def _doc_id_from_url(url: str) -> str:
    digest = hashlib.sha256(url.encode()).hexdigest()[:12]
    return f"web-{digest}"


def _display_name(path: Path) -> str:
    return path.name


def _read_local_file(path: Path, max_chars: int) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover - pypdf is optional
            raise SourceUnavailable("pypdf is not installed; cannot read PDF") from exc
        reader = PdfReader(str(path))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        text = "\n".join(pages)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
    if len(text) > max_chars:
        text = text[:max_chars]
    return text


def _clean_html(fragment: str) -> str:
    text = re.sub(r"<[^>]+>", " ", fragment or "")
    return re.sub(r"\s+", " ", text).strip()


def _fetch_url(url: str, timeout_s: float) -> str:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "AI-OS-research/1.0 (+local)"},
    )
    from . import egress

    received, ok = 0, False
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310 - URL comes from search results
            charset = response.headers.get_content_charset() or "utf-8"
            raw = response.read(1_000_000)
        received, ok = len(raw), True
    finally:
        egress.record_egress("web", url, received=received, purpose="fetch page", ok=ok)
    html = raw.decode(charset, errors="replace")
    return _html_to_text(html)


class _TextExtractor:
    """Collect visible text, skipping script/style/noscript subtrees."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in ("script", "style", "noscript"):
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript") and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def _html_to_text(html: str) -> str:
    extractor = _TextExtractor()
    _HTMLParser(extractor).feed(html)
    text = re.sub(r"\n{3,}", "\n\n", " ".join(extractor.parts))
    return re.sub(r"[ \t]+", " ", text)


class _HTMLParser(HTMLParser):
    def __init__(self, extractor: _TextExtractor) -> None:
        super().__init__(convert_charrefs=True)
        self._extractor = extractor

    def handle_starttag(self, tag, attrs):
        self._extractor.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        self._extractor.handle_endtag(tag)

    def handle_data(self, data):
        self._extractor.handle_data(data)


def _duckduckgo_search(query: str) -> list[dict]:
    """DuckDuckGo HTML endpoint. No API key; returns title/url pairs."""
    url = "https://html.duckduckgo.com/html/"
    from . import egress

    body = urllib.parse.urlencode({"q": egress.scrub_outbound(url, query)}).encode()  # best-effort scrub of known secret shapes, not a guarantee (see text_redact limits)
    request = urllib.request.Request(
        url, data=body, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}
    )
    received, ok = 0, False
    try:
        with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310 - fixed endpoint
            raw = response.read(1_000_000)
        received, ok = len(raw), True
    finally:
        egress.record_egress("web", url, sent=len(body), received=received, purpose="web search", ok=ok)
    html = raw.decode("utf-8", errors="replace")
    results: list[dict] = []
    for match in re.finditer(
        r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
        html,
        re.S | re.I,
    ):
        href = _unescape_ddg(match.group(1))
        title = _clean_html(match.group(2))
        if href.startswith("//"):
            href = "https:" + href
        if href.startswith("http"):
            results.append({"title": title, "url": href})
    # Snippets are optional; titles/URLs are enough to fetch the page.
    return results[:10]


def _unescape_ddg(href: str) -> str:
    href = urllib.parse.unquote(href)
    match = re.search(r"[?&]uddg=([^&]+)", href)
    if match:
        return urllib.parse.unquote(match.group(1))
    return href


def _overlap(left: Iterable[str], right: Iterable[str]) -> float:
    a = set(left)
    b = set(right)
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(str(text or "")) if len(s.strip()) > 25]


def _key_sentences(text: str, query: str, limit: int = 6) -> list[str]:
    query_terms = _terms(query)
    sentences = _sentences(text)
    if not sentences:
        return [text.strip()[:500]]

    def score(sentence: str) -> float:
        terms = _terms(sentence)
        if not terms:
            return 0.0
        overlap = len(set(terms) & set(query_terms)) / len(set(query_terms) | set(terms))
        # Position bias: the opening sentences usually carry the answer.
        return overlap * 1.5 + (1.0 if sentences.index(sentence) < 3 else 0.0)

    ranked = sorted(enumerate(sentences), key=lambda pair: score(pair[1]), reverse=True)
    picked = sorted(index for index, _ in ranked[:limit])
    return [sentences[i] for i in picked]


def _split_claims(raw: str) -> list[dict]:
    """Accept {"claims": [...]} or a bare list; tolerate a fenced JSON block."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                data = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return []
        else:
            return []
    if isinstance(data, dict):
        data = data.get("claims", [])
    if not isinstance(data, list):
        return []
    claims = []
    for item in data:
        if isinstance(item, str):
            claims.append({"claim": item, "evidence_ids": []})
        elif isinstance(item, dict):
            claim = str(item.get("claim") or item.get("text") or "").strip()
            ids = item.get("evidence_ids") or item.get("citations") or []
            if isinstance(ids, str):
                ids = [ids]
            claims.append({"claim": claim, "evidence_ids": [str(i) for i in ids]})
    return [c for c in claims if c["claim"]]


def _support(claim: str, docs: Sequence[SourceDoc], cited: Sequence[str]) -> tuple[float, str]:
    """Best word-overlap of `claim` with a cited doc; returns (score, doc id)."""
    by_id = {doc.id: doc for doc in docs}
    claim_terms = set(_terms(claim))
    if not claim_terms:
        return 0.0, ""
    best = (0.0, "")
    for doc_id in cited:
        doc = by_id.get(doc_id)
        if doc is None:
            continue
        for sentence in _sentences(doc.text) or [doc.text]:
            sentence_terms = set(_terms(sentence))
            if not sentence_terms:
                continue
            overlap = len(claim_terms & sentence_terms) / len(claim_terms)
            if overlap > best[0]:
                best = (overlap, doc_id)
    return best


def _detect_conflicts(docs: Sequence[SourceDoc]) -> list[Conflict]:
    """Flag pairs of sentences that assert different numbers for the same topic.

    Heuristic: same first content word, same trailing unit/percent, different
    numeric value. It catches the common "revenue was $X vs $Y" collision and
    deliberately misses subtler contradictions.
    """
    found: list[Conflict] = []
    seen: set[tuple] = set()
    for left_doc in docs:
        for left in _sentences(left_doc.text):
            left_numbers = _NUMBER_RE.findall(left)
            if not left_numbers:
                continue
            left_key = (left.split()[0].casefold().strip(".,:;"), left_numbers[0].replace(" ", ""))
            for right_doc in docs:
                if right_doc.id == left_doc.id:
                    continue
                for right in _sentences(right_doc.text):
                    if right.split()[0].casefold().strip(".,:;") != left_key[0]:
                        continue
                    right_numbers = _NUMBER_RE.findall(right)
                    if not right_numbers:
                        continue
                    if right_numbers[0].replace(" ", "") == left_key[1]:
                        continue
                    unit = ""
                    left_tail = left.lower()
                    for token in ("percent", "%", "mb", "gb", "kb", "million", "billion"):
                        if token in left_tail:
                            unit = token
                            break
                    if unit and unit not in right.lower():
                        continue
                    key = (left_key[0], left_numbers[0], right_numbers[0], left_doc.id, right_doc.id)
                    if key in seen:
                        continue
                    seen.add(key)
                    found.append(
                        Conflict(
                            topic=left_key[0],
                            values=[left_numbers[0], right_numbers[0]],
                            detail=f"{left_doc.title}: {left.strip()[:200]} || "
                            f"{right_doc.title}: {right.strip()[:200]}",
                            doc_ids=[left_doc.id, right_doc.id],
                        )
                    )
    return found[:20]


def _llm_synthesize(
    llm: LLM,
    question: str,
    docs: Sequence[SourceDoc],
    max_claims: int,
) -> list[dict]:
    excerpts = []
    for doc in docs[:12]:
        excerpts.append(
            f"[{doc.id}] {doc.title} ({doc.kind})\n{_key_sentences(doc.text, question, 4)}"
        )
    prompt = (
        "You are synthesizing a research brief. Using ONLY the evidence below, "
        f"write {max_claims} claims that answer: {question}\n\n"
        "Return JSON: {{\"claims\": [{{\"claim\": \"...\", \"evidence_ids\": [\"id\"]}}]}}\n"
        "Every claim must cite at least one evidence id above. Do not add facts "
        "that are not in the evidence. If the evidence is insufficient, return "
        '{"claims": []}.\n\n' + "\n\n".join(excerpts)
    )
    raw = llm(prompt)
    return _split_claims(raw)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def _stage(steps: list[dict], name: str, started: float, **extra) -> None:
    steps.append({"stage": name, "seconds": round(time.monotonic() - started, 3), **extra})


def run_research(
    question: str,
    *,
    sources: Sequence[str] = ("local",),
    local_roots: Sequence[str | Path] = (),
    llm: LLM | None = None,
    web_source: WebSource | None = None,
    timeout_s: float = 10.0,
    max_results: int = 5,
    max_docs: int = 8,
    max_claims: int = 6,
    allow_unsupported: bool = False,
) -> ResearchResult:
    """Run the five stages and return a report (never raises for source issues).

    Raises ValueError for empty input. Raises ResearchError only for misuse
    (empty question); source failures become ``blocked``/``partial`` results.
    """
    question = " ".join(str(question or "").split())
    if not question:
        raise ValueError("question must not be empty")
    steps: list[dict] = []
    started = time.monotonic()
    enabled = [s.lower() for s in sources if s]
    plan = Plan(
        question=question,
        queries=(question,),
        sources=tuple(enabled) or ("local",),
    )

    # 1. PLAN -- fixed five stages; this documents the contract before I/O.
    _stage(steps, "PLAN", started, queries=list(plan.queries), sources=plan.sources)

    # 2. INVESTIGATE -- fetch from every enabled source, collect errors.
    fetch_started = time.monotonic()
    docs: list[SourceDoc] = []
    errors: list[str] = []
    local_roots = [Path(p).expanduser() for p in local_roots]
    for source_name in plan.sources:
        try:
            if source_name == "local":
                if not local_roots:
                    errors.append("local source requested but no local_roots configured")
                    continue
                for root in local_roots:
                    source = LocalDocsSource(root)
                    result = source.fetch(question, limit=max_results)
                    docs.extend(result.docs)
                    errors.extend(result.errors)
            elif source_name == "web":
                source = web_source or WebSource(timeout_s=timeout_s)
            else:
                errors.append(f"unknown source {source_name!r}")
                continue
            result = source.fetch(question, limit=max_results)
            docs.extend(result.docs)
            errors.extend(result.errors)
        except Exception as exc:  # noqa: BLE001 - a broken source is data, not a crash
            errors.append(f"{source_name}: {type(exc).__name__}: {exc}")
    # Dedupe by id, then by content+title.
    unique: list[SourceDoc] = []
    seen_ids: set[str] = set()
    seen_text: set[tuple[str, str]] = set()
    for doc in docs:
        if doc.id in seen_ids:
            continue
        digest = hashlib.sha256(doc.text[:2000].encode()).hexdigest()[:16]
        key = (doc.kind, digest)
        if key in seen_text:
            continue
        seen_ids.add(doc.id)
        seen_text.add(key)
        unique.append(doc)
    docs = unique[:max_docs]
    _stage(steps, "INVESTIGATE", fetch_started, docs=len(docs), errors=len(errors))

    # 3. REVIEW -- relevance, dedup, conflicts.
    review_started = time.monotonic()
    query_terms = set(_terms(question))
    relevant = [d for d in docs if _overlap(query_terms, _terms(d.text)) > 0]
    if not relevant and docs:
        # Keep the single best document only if it shares at least one content
        # term; otherwise there is no defensible basis for an answer.
        best = max(docs, key=lambda d: _overlap(query_terms, _terms(d.text)), default=None)
        if best is not None and _overlap(query_terms, _terms(best.text)) > 0:
            relevant = [best]
    conflicts = _detect_conflicts(docs)
    _stage(
        steps,
        "REVIEW",
        review_started,
        relevant=len(relevant),
        conflicts=len(conflicts),
        dropped=len(docs) - len(relevant),
    )

    # Fail closed: no usable evidence at all.
    if not relevant:
        return ResearchResult(
            question=question,
            plan=plan,
            sources=[],
            findings=[],
            source_errors=errors,
            status="blocked",
            confidence=0.0,
            steps=steps,
            summary=(
                "Blocked: no usable source text matched the question. "
                + ("; ".join(errors[:3]) if errors else "Configure local sources or web access.")
            ),
        )

    # 4. WRITE -- propose claims, then validate every claim against its citations.
    write_started = time.monotonic()
    candidates: list[dict] = []
    if llm is not None:
        try:
            candidates = _llm_synthesize(llm, question, relevant, max_claims)
        except Exception as exc:  # noqa: BLE001 - fall back to extractive synthesis
            errors.append(f"llm synthesis failed ({type(exc).__name__}: {exc}); using extractive")
    if not candidates:
        for doc in relevant[:6]:
            for sentence in _key_sentences(doc.text, question, 3):
                candidates.append({"claim": sentence, "evidence_ids": [doc.id]})
    # Cap and de-duplicate claims.
    deduped: list[dict] = []
    seen_claims: set[str] = set()
    for candidate in candidates:
        claim = " ".join(candidate["claim"].split())
        key = claim.casefold()
        if not claim or key in seen_claims:
            continue
        seen_claims.add(key)
        deduped.append(candidate)
        if len(deduped) >= max_claims:
            break
    _stage(steps, "WRITE", write_started, candidates=len(deduped), llm=llm is not None)

    # 5. VERIFY -- re-check support, cap confidence on conflicts, classify.
    verify_started = time.monotonic()
    findings: list[Finding] = []
    conflict_ids = {doc.id for doc in relevant if _doc_in_conflicts(doc, conflicts)}
    for candidate in deduped:
        ids = [i for i in candidate.get("evidence_ids", []) if any(d.id == i for d in relevant)]
        if not ids:
            ids = [relevant[0].id]
        score, _best_doc = _support(candidate["claim"], relevant, ids)
        conflicting = bool(set(ids) & conflict_ids)
        if score >= 0.6:
            status = "supported"
        elif score >= 0.34:
            status = "partial"
        else:
            status = "unsupported"
        if conflicting:
            status = "partial" if status == "supported" else status
            note = "cited documents conflict on a numeric claim; confidence capped"
        else:
            note = ""
        if status == "unsupported" and not allow_unsupported:
            # Keep the claim visible but explicitly unverified; the overall
            # status becomes partial and the report never calls it verified.
            note = (note + " " if note else "") + "no evidence overlap with the cited text"
        weight = 1.0 if any(d.kind == "local" for d in relevant if d.id in ids) else 0.85
        confidence = round(min(1.0, score * weight), 3)
        if conflicting:
            confidence = min(confidence, 0.5)
        findings.append(
            Finding(
                claim=candidate["claim"],
                evidence_ids=ids,
                confidence=confidence,
                status=status,
                note=note,
            )
        )
    supported = [f for f in findings if f.status == "supported"]
    if not findings:
        status = "blocked"
        confidence = 0.0
        summary = "Blocked: no claims could be grounded in the retrieved evidence."
    elif not supported:
        status = "partial"
        confidence = 0.0
        summary = "Partial: every proposed claim failed verification; do not treat this as an answer."
    else:
        status = "complete" if all(f.status == "supported" for f in findings) else "partial"
        confidence = round(min(f.confidence for f in supported), 3)
        summary = (
            f"{len(supported)} of {len(findings)} claims verified against cited sources."
            if status == "complete"
            else f"{len(supported)} of {len(findings)} claims verified; "
            f"{len(findings) - len(supported)} need review."
        )
    _stage(steps, "VERIFY", verify_started, findings=len(findings), unsupported=sum(
        f.status == "unsupported" for f in findings
    ))

    return ResearchResult(
        question=question,
        plan=plan,
        sources=relevant,
        findings=findings,
        source_errors=errors,
        status=status,
        confidence=confidence,
        steps=steps,
        conflicts=conflicts,
        summary=summary,
    )


def _doc_in_conflicts(doc: SourceDoc, conflicts: Sequence[Conflict]) -> bool:
    return any(doc.id in conflict.doc_ids for conflict in conflicts)


def _write_markdown(result: ResearchResult) -> str:
    return result.render_markdown()