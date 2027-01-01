"""File intelligence: read, chunk, summarize, extract facts and answer Q&A.

Supported local documents: .txt, .md, .pdf (via pypdf, optional dependency) and
.docx (read via the standard library zipfile/XML, no extra dependency). Any
other extension is refused with a clear error rather than guessed.

Design:

* Reading is separated from understanding: ``read_document`` returns the full
  text plus per-page text, and a SHA-256, so callers can cache/dedupe.
* Chunking is deterministic (size/overlap in characters, sentence-aligned where
  possible) and chunk ids are stable per file, which gives Q&A citations.
* Summarization and QA are extractive by default. An optional LLM can produce
  a summary/answer, but a QA answer must cite chunk ids whose text supports
  the answer; otherwise the extractive answer is used. Nothing is fabricated
  when the evidence is thin: confidence is reported and ``method`` says which
  path produced the result.
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

SUPPORTED_EXTENSIONS = (".txt", ".md", ".pdf", ".docx")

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


class DocumentError(RuntimeError):
    """Unsupported/missing/unreadable document; safe to show to a user."""


@dataclass
class Document:
    path: Path
    name: str
    kind: str
    text: str
    pages: list[str]
    sha256: str
    char_count: int

    @property
    def page_count(self) -> int:
        return len(self.pages)


@dataclass
class Chunk:
    id: str
    text: str
    index: int
    start: int
    end: int


@dataclass
class Summary:
    text: str
    key_points: list[str]
    method: str  # "llm" | "extractive"
    sentence_count: int
    char_count: int


@dataclass
class Evidence:
    chunk_id: str
    text: str
    score: float


@dataclass
class Answer:
    question: str
    answer: str
    evidence: list[Evidence]
    confidence: float
    method: str  # "llm" | "extractive"
    note: str = ""


@dataclass
class Fact:
    text: str
    reason: str  # "number" | "date" | "definition"


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _terms(text: str) -> list[str]:
    return [t for t in _TERM_RE.findall(str(text or "").casefold()) if t not in _STOPWORDS]


def _overlap(left: Iterable[str], right: Iterable[str]) -> float:
    a, b = set(left), set(right)
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


MAX_PDF_PAGES = 300
MAX_DOCX_XML_BYTES = 20_000_000


def _sha256_file(path: Path) -> str:
    """Hash in 1 MB chunks so a big file never sits fully in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1_048_576), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_pdf(path: Path, max_chars: int = 2_000_000) -> tuple[str, list[str]]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise DocumentError("PDF reading needs pypdf (pip install pypdf)") from exc
    try:
        reader = PdfReader(str(path))
        pages = []
        total = 0
        for page in reader.pages[:MAX_PDF_PAGES]:
            extracted = (page.extract_text() or "").strip()
            pages.append(extracted)
            total += len(extracted)
            if total >= max_chars:
                break
    except Exception as exc:  # noqa: BLE001 - corrupted PDF
        raise DocumentError(f"cannot read PDF {path.name}: {type(exc).__name__}: {exc}") from exc
    if not pages or not any(pages):
        raise DocumentError(f"PDF {path.name} has no extractable text")
    text = "\n\n".join(f"[page {i + 1}]\n{page}" for i, page in enumerate(pages))
    return text, pages


def _read_docx(path: Path) -> tuple[str, list[str]]:
    try:
        with zipfile.ZipFile(path) as archive:
            if archive.getinfo("word/document.xml").file_size > MAX_DOCX_XML_BYTES:
                raise DocumentError(f"DOCX {path.name} is too large to read safely")
            xml = archive.read("word/document.xml").decode("utf-8", errors="replace")
    except (KeyError, zipfile.BadZipFile, OSError) as exc:
        raise DocumentError(f"cannot read DOCX {path.name}: {exc}") from exc
    xml = re.sub(r"</w:p>", "\n", xml)
    text = re.sub(r"<[^>]+>", "", xml)
    import html as html_module

    text = html_module.unescape(text)
    pages = [block.strip() for block in text.split("\n\n") if block.strip()]
    return text.strip(), pages or [text.strip()]


def read_document(path: str | Path, *, max_chars: int = 2_000_000) -> Document:
    """Read a supported local document into text + pages.

    Raises DocumentError for unsupported/missing/encrypted/unreadable files.
    """
    path = Path(path).expanduser()
    if not path.exists():
        raise DocumentError(f"no such file: {path}")
    if not path.is_file():
        raise DocumentError(f"not a file: {path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise DocumentError(f"unsupported file type {suffix or '(none)'}; supported: {supported}")
    try:
        if suffix == ".pdf":
            text, pages = _read_pdf(path, max_chars)
        elif suffix == ".docx":
            text, pages = _read_docx(path)
        else:
            # Read at most 4 bytes per allowed char (UTF-8 worst case), not the whole file.
            with path.open("rb") as handle:
                raw = handle.read(max_chars * 4 + 1)
            text = raw[: max_chars * 4].decode("utf-8", errors="replace")
            pages = [text.strip()] if text.strip() else [""]
    except DocumentError:
        raise
    except Exception as exc:  # noqa: BLE001 - clean error, never a traceback
        raise DocumentError(f"cannot read {path.name}: {type(exc).__name__}: {exc}") from exc
    if len(text) > max_chars:
        text = text[:max_chars]
        pages = [text]
    if not text.strip():
        raise DocumentError(f"{path.name} contains no text")
    digest = _sha256_file(path)
    return Document(
        path=path,
        name=path.name,
        kind=suffix.lstrip("."),
        text=text,
        pages=pages,
        sha256=digest,
        char_count=len(text),
    )


# ---------------------------------------------------------------------------
# Chunking / retrieval
# ---------------------------------------------------------------------------


def chunk_text(
    text: str,
    *,
    size_chars: int = 1200,
    overlap_chars: int = 200,
    prefix: str = "doc",
) -> list[Chunk]:
    """Deterministic sentence-aligned chunks with overlap.

    Chunk ids are ``{prefix}#chunk{index}`` and include character offsets, so
    callers can cite them and UI code can highlight the source.
    """
    text = str(text or "")
    if not text.strip():
        return []
    size = max(200, int(size_chars))
    overlap = max(0, min(int(overlap_chars), size // 4))
    chunks: list[Chunk] = []
    start = 0
    index = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Prefer a sentence/paragraph boundary near the end, but never
            # shrink the window below a useful size.
            window = text[start:end]
            match = None
            for regex in (r"(?<=[.!?])\s", r"\n\n", r" "):
                match = None
                for found in re.finditer(regex, window):
                    if found.start() >= size // 2:
                        match = found
                        break
                if match is not None:
                    break
            if match is not None and match.end() > size // 2:
                end = start + match.end()
        piece = text[start:end].strip()
        if piece:
            chunks.append(
                Chunk(
                    id=f"{prefix}#chunk{index}",
                    text=piece,
                    index=index,
                    start=start,
                    end=end,
                )
            )
            index += 1
        if end >= len(text):
            break
        next_start = max(end - overlap, start + 1)
        # Don't start the next chunk mid-word when overlapping.
        if overlap:
            boundary = text.rfind(" ", start + 1, next_start)
            if boundary != -1:
                next_start = boundary + 1
        if next_start >= len(text):
            break
        start = next_start
    return chunks


def chunk_document(document: Document, **kwargs) -> list[Chunk]:
    prefix = document.path.stem
    return chunk_text(document.text, prefix=prefix, **kwargs)


def rank_chunks(
    chunks: Sequence[Chunk], question: str, limit: int = 4
) -> list[tuple[Chunk, float]]:
    question_terms = _terms(question)
    if not question_terms:
        return [(chunk, 0.0) for chunk in list(reversed(chunks))[:limit]]
    scored: list[tuple[Chunk, float]] = []
    for chunk in chunks:
        score = _overlap(question_terms, _terms(chunk.text))
        # A little position/length bias so the opening context wins ties.
        scored.append((chunk, score + (0.02 if chunk.index == 0 else 0.0)))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:max(1, int(limit))]


# ---------------------------------------------------------------------------
# Summarization
# ---------------------------------------------------------------------------


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(str(text or "")) if len(s.strip()) > 8]


def extractive_summary(
    text: str, *, max_sentences: int = 5, max_points: int = 5
) -> Summary:
    """Frequency + position based summary; no model, no hallucination."""
    sentences = _sentences(text)
    if not sentences:
        flat = " ".join(str(text or "").split())
        return Summary(
            text=flat[:1000],
            key_points=[flat[:500]] if flat else [],
            method="extractive",
            sentence_count=0,
            char_count=len(flat),
        )
    frequencies: dict[str, int] = {}
    for sentence in sentences:
        for term in set(_terms(sentence)):
            frequencies[term] = frequencies.get(term, 0) + 1

    def score(sentence: str, index: int) -> float:
        terms = _terms(sentence)
        if not terms:
            return 0.0
        score_value = sum(frequencies.get(t, 0) for t in terms) / len(terms)
        if index < 2:
            score_value += 0.5
        if len(terms) > 12:
            score_value += 0.25
        return score_value

    ranked = sorted(enumerate(sentences), key=lambda pair: score(pair[1], pair[0]), reverse=True)
    chosen = sorted(index for index, _ in ranked[:max(1, int(max_sentences))])
    summary = " ".join(sentences[i] for i in chosen)
    key_points = [sentences[i] for i, _ in ranked[: max(1, int(max_points))]]
    return Summary(
        text=summary,
        key_points=key_points,
        method="extractive",
        sentence_count=len(sentences),
        char_count=len(text),
    )


def summarize_document(
    document: Document,
    llm: Callable[[str], str] | None = None,
    *,
    max_sentences: int = 5,
) -> Summary:
    extractive = extractive_summary(document.text, max_sentences=max_sentences)
    if not callable(llm):
        return extractive
    prompt = (
        f"Summarize this document in at most {max_sentences} sentences. "
        "Then add a line 'KEY POINTS' and 3-5 short bullet lines. "
        "Use only the document; do not invent details.\n\n"
        f"Document: {document.name}\n\n{document.text[:30000]}"
    )
    try:
        raw = str(llm(prompt)).strip()
    except Exception:  # noqa: BLE001 - fall back to extractive on any model error
        return extractive
    if not raw:
        return extractive
    summary = raw
    key_points = extractive.key_points
    if "KEY POINTS" in raw:
        head, _, points = raw.partition("KEY POINTS")
        summary = head.strip() or extractive.text
        key_points = [
            line.strip(" -*\t") for line in points.splitlines() if line.strip(" -*\t")
        ][:5]
    return Summary(
        text=summary,
        key_points=key_points,
        method="llm",
        sentence_count=extractive.sentence_count,
        char_count=len(document.text),
    )


def extract_facts(document: Document, *, limit: int = 20) -> list[Fact]:
    """Extract sentences with numbers, dates, or definitional wording."""
    facts: list[Fact] = []
    seen: set[str] = set()
    for sentence in _sentences(document.text):
        key = sentence.casefold()
        if key in seen:
            continue
        reason = None
        if re.search(r"\d", sentence):
            reason = "number"
        elif re.search(r"\b(?:19|20)\d{2}\b", sentence):
            reason = "date"
        elif re.match(r"^(?:[A-Z][^.]{1,80}?)\s+(?:is|are|was|were)\b", sentence):
            reason = "definition"
        if reason is None:
            continue
        seen.add(key)
        facts.append(Fact(text=sentence, reason=reason))
        if len(facts) >= int(limit):
            break
    return facts


# ---------------------------------------------------------------------------
# Q&A
# ---------------------------------------------------------------------------


def _answer_from_chunks(
    question: str, ranked: list[tuple[Chunk, float]]
) -> Answer:
    if not ranked:
        return Answer(
            question=question,
            answer="No relevant text found in the document.",
            evidence=[],
            confidence=0.0,
            method="extractive",
            note="no chunks matched the question",
        )
    top_chunk, top_score = ranked[0]
    sentences = _sentences(top_chunk.text) or [top_chunk.text]
    question_terms = set(_terms(question))
    matching = [
        sentence
        for sentence in sentences
        if len(set(_terms(sentence)) & question_terms) >= 2
    ]
    answer = " ".join(matching[:2]) if matching else sentences[0]
    evidence = [
        Evidence(
            chunk_id=chunk.id,
            text=chunk.text[:1200],
            score=round(score, 4),
        )
        for chunk, score in ranked[:3]
    ]
    confidence = round(min(1.0, top_score + (0.1 if matching else 0.0)), 3)
    note = "" if matching else "no sentence repeated the question terms; best chunk used"
    return Answer(
        question=question,
        answer=answer.strip(),
        evidence=evidence,
        confidence=confidence,
        method="extractive",
        note=note,
    )


def _llm_answer(
    llm: Callable[[str], str], question: str, ranked: list[tuple[Chunk, float]]
) -> Answer | None:
    excerpts = "\n\n".join(f"[{chunk.id}]\n{chunk.text[:2500]}" for chunk, _ in ranked[:4])
    prompt = (
        "Answer the question using ONLY the excerpts. Return JSON: "
        '{"answer": "...", "evidence_ids": ["chunk id", ...]}. '
        "Every evidence id must be listed above. If the excerpts do not answer "
        "the question, return {\"answer\": \"\", \"evidence_ids\": []}.\n\n"
        f"Question: {question}\n\n{excerpts}"
    )
    try:
        raw = str(llm(prompt)).strip()
    except Exception:  # noqa: BLE001 - fall back to extractive
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    answer = str(data.get("answer") or "").strip()
    ids = data.get("evidence_ids") or []
    if isinstance(ids, str):
        ids = [ids]
    ids = [str(i) for i in ids]
    by_id = {chunk.id: chunk for chunk, _ in ranked}
    if not answer or not ids or not any(i in by_id for i in ids):
        return None
    valid_ids = [i for i in ids if i in by_id]
    # Require the answer to share terms with at least one cited chunk; an LLM
    # answer that is unsupported by its own citations is discarded.
    cited_text = " ".join(by_id[i].text for i in valid_ids)
    if _overlap(_terms(answer), _terms(cited_text)) < 0.2:
        return None
    confidence = round(
        min(0.95, max(score for chunk, score in ranked[:4] if chunk.id in valid_ids) + 0.15),
        3,
    )
    evidence = [
        Evidence(
            chunk_id=chunk.id,
            text=chunk.text[:1200],
            score=round(score, 4),
        )
        for chunk, score in ranked[:4]
        if chunk.id in valid_ids
    ]
    return Answer(
        question=question,
        answer=answer,
        evidence=evidence,
        confidence=confidence,
        method="llm",
    )


def answer_question(
    document: Document,
    question: str,
    llm: Callable[[str], str] | None = None,
    *,
    max_chunks: int = 4,
) -> Answer:
    chunks = chunk_document(document)
    ranked = rank_chunks(chunks, question, limit=max_chunks)
    if llm is not None:
        llm_answer = _llm_answer(llm, question, ranked)
        if llm_answer is not None:
            return llm_answer
    return _answer_from_chunks(question, ranked)


def answer_questions(
    document: Document,
    questions: Sequence[str],
    llm: Callable[[str], str] | None = None,
    *,
    max_chunks: int = 4,
) -> list[Answer]:
    return [answer_question(document, q, llm, max_chunks=max_chunks) for q in questions]


# ---------------------------------------------------------------------------
# Tool exposure
# ---------------------------------------------------------------------------


def build_file_intelligence_tools(root: str | Path | None = None) -> list:
    """Tools: file_summarize / file_qa / file_facts.

    When ``root`` is given, paths must resolve underneath it (sandbox). Without
    a root, the user explicitly passes a path and only supported extensions
    are read.
    """
    from .tool_spec import ToolSpec

    base = Path(root).expanduser().resolve() if root else None

    def _resolve(path: str) -> Path:
        candidate = Path(path).expanduser()
        if base is not None:
            candidate = (base / candidate).resolve()
            if base not in candidate.parents and candidate != base:
                raise DocumentError(f"path escapes the document root: {path}")
        else:
            candidate = candidate.resolve()
        return candidate

    def file_summarize(path: str, max_sentences: int = 5) -> str:
        try:
            document = read_document(_resolve(path))
            summary = summarize_document(document, None, max_sentences=max_sentences)
            lines = [
                f"{document.name} ({document.kind}, {document.page_count} page(s), "
                f"{document.char_count} chars)",
                f"method: {summary.method}",
                "",
                summary.text,
                "",
                "Key points:",
            ]
            lines.extend(f"- {point}" for point in summary.key_points)
            return "\n".join(lines)
        except DocumentError as exc:
            return f"error: {exc}"

    def file_qa(path: str, question: str) -> str:
        try:
            document = read_document(_resolve(path))
            answer = answer_question(document, question, None)
            lines = [
                f"Q: {answer.question}",
                f"A: {answer.answer}",
                f"method: {answer.method} · confidence: {answer.confidence:.2f}",
            ]
            if answer.note:
                lines.append(f"note: {answer.note}")
            for item in answer.evidence:
                lines.append(f"- [{item.chunk_id}] score {item.score:.3f}: {item.text[:300]}")
            return "\n".join(lines)
        except DocumentError as exc:
            return f"error: {exc}"

    def file_facts(path: str, limit: int = 20) -> str:
        try:
            document = read_document(_resolve(path))
            facts = extract_facts(document, limit=limit)
            if not facts:
                return f"{document.name}: no numeric/date/definition facts found"
            return "\n".join(f"[{fact.reason}] {fact.text}" for fact in facts)
        except DocumentError as exc:
            return f"error: {exc}"

    return [
        ToolSpec(
            name="file_summarize",
            description="Summarize a local .txt/.md/.pdf/.docx file (extractive by default).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "file path"},
                    "max_sentences": {"type": "integer", "description": "default 5"},
                },
                "required": ["path"],
            },
            handler=file_summarize,
        ),
        ToolSpec(
            name="file_qa",
            description="Answer a question about a local document, citing chunk ids.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "question": {"type": "string"},
                },
                "required": ["path", "question"],
            },
            handler=file_qa,
        ),
        ToolSpec(
            name="file_facts",
            description="Extract numeric/date/definition sentences from a local document.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer", "description": "default 20"},
                },
                "required": ["path"],
            },
            handler=file_facts,
        ),
    ]