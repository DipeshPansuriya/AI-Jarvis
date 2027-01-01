"""Screen awareness: capture a macOS screen and turn it into text for Q&A.

Capture uses ``screencapture``; OCR uses the ``tesseract`` binary (or
pytesseract if the binary is absent). No vision model is required: the LLM,
if any, sees OCR text only. Screenshots of text/UI are supported; plots and
photo-only regions yield little text and say so.

Permissions: macOS Screen Recording is granted to the responsible app/binary,
not to Python itself. Capture failures are classified into
``ScreenPermissionError`` with the exact System Settings path; the module never
claims a capture succeeded when the exit code was non-zero or the file is
empty/invalid. Tests use fixture images and injected subprocesses, so no test
needs real screen permission.
"""

from __future__ import annotations

import contextlib
import platform
import re
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

DEFAULT_MAX_OCR_CHARS = 20_000


class ScreenError(RuntimeError):
    """Screen capture/OCR failed in a way the user should see."""


class ScreenPermissionError(ScreenError):
    """macOS denied Screen Recording (or the binary lacks it)."""


@dataclass(frozen=True)
class ScreenCapture:
    path: Path
    width: int
    height: int
    region: str | None = None
    backend: str = "screencapture"


@dataclass
class ScreenText:
    capture: ScreenCapture
    ocr: str
    chars: int
    lines: list[str] = field(default_factory=list)


@dataclass
class ScreenEvidence:
    line: str
    score: float


@dataclass
class ScreenAnswer:
    question: str
    answer: str
    evidence: list[ScreenEvidence]
    confidence: float
    method: str  # "llm" | "extractive" | "none"
    source: str
    ocr_chars: int
    note: str = ""


# ---------------------------------------------------------------------------
# Capture / OCR
# ---------------------------------------------------------------------------


_SCREEN_DIR: Path | None = None


def screen_dir() -> Path:
    """Private (0700) per-process dir for captures; the only place tools may read."""
    global _SCREEN_DIR
    if _SCREEN_DIR is None or not _SCREEN_DIR.is_dir():
        _SCREEN_DIR = Path(tempfile.mkdtemp(prefix="jarvis-screen-")).resolve()  # mkdtemp is 0700
    return _SCREEN_DIR


def _confine(path: str | Path, allowed_dir: str | Path) -> Path:
    """Resolve ``path`` and refuse anything outside ``allowed_dir`` (model-controlled input)."""
    root = Path(allowed_dir).expanduser().resolve()
    target = Path(path).expanduser()
    target = (target if target.is_absolute() else root / target).resolve()
    if target != root and root not in target.parents:
        raise ScreenError(f"path must be inside {root}")
    return target


def _discard(path: Path) -> None:
    """Remove a capture once it has been read (it may show secrets)."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass  # best effort; the capture may already be gone


def _run(cmd: Sequence[str], *, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - argv is built from validated parts
        list(cmd), capture_output=True, text=True, errors="replace", timeout=timeout, check=False
    )


def _parse_region(region: str) -> str:
    """Accept 'x,y,w,h' with non-negative integers; return the screencapture string."""
    parts = [part.strip() for part in str(region or "").split(",")]
    if len(parts) != 4:
        raise ValueError("region must be 'x,y,w,h' (e.g. '100,200,800,600')")
    try:
        x, y, w, h = (int(part) for part in parts)
    except ValueError as exc:
        raise ValueError("region values must be integers") from exc
    if min(x, y, w, h) < 0 or w <= 0 or h <= 0:
        raise ValueError("region values must be >= 0 and width/height > 0")
    return f"{x},{y},{w},{h}"


def _image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(path) as image:
            return int(image.width), int(image.height)
    except Exception:  # noqa: BLE001 - dimensions are cosmetic
        return 0, 0


def _classify_failure(proc: subprocess.CompletedProcess[str], out: Path) -> ScreenError:
    stderr = (proc.stderr or "").strip()
    lowered = stderr.lower()
    if proc.returncode != 0 and any(
        token in lowered for token in ("not authorized", "not allowed", "screen recording", "tcc", "permission")
    ):
        return ScreenPermissionError(
            "Screen capture is blocked by macOS Screen Recording permission for the "
            f"responsible binary ({stderr.splitlines()[0] if stderr else 'unknown'}).\n"
            "Fix: System Settings > Privacy & Security > Screen & System Audio Recording, "
            "enable the interpreter/Terminal running AI-OS, then retry. macOS never grants "
            "this automatically."
        )
    if not out.is_file() or out.stat().st_size == 0:
        return ScreenError(f"screencapture produced no image (exit {proc.returncode}): {stderr}")
    return ScreenError(f"screencapture failed (exit {proc.returncode}): {stderr}")


def capture_screen(
    out_path: str | Path | None = None,
    *,
    region: str | None = None,
    timeout: float = 30.0,
) -> ScreenCapture:
    """Capture the primary screen (or a region) to a PNG.

    ``region`` is ``x,y,w,h`` in screen points. If ``out_path`` is omitted a
    temp file is used. Raises ScreenPermissionError/ScreenError; never returns
    a missing/empty image as success.
    """
    if shutil.which("screencapture") is None:
        raise ScreenError("screencapture not found; this must be macOS")
    if platform.system() != "Darwin":
        raise ScreenError("screen capture is macOS-only (screencapture)")
    region_arg = _parse_region(region) if region else None
    out = Path(out_path).expanduser() if out_path else screen_dir() / f"jarvis-screen-{uuid.uuid4().hex}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["screencapture", "-x"]
    if region_arg:
        cmd.extend(["-R", region_arg])
    cmd.append(str(out))
    try:
        proc = _run(cmd, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ScreenError("screencapture timed out") from exc
    if proc.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        raise _classify_failure(proc, out)
    width, height = _image_size(out)
    return ScreenCapture(path=out, width=width, height=height, region=region_arg)


def ocr_image(path: str | Path, *, lang: str = "eng") -> str:
    """OCR an image to text using tesseract (or pytesseract fallback)."""
    image = Path(path).expanduser()
    if not image.is_file():
        raise ScreenError(f"no such image: {image}")
    binary = shutil.which("tesseract")
    if binary:
        try:
            proc = _run([binary, str(image), "stdout", "-l", lang], timeout=60)
        except subprocess.TimeoutExpired as exc:
            raise ScreenError("tesseract timed out") from exc
        if proc.returncode != 0:
            raise ScreenError(f"tesseract failed: {(proc.stderr or '').strip()}")
        return (proc.stdout or "").strip()
    # Fallback: pytesseract (pulls in its own binary path handling).
    try:
        import pytesseract
        from PIL import Image

        return pytesseract.image_to_string(Image.open(image), lang=lang).strip()
    except Exception as exc:  # noqa: BLE001 - no OCR engine available
        raise ScreenError(f"no OCR engine available (install tesseract): {exc}") from exc


def capture_ocr(
    out_path: str | Path | None = None,
    *,
    region: str | None = None,
    lang: str = "eng",
) -> ScreenText:
    capture = capture_screen(out_path, region=region)
    try:
        ocr = ocr_image(capture.path, lang=lang)
    except BaseException:
        if out_path is None:  # our own temp screenshot: never leave it behind when OCR fails
            with contextlib.suppress(OSError):
                Path(capture.path).unlink()
        raise
    lines = [line.strip() for line in ocr.splitlines() if line.strip()]
    return ScreenText(capture=capture, ocr=ocr, chars=len(ocr), lines=lines)


# ---------------------------------------------------------------------------
# Text context / Q&A over OCR
# ---------------------------------------------------------------------------


def _terms(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+(?:[.'-][a-z0-9]+)*", text.casefold())
        if len(token) > 2
    ]


_STOPWORDS = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has
    have how i if in into is it its me my no not of on or our shall should
    so that the their them then there these they this those to too was we
    were what when where which who why will with would you your
    """.split()
)


def _score_line(line: str, terms: set[str]) -> float:
    line_terms = set(_terms(line)) - _STOPWORDS
    if not line_terms or not terms:
        return 0.0
    return len(line_terms & terms) / len(terms)


def _relevant_lines(ocr: str, question: str, limit: int = 6) -> list[tuple[str, float]]:
    terms = set(_terms(question)) - _STOPWORDS
    scored = [(line, _score_line(line, terms)) for line in ocr.splitlines() if line.strip()]
    scored = [(line, score) for line, score in scored if score > 0]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:limit]


def answer_from_ocr(
    question: str,
    ocr: str,
    llm: Callable[[str], str] | None = None,
    *,
    source: str = "screen OCR",
    max_evidence: int = 4,
) -> ScreenAnswer:
    """Answer a question from OCR text (no capture, useful for fixtures/tests)."""
    question = " ".join(str(question or "").split())
    if not question:
        raise ValueError("question must not be empty")
    lines = [line.strip() for line in (ocr or "").splitlines() if line.strip()]
    if not lines:
        return ScreenAnswer(
            question=question,
            answer="No text found on the screen.",
            evidence=[],
            confidence=0.0,
            method="none",
            source=source,
            ocr_chars=len(ocr or ""),
            note="OCR returned no text; the region may be an image/photo or capture failed.",
        )
    relevant = _relevant_lines("\n".join(lines), question, limit=max_evidence)
    if callable(llm) and relevant:
        excerpt = "\n".join(line for line, _ in relevant[:max_evidence])
        prompt = (
            "Answer the question using ONLY the screen text below. "
            "If the screen does not contain the answer, say so. "
            "Do not use outside knowledge.\n\n"
            f"Question: {question}\n\nScreen text:\n{excerpt}"
        )
        try:
            answer = str(llm(prompt)).strip()
        except Exception:  # noqa: BLE001 - fall back to extractive
            answer = " ".join(line for line, _ in relevant[:3])
            method = "extractive"
        else:
            method = "llm"
        return ScreenAnswer(
            question=question,
            answer=answer or "No answer found in the screen text.",
            evidence=[ScreenEvidence(line=line, score=score) for line, score in relevant[:3]],
            confidence=0.75 if answer else 0.0,
            method=method,
            source=source,
            ocr_chars=len(ocr),
        )
    if relevant:
        answer = " ".join(line for line, _ in relevant[:3])
        confidence = round(min(1.0, sum(score for _, score in relevant[:3]) / max(1, len(relevant[:3]))), 3)
        return ScreenAnswer(
            question=question,
            answer=answer,
            evidence=[ScreenEvidence(line=line, score=score) for line, score in relevant[:3]],
            confidence=confidence,
            method="extractive",
            source=source,
            ocr_chars=len(ocr),
        )
    # No line matched: show the most substantive lines rather than nothing.
    substantive = [line for line in lines if len(line) > 25][:3]
    answer = " ".join(substantive) if substantive else lines[0]
    return ScreenAnswer(
        question=question,
        answer=answer,
        evidence=[ScreenEvidence(line=line, score=0.0) for line in substantive[:1]],
        confidence=0.15,
        method="extractive",
        source=source,
        ocr_chars=len(ocr),
        note="No line repeated the question terms; showing the strongest available text.",
    )


def answer_from_screen(
    question: str,
    llm: Callable[[str], str] | None = None,
    *,
    region: str | None = None,
    out_path: str | Path | None = None,
) -> ScreenAnswer:
    """Capture the screen, OCR it, and answer from the text."""
    screen_text = capture_ocr(out_path=out_path, region=region)
    if out_path is None:
        _discard(screen_text.capture.path)
    return answer_from_ocr(question, screen_text.ocr, llm, source="screen capture")


def screen_context(question: str, *, region: str | None = None, max_chars: int = 4000) -> str:
    """Return OCR text context relevant to ``question`` for a chat/LLM prompt."""
    screen_text = capture_ocr(region=region)
    _discard(screen_text.capture.path)
    relevant = _relevant_lines(screen_text.ocr, question, limit=8)
    if not relevant:
        body = screen_text.ocr[:max_chars]
        note = "No lines matched the question; returning the beginning of the OCR."
    else:
        body = "\n".join(line for line, _ in relevant)
        note = ""
    header = f"Screen OCR ({screen_text.chars} chars)"
    if note:
        header += f" — {note}"
    return (header + "\n" + body)[:max_chars]


def permission_hint() -> str:
    return (
        "macOS Screen Recording permission is required. Open System Settings > "
        "Privacy & Security > Screen & System Audio Recording and enable the app/binary "
        "running AI-OS (often Terminal or python3.12), then retry. macOS will not grant "
        "this automatically."
    )


# ---------------------------------------------------------------------------
# Tool exposure
# ---------------------------------------------------------------------------


def build_screen_tools(
    llm: Callable[[str], str] | None = None, allowed_dir: str | Path | None = None
) -> list:
    """Tools: screen_capture, screen_ocr, screen_qa.

    ``screen_ocr``/``screen_qa`` with a path read an existing image, but only
    from ``allowed_dir`` (default: the private capture dir); captures always go
    to that private dir and are deleted after OCR. Output is redacted.
    """
    from .text_redact import redact_free_text
    from .tool_spec import ToolSpec

    def _allowed() -> Path:
        return Path(allowed_dir).expanduser() if allowed_dir else screen_dir()

    def screen_capture(region: str | None = None) -> str:
        try:
            capture = capture_screen(None, region=region)
            try:
                ocr = redact_free_text(ocr_image(capture.path))
            finally:
                _discard(capture.path)
            return (
                f"captured screen ({capture.width}x{capture.height}"
                f"{', region ' + capture.region if capture.region else ''})\n"
                f"OCR chars: {len(ocr)}\n{ocr[:4000]}"
            )
        except (ScreenError, ValueError) as exc:
            return f"error: {exc}"

    def screen_ocr(path: str | None = None, region: str | None = None) -> str:
        try:
            if path:
                text = redact_free_text(ocr_image(_confine(path, _allowed())))
                source = Path(path).name
            else:
                shot = capture_ocr(region=region)
                _discard(shot.capture.path)
                text = redact_free_text(shot.ocr)
                source = "screen capture"
            return f"source: {source}\nchars: {len(text)}\n{text[:8000]}"
        except (ScreenError, ValueError) as exc:
            return f"error: {exc}"

    def screen_qa(question: str, path: str | None = None) -> str:
        try:
            if path:
                answer = answer_from_ocr(
                    question,
                    redact_free_text(ocr_image(_confine(path, _allowed()))),
                    llm,
                    source=Path(path).name,
                )
            else:
                answer = answer_from_screen(question, llm, region=None)
            lines = [
                f"Q: {answer.question}",
                f"A: {answer.answer}",
                f"method: {answer.method} · confidence: {answer.confidence:.2f} · "
                f"OCR chars: {answer.ocr_chars}",
            ]
            if answer.note:
                lines.append(f"note: {answer.note}")
            for item in answer.evidence:
                lines.append(f"- {item.line[:400]}")
            return "\n".join(lines)
        except ScreenError as exc:
            return f"error: {exc}"
        except ValueError as exc:
            return f"error: {exc}"

    return [
        ToolSpec(
            name="screen_capture",
            description="Capture the macOS screen (optionally a region) and return OCR text. Requires Screen Recording permission.",
            parameters={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "optional x,y,w,h"},
                },
            },
            handler=screen_capture,
        ),
        ToolSpec(
            name="screen_ocr",
            description="OCR an image path, or capture the screen and OCR it. Returns text only.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "optional image file name from the capture dir; captures when omitted"},
                    "region": {"type": "string", "description": "optional x,y,w,h for capture"},
                },
            },
            handler=screen_ocr,
        ),
        ToolSpec(
            name="screen_qa",
            description="Answer a question from the screen (capture + OCR, or an existing image path).",
            parameters={
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "path": {"type": "string", "description": "optional image path instead of capturing"},
                },
                "required": ["question"],
            },
            handler=screen_qa,
        ),
    ]