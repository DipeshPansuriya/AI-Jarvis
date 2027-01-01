"""Tests for the five-stage research pipeline (mocked sources/LLM only)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis import research as R  # noqa: E402


def write_doc(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def make_pdf(path: Path, text: str) -> Path:
    """Minimal one-page PDF with a Helvetica text object (no dependencies)."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"),
    ]
    stream = f"BT /F1 14 Tf 72 700 Td ({text}) Tj ET".encode()
    objects.append(
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
    )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{index} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets[1:]:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    path.write_bytes(out)
    return path


class ScriptedLLM:
    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.replies:
            raise AssertionError("unexpected extra LLM call")
        return self.replies.pop(0)


def test_pipeline_is_five_stages_and_cites_local_evidence(tmp_path):
    write_doc(tmp_path / "apple.md", "The Eiffel Tower is in Paris. It is 330 metres tall.")
    write_doc(tmp_path / "bridge.txt", "The bridge is open. Traffic is light.")

    result = R.run_research(
        "Where is the Eiffel Tower and how tall is it?",
        sources=("local",),
        local_roots=(tmp_path,),
    )

    assert [step["stage"] for step in result.steps] == [
        "PLAN", "INVESTIGATE", "REVIEW", "WRITE", "VERIFY"
    ]
    assert result.status == "complete"
    assert result.findings
    assert all(f.evidence_ids for f in result.findings)
    assert all(f.status == "supported" for f in result.findings)
    rendered = result.render_markdown()
    assert "## Findings" in rendered
    assert "citations:" in rendered
    assert "Status: **complete**" in rendered


def test_pdf_is_read_and_cited(tmp_path):
    make_pdf(tmp_path / "facts.pdf", "The bridge is open. Traffic is light.")
    result = R.run_research(
        "Is the bridge open?", sources=("local",), local_roots=(tmp_path,)
    )
    assert result.status == "complete"
    assert any("facts.pdf" in doc.title for doc in result.sources)
    assert result.findings and all(
        any("facts.pdf" in relevant.title for relevant in result.sources if relevant.id == eid)
        for finding in result.findings
        for eid in finding.evidence_ids
    )


def test_llm_claim_without_support_is_unverified_not_verified(tmp_path):
    write_doc(tmp_path / "doc.md", "The Eiffel Tower is in Paris and is 330 metres tall.")
    llm = ScriptedLLM(
        ['{"claims": [{"claim": "The moon is made of cheese.", "evidence_ids": ["local-0"]}]}']
    )
    result = R.run_research(
        "What is the Eiffel Tower?",
        sources=("local",),
        local_roots=(tmp_path,),
        llm=llm,
    )
    assert result.status == "partial"
    assert result.findings
    assert any(f.status == "unsupported" for f in result.findings)
    assert "UNSUPPORTED" in result.render_markdown()
    assert result.confidence == 0.0


def test_llm_cannot_fabricate_a_source_id(tmp_path):
    write_doc(tmp_path / "doc.md", "The Eiffel Tower is in Paris.")
    llm = ScriptedLLM(
        ['{"claims": [{"claim": "The Eiffel Tower is in Paris.", "evidence_ids": ["web-does-not-exist"]}]}']
    )
    result = R.run_research(
        "Where is the Eiffel Tower?",
        sources=("local",),
        local_roots=(tmp_path,),
        llm=llm,
    )
    # The invented id is replaced by a real one, but support is still measured
    # against the real text; a fluent claim with no overlap stays unverified.
    assert result.findings
    assert all(set(f.evidence_ids) <= {doc.id for doc in result.sources} for f in result.findings)
    assert result.status in {"partial", "complete"}
    if result.status == "complete":
        # Same words are in the source, so this is legitimately supported.
        assert all(f.status == "supported" for f in result.findings)


def test_blocked_when_no_source_matches(tmp_path):
    write_doc(tmp_path / "cats.md", "Cats sleep twelve hours a day and like warm places.")
    result = R.run_research(
        "What is the GDP of Japan?", sources=("local",), local_roots=(tmp_path,)
    )
    assert result.status == "blocked"
    assert result.findings == []
    assert result.confidence == 0.0
    assert "Blocked" in result.render_markdown()


def test_blocked_when_local_root_missing(tmp_path):
    result = R.run_research(
        "anything at all", sources=("local",), local_roots=(tmp_path / "nope",)
    )
    assert result.status == "blocked"
    assert result.source_errors
    assert result.findings == []


def test_unknown_source_is_reported_not_silently_ignored(tmp_path):
    write_doc(tmp_path / "doc.md", "The bridge is open.")
    result = R.run_research(
        "Is the bridge open?",
        sources=("local", "ftp"),
        local_roots=(tmp_path,),
    )
    assert any("unknown source" in err for err in result.source_errors)
    assert result.status == "complete"


def test_web_source_uses_fake_search_and_fetch(tmp_path):
    calls = {"fetch": []}

    def search(query):
        return [
            {"title": "Example Page", "url": "https://example.com/a"},
            {"title": "Not HTTP", "url": "ftp://example.com/x"},
        ]

    def fetcher(url, timeout):
        calls["fetch"].append(url)
        return "The bridge is open. Traffic is light."

    result = R.run_research(
        "Is the bridge open?",
        sources=("web",),
        web_source=R.WebSource(search=search, fetcher=fetcher),
    )
    assert result.status == "complete"
    assert calls["fetch"] == ["https://example.com/a"]  # ftp skipped, reported
    assert any("web-" in eid for f in result.findings for eid in f.evidence_ids)
    assert any("non-http" in err for err in result.source_errors)


def test_conflicting_numbers_are_flagged_and_cap_confidence(tmp_path):
    write_doc(tmp_path / "a.md", "Revenue was 100 million in 2024.")
    write_doc(tmp_path / "b.md", "Revenue was 200 million in 2024.")
    baseline = R.run_research(
        "What was revenue in 2024?", sources=("local",), local_roots=(tmp_path,)
    )
    ids = [doc.id for doc in baseline.sources]
    assert len(ids) == 2
    llm = ScriptedLLM(
        [json.dumps({"claims": [{"claim": "Revenue was 200 million in 2024.",
                                 "evidence_ids": ids}]})]
    )
    result = R.run_research(
        "What was revenue in 2024?",
        sources=("local",),
        local_roots=(tmp_path,),
        llm=llm,
    )
    assert result.conflicts
    assert result.conflicts[0].values == ["100 million", "200 million"]
    assert result.status == "partial"
    finding = result.findings[0]
    assert finding.status == "partial"
    assert "conflict" in finding.note
    assert finding.confidence <= 0.5


def test_llm_failure_falls_back_to_extractive_synthesis(tmp_path):
    write_doc(tmp_path / "doc.md", "The bridge is open. Traffic is light.")

    def boom(prompt):
        raise RuntimeError("model offline")

    result = R.run_research(
        "Is the bridge open?",
        sources=("local",),
        local_roots=(tmp_path,),
        llm=boom,
    )
    assert result.status == "complete"
    assert result.findings
    assert any("llm synthesis failed" in err for err in result.source_errors)
    assert all(f.evidence_ids for f in result.findings)


def test_empty_question_is_a_usage_error(tmp_path):
    with pytest.raises(ValueError):
        R.run_research("   ")


def test_markdown_reports_unverified_count(tmp_path):
    write_doc(tmp_path / "doc.md", "The bridge is open.")
    llm = ScriptedLLM(
        ['{"claims": [{"claim": "The moon is made of cheese.", "evidence_ids": ["local-0"]}]}']
    )
    result = R.run_research(
        "Is the bridge open?", sources=("local",), local_roots=(tmp_path,), llm=llm
    )
    rendered = result.render_markdown()
    assert "unsupported: 1" in rendered
    assert "- unsupported: 1" in rendered
    json.loads(json.dumps(result.to_dict()))  # result is JSON-serializable for --json


def test_markdown_ends_with_one_freshness_footer(tmp_path):
    """Row 2405: a report says when it was made (K4 freshness wiring); asking twice never doubles the footer."""
    write_doc(tmp_path / "doc.md", "The bridge is open.")
    result = R.run_research("Is the bridge open?", sources=("local",), local_roots=(tmp_path,))
    once = result.render_markdown()
    assert once.rstrip().splitlines()[-1].startswith("[Data as of ")
    assert once.count("[Data as of") == 1
    assert result.to_dict()  # the JSON form is untouched

def test_research_deep_tool_refuses_local_root_outside_configured_roots(tmp_path):
    from jarvis.tools import build_research_tools

    allowed = tmp_path / "docs"
    allowed.mkdir()
    (allowed / "a.md").write_text("The bridge is open.")
    outside = tmp_path / "secret"
    outside.mkdir()
    (outside / "b.md").write_text("The bridge password is hunter2.")
    tool = build_research_tools(local_roots=[allowed])[0]
    for hostile in (str(outside), "../secret", "/", "~"):
        assert tool.handler(question="bridge", local_root=hostile).startswith("error:")
    assert not tool.handler(question="bridge").startswith("error:")


def test_local_source_skips_symlink_escape(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (tmp_path / "outside.md").write_text("outside secret")
    (root / "link.md").symlink_to(tmp_path / "outside.md")
    (root / "ok.md").write_text("inside")
    from jarvis.research import LocalDocsSource

    docs = LocalDocsSource(root).fetch("q").docs
    assert [d.title for d in docs] == ["ok.md"] or all("outside" not in d.text for d in docs)
