"""Tests for file intelligence: reading, chunking, summary, facts, Q&A, tools."""

import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis import file_intelligence as fi  # noqa: E402


def make_pdf(path: Path, pages: list[str]) -> Path:
    """Build a simple multi-page PDF with Helvetica text (no dependencies)."""
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [" + b" ".join(f"{3 + i * 2} 0 R".encode() for i in range(len(pages))) +
        b"] /Count " + str(len(pages)).encode() + b" >>",
    ]
    content_streams: list[bytes] = []
    for index, text in enumerate(pages):
        page_object = 3 + index * 2
        stream_object = page_object + 1
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 7 0 R >> >> /Contents {stream_object} 0 R >>".encode()
        )
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 14 Tf 72 700 Td ({safe}) Tj ET".encode()
        content_streams.append(stream)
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


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_read_txt_md_and_pdf_pages(tmp_path):
    md = write(tmp_path / "note.md", "# Title\n\nThe bridge is open.\n")
    doc = fi.read_document(md)
    assert doc.kind == "md"
    assert doc.page_count == 1
    assert "bridge is open" in doc.text
    assert len(doc.sha256) == 64

    pdf = make_pdf(tmp_path / "two.pdf", ["Page one says alpha.", "Page two says beta."])
    pdf_doc = fi.read_document(pdf)
    assert pdf_doc.kind == "pdf"
    assert pdf_doc.page_count == 2
    assert "Page one says alpha" in pdf_doc.text
    assert "Page two says beta" in pdf_doc.text
    assert "[page 1]" in pdf_doc.text and "[page 2]" in pdf_doc.text


def test_read_docx(tmp_path):
    path = tmp_path / "note.docx"
    xml = "<?xml version='1.0'?><w:document xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'><w:body><w:p><w:r><w:t>Docx text here</w:t></w:r></w:p></w:body></w:document>"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", xml)
    doc = fi.read_document(path)
    assert doc.kind == "docx"
    assert "Docx text here" in doc.text


def test_unsupported_and_missing_files_raise(tmp_path):
    csv = write(tmp_path / "data.csv", "a,b\n1,2\n")
    try:
        fi.read_document(csv)
    except fi.DocumentError as exc:
        assert "unsupported" in str(exc)
    else:
        raise AssertionError("csv should be unsupported")
    try:
        fi.read_document(tmp_path / "missing.txt")
    except fi.DocumentError as exc:
        assert "no such file" in str(exc)
    else:
        raise AssertionError("missing file should raise")


def test_chunking_is_aligned_and_stable():
    text = ". ".join(f"Sentence number {index} has some content in it." for index in range(1, 60)) + "."
    chunks = fi.chunk_text(text, size_chars=400, overlap_chars=80, prefix="p")
    assert len(chunks) > 1
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.text.strip() for chunk in chunks)
    assert chunks[0].text.startswith("Sentence number 1")
    # Re-chunking the same text is deterministic.
    again = fi.chunk_text(text, size_chars=400, overlap_chars=80, prefix="p")
    assert [chunk.text for chunk in chunks] == [chunk.text for chunk in again]


def test_extractive_summary_has_key_points(tmp_path):
    doc = fi.read_document(
        write(
            tmp_path / "long.md",
            "The bridge is open. "
            "Traffic is light this morning. "
            "The ferry runs every twenty minutes. "
            "The weather is cloudy. "
            "The café serves coffee. "
            "The road is closed for repairs. "
            "A bus leaves at noon. "
            "The tunnel is under maintenance.",
        )
    )
    summary = fi.extractive_summary(doc.text, max_sentences=3, max_points=3)
    assert summary.method == "extractive"
    assert summary.text
    assert len(summary.key_points) <= 3
    assert any("bridge" in point.lower() for point in summary.key_points)


def test_llm_summary_is_used_with_extractive_fallback(tmp_path):
    doc = fi.read_document(write(tmp_path / "a.md", "Alpha sentence. " * 40))

    class LLM:
        def __call__(self, prompt):
            assert "Alpha sentence" in prompt
            return "A short summary.\nKEY POINTS\n- point one\n- point two"

    summary = fi.summarize_document(doc, LLM(), max_sentences=3)
    assert summary.method == "llm"
    assert summary.text.startswith("A short summary")
    assert summary.key_points == ["point one", "point two"]

    def boom(prompt):
        raise RuntimeError("model down")

    fallback = fi.summarize_document(doc, boom)
    assert fallback.method == "extractive"
    assert fallback.text


def test_extract_finds_numbers_dates_and_definitions(tmp_path):
    doc = fi.read_document(
        write(
            tmp_path / "facts.md",
            "The bridge is open. "
            "Revenue was 100 million in 2024. "
            "The Eiffel Tower is in Paris. "
            "The ferry runs every twenty minutes.",
        )
    )
    facts = fi.extract_facts(doc, limit=10)
    reasons = {fact.reason for fact in facts}
    assert "number" in reasons
    assert any("100 million" in fact.text for fact in facts)
    assert any("Eiffel Tower is in Paris" in fact.text for fact in facts)


def test_answer_question_extractive_with_evidence(tmp_path):
    doc = fi.read_document(
        write(
            tmp_path / "guide.md",
            "The bridge is open and traffic is light. "
            "The ferry runs every twenty minutes from the east dock. "
            "The café serves coffee until noon. "
            "The tunnel is closed for repairs.",
        )
    )
    answer = fi.answer_question(doc, "Is the bridge open?")
    assert answer.method == "extractive"
    assert "bridge is open" in answer.answer.lower()
    assert answer.evidence
    assert answer.confidence > 0
    assert all(item.chunk_id.endswith(tuple(f"chunk{i}" for i in range(100))) for item in answer.evidence)


def test_answer_question_llm_validates_citations(tmp_path):
    doc = fi.read_document(
        write(
            tmp_path / "guide.md",
            "The bridge is open and traffic is light. "
            "The ferry runs every twenty minutes from the east dock.",
        )
    )
    chunks = fi.chunk_document(doc)
    valid_id = chunks[0].id

    class GoodLLM:
        def __call__(self, prompt):
            return json.dumps(
                {"answer": "The bridge is open and traffic is light.",
                 "evidence_ids": [valid_id]}
            )

    answer = fi.answer_question(doc, "Is the bridge open?", GoodLLM())
    assert answer.method == "llm"
    assert answer.evidence and all(e.chunk_id == valid_id for e in answer.evidence)
    assert answer.confidence > 0

    class UnsupportedLLM:
        def __call__(self, prompt):
            return json.dumps(
                {"answer": "The moon is made of cheese.",
                 "evidence_ids": [valid_id]}
            )

    fallback = fi.answer_question(doc, "Is the bridge open?", UnsupportedLLM())
    assert fallback.method == "extractive"
    assert "bridge is open" in fallback.answer.lower()


def test_answer_question_bad_llm_json_falls_back(tmp_path):
    doc = fi.read_document(write(tmp_path / "a.md", "The bridge is open. " * 30))

    class BadLLM:
        def __call__(self, prompt):
            return "not json"

    answer = fi.answer_question(doc, "Is the bridge open?", BadLLM())
    assert answer.method == "extractive"
    assert answer.answer


def test_answer_questions_batch(tmp_path):
    doc = fi.read_document(write(tmp_path / "a.md", "The bridge is open. The ferry runs often."))
    answers = fi.answer_questions(doc, ["Is the bridge open?", "Is the moon made of cheese?"])
    assert len(answers) == 2
    assert all(a.answer for a in answers)


def test_tools_are_sandboxed_when_root_given(tmp_path):
    doc = write(tmp_path / "doc.md", "The bridge is open. The ferry runs often.")
    outside = write(tmp_path.parent / "outside.md", "Secret outside text.")
    tools = {tool.name: tool for tool in fi.build_file_intelligence_tools(root=tmp_path)}
    summary = tools["file_summarize"].handler(path=str(doc))
    assert "bridge is open" in summary
    qa = tools["file_qa"].handler(path=str(doc), question="Is the bridge open?")
    assert "bridge is open" in qa.lower()
    facts = tools["file_facts"].handler(path=str(doc))
    assert "[definition]" in facts or "[number]" in facts or "[date]" in facts
    escaped = tools["file_summarize"].handler(path=str(outside))
    assert escaped.startswith("error:")
    assert "escapes" in escaped


def test_tool_without_root_allows_explicit_path(tmp_path):
    doc = write(tmp_path / "doc.md", "The bridge is open.")
    tools = {tool.name: tool for tool in fi.build_file_intelligence_tools()}
    assert "bridge is open" in tools["file_summarize"].handler(path=str(doc))


def test_cli_summarize_and_qa(tmp_path, capsys):
    from jarvis.cli import main

    doc = write(tmp_path / "cli.md", "The bridge is open. Traffic is light. " * 20)
    assert main(["files", "summarize", str(doc)]) == 0
    out = capsys.readouterr().out
    assert "method: extractive" in out
    assert "bridge is open" in out

    assert main(["files", "qa", str(doc), "Is the bridge open?"]) == 0
    out = capsys.readouterr().out
    assert "Q: Is the bridge open?" in out
    assert "A:" in out

def test_read_document_caps_text_read_and_hashes_whole_file(tmp_path):
    import hashlib

    from jarvis.file_intelligence import read_document

    big = tmp_path / "big.txt"
    payload = ("word " * 100_000).encode()
    big.write_bytes(payload)
    doc = read_document(big, max_chars=1000)
    assert doc.char_count == 1000
    assert doc.sha256 == hashlib.sha256(payload).hexdigest()


def test_docx_zip_bomb_is_refused(tmp_path):
    import zipfile

    import pytest

    from jarvis.file_intelligence import DocumentError, MAX_DOCX_XML_BYTES, read_document

    path = tmp_path / "bomb.docx"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b"a" * (MAX_DOCX_XML_BYTES + 10))
    with pytest.raises(DocumentError):
        read_document(path)
