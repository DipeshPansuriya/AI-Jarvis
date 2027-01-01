"""Tests for screen awareness: fixture OCR, permission failures, context/tools."""

import sys
from pathlib import Path
from subprocess import CompletedProcess

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis import screen as S  # noqa: E402


@pytest.fixture()
def fixture_image(tmp_path: Path) -> Path:
    pytest.importorskip("PIL")
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (900, 220), "white")
    draw = ImageDraw.Draw(image)
    try:
        from PIL import ImageFont

        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 34)
    except Exception:  # noqa: BLE001 - CI fonts
        font = ImageFont.load_default()
    draw.text((30, 60), "The bridge is open.", fill="black", font=font)
    draw.text((30, 120), "Traffic is light.", fill="black", font=font)
    path = tmp_path / "screen.png"
    image.save(path)
    return path


def test_ocr_fixture_image(fixture_image):
    text = S.ocr_image(fixture_image)
    assert "bridge" in text.lower()
    assert "traffic" in text.lower()


def test_answer_from_ocr_extracts_relevant_lines(fixture_image):
    ocr = S.ocr_image(fixture_image)
    answer = S.answer_from_ocr("Is the bridge open?", ocr, source="fixture")
    assert answer.method == "extractive"
    assert "bridge" in answer.answer.lower()
    assert answer.evidence
    assert answer.confidence > 0.2
    assert answer.source == "fixture"


def test_answer_from_ocr_no_match_still_returns_text(fixture_image):
    ocr = S.ocr_image(fixture_image)
    answer = S.answer_from_ocr("What is the battery percentage?", ocr)
    assert answer.method == "extractive"
    assert answer.confidence < 0.3
    assert "No line repeated" in answer.note or answer.answer


def test_answer_from_ocr_empty(fixture_image):
    answer = S.answer_from_ocr("anything", "")
    assert answer.method == "none"
    assert answer.confidence == 0.0
    assert "No text found" in answer.answer


def test_answer_from_ocr_llm_is_used(fixture_image):
    ocr = S.ocr_image(fixture_image)

    class LLM:
        def __call__(self, prompt):
            assert "bridge" in prompt.lower()
            return "Yes, the bridge is open."

    answer = S.answer_from_ocr("Is the bridge open?", ocr, LLM())
    assert answer.method == "llm"
    assert "bridge is open" in answer.answer.lower()
    assert answer.evidence


def test_permission_error_is_classified_with_fix(monkeypatch, fixture_image):
    def fake_run(cmd, timeout=30):
        return CompletedProcess(cmd, 1, stdout="", stderr="screencapture: not authorized")

    monkeypatch.setattr(S, "_run", fake_run)
    with pytest.raises(S.ScreenPermissionError) as excinfo:
        S.capture_screen(fixture_image.with_suffix(".out.png"))
    message = str(excinfo.value)
    assert "Screen Recording" in message
    assert "System Settings" in message


def test_capture_success_writes_image_and_parses_region(monkeypatch, fixture_image):
    calls = []

    def fake_run(cmd, timeout=30):
        calls.append(cmd)
        Path(cmd[-1]).write_bytes(fixture_image.read_bytes())
        return CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(S, "_run", fake_run)
    out = fixture_image.with_name("capture.png")
    capture = S.capture_screen(out, region="10,20,300,120")
    assert capture.path == out
    assert capture.region == "10,20,300,120"
    assert capture.width > 0 and capture.height > 0
    assert "-R" in calls[0] and "10,20,300,120" in calls[0]


def test_invalid_region_rejected_without_capture(monkeypatch):
    calls = []

    def fake_run(cmd, timeout=30):
        calls.append(cmd)
        return CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(S, "_run", fake_run)
    with pytest.raises(ValueError):
        S.capture_screen("/tmp/x.png", region="10,20,0")
    assert calls == []


def test_screen_context_returns_relevant_lines(monkeypatch, fixture_image):
    ocr = S.ocr_image(fixture_image)
    capture = S.ScreenCapture(path=fixture_image, width=900, height=220)
    monkeypatch.setattr(
        S, "capture_ocr", lambda **kwargs: S.ScreenText(capture=capture, ocr=ocr, chars=len(ocr))
    )
    context = S.screen_context("Is the bridge open?")
    assert "Screen OCR" in context
    assert "bridge" in context.lower()


def test_tools_read_fixture_and_answer(monkeypatch, fixture_image):
    tools = {tool.name: tool for tool in S.build_screen_tools(allowed_dir=fixture_image.parent)}
    ocr = tools["screen_ocr"].handler(path=str(fixture_image))
    assert "bridge" in ocr.lower()
    qa = tools["screen_qa"].handler(question="Is the bridge open?", path=str(fixture_image))
    assert "Q: Is the bridge open?" in qa
    assert "bridge is open" in qa.lower()
    assert "method:" in qa


def test_permission_hint_mentions_settings():
    assert "Screen & System Audio Recording" in S.permission_hint()


def test_capture_requires_macos(monkeypatch, fixture_image):
    monkeypatch.setattr(S.platform, "system", lambda: "Linux")
    with pytest.raises(S.ScreenError) as excinfo:
        S.capture_screen(fixture_image)
    assert "macOS" in str(excinfo.value)


def test_screen_tools_refuse_paths_outside_allowed_dir(tmp_path, fixture_image):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    tools = {t.name: t for t in S.build_screen_tools(allowed_dir=allowed)}
    for hostile in (str(fixture_image), "../screen.png", "/etc/hosts", "~/.zshrc"):
        assert tools["screen_ocr"].handler(path=hostile).startswith("error:")
        assert tools["screen_qa"].handler(question="x", path=hostile).startswith("error:")


def test_screen_capture_tool_has_no_path_param_and_cleans_up(monkeypatch, tmp_path, fixture_image):
    tools = {t.name: t for t in S.build_screen_tools()}
    assert "path" not in tools["screen_capture"].parameters["properties"]
    shot = tmp_path / "shot.png"
    shot.write_bytes(fixture_image.read_bytes())
    monkeypatch.setattr(S, "capture_screen", lambda out, region=None: S.ScreenCapture(path=shot, width=1, height=1))
    monkeypatch.setattr(S, "ocr_image", lambda p, lang="eng": "api_key = sk-abcdefghijklmnop1234")
    out = tools["screen_capture"].handler()
    assert "sk-abcdef" not in out
    assert not shot.exists()


def test_default_capture_goes_to_private_dir(monkeypatch):
    seen = {}

    def fake_run(cmd, timeout=30.0):
        seen["out"] = Path(cmd[-1])
        seen["out"].write_bytes(b"x")
        return CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(S.shutil, "which", lambda n: "/usr/sbin/screencapture")
    monkeypatch.setattr(S.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(S, "_run", fake_run)
    monkeypatch.setattr(S, "_image_size", lambda p: (1, 1))
    cap = S.capture_screen()
    assert cap.path.parent == S.screen_dir()
    assert (S.screen_dir().stat().st_mode & 0o777) == 0o700


def test_r17_capture_ocr_removes_its_temp_screenshot_when_ocr_raises(monkeypatch, tmp_path):
    shot = tmp_path / "jarvis-screen-x.png"
    shot.write_bytes(b"png")
    monkeypatch.setattr(S, "capture_screen", lambda out_path=None, **kw: S.ScreenCapture(path=shot, width=1, height=1, region=None))

    def boom(path, lang="eng"):
        raise S.ScreenError("ocr exploded")

    monkeypatch.setattr(S, "ocr_image", boom)
    with pytest.raises(S.ScreenError):
        S.capture_ocr()
    assert not shot.exists()


def test_r17_caller_chosen_path_is_kept_when_ocr_raises(monkeypatch, tmp_path):
    shot = tmp_path / "mine.png"
    shot.write_bytes(b"png")
    monkeypatch.setattr(S, "capture_screen", lambda out_path=None, **kw: S.ScreenCapture(path=shot, width=1, height=1, region=None))
    monkeypatch.setattr(S, "ocr_image", lambda *a, **k: (_ for _ in ()).throw(S.ScreenError("x")))
    with pytest.raises(S.ScreenError):
        S.capture_ocr(out_path=shot)
    assert shot.exists()
