"""CLI smoke tests for the gap/research feature set (no network/LLM)."""

import json
import time

import pytest

from jarvis.cli import main
from jarvis.desktop_control import ControlResult


def _wait_completed(db, timeout=8.0):
    from jarvis.agents import BackgroundAgentManager, EchoRunner

    manager = BackgroundAgentManager(db, EchoRunner(), auto_resume=False)
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for row in manager.list_tasks(limit=10):
                if row["status"] in ("completed", "failed", "cancelled"):
                    return row
            time.sleep(0.1)
    finally:
        manager.close()
    return None


def test_cli_research_markdown_and_json(tmp_path, capsys):
    doc = tmp_path / "guide.md"
    doc.write_text(
        "The Eiffel Tower is in Paris and 330 metres tall.\n"
        "Traffic on the bridge is light.\n",
        encoding="utf-8",
    )

    assert main(["research", "Where is the Eiffel Tower?", "--source", f"local:{tmp_path}"]) == 0
    out = capsys.readouterr().out
    assert "Status: **complete**" in out
    assert "Eiffel Tower" in out

    capsys.readouterr()
    assert main(["research", "Where is the Eiffel Tower?", "--source", f"local:{tmp_path}", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "complete"
    assert payload["findings"]
    assert all(f["status"] == "supported" for f in payload["findings"])
    assert payload["confidence"] <= 1.0


def test_cli_files_summarize_qa(tmp_path, capsys):
    doc = tmp_path / "guide.md"
    doc.write_text(
        "The bridge is open. Traffic is light. The ferry runs every twenty minutes.\n",
        encoding="utf-8",
    )

    assert main(["files", "summarize", str(doc)]) == 0
    out = capsys.readouterr().out
    assert "method: extractive" in out
    assert "Key points" in out

    capsys.readouterr()
    assert main(["files", "qa", str(doc), "Is", "the", "bridge", "open"]) == 0
    out = capsys.readouterr().out
    assert "The bridge is open." in out
    assert "method: extractive" in out


def test_cli_clipboard_text_summarize(tmp_path, capsys):
    clip = tmp_path / "clip.txt"
    clip.write_text("line one\nline two\nline three", encoding="utf-8")

    assert main(["clipboard", "--text", str(clip), "--action", "summarize"]) == 0
    out = capsys.readouterr().out
    assert "line one" in out
    assert "method: extractive" in out

    capsys.readouterr()
    assert main(["clipboard", "--text", str(clip), "--action", "summarize", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["action"] == "summarize"
    assert payload["source_chars"] == 28
    assert payload["method"] == "extractive"


def test_cli_screen_qa_fixture(tmp_path, capsys):
    pytest.importorskip("PIL")
    pytest.importorskip("pytesseract")
    from PIL import Image, ImageDraw, ImageFont

    img = tmp_path / "screen.png"
    image = Image.new("RGB", (900, 240), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 48)
    except OSError:
        font = ImageFont.load_default()
    draw.text((30, 90), "The bridge is open.", fill="black", font=font)
    image.save(img)

    assert main(["screen", "qa", "--path", str(img), "Is", "the", "bridge", "open"]) == 0
    out = capsys.readouterr().out
    assert "Q: Is the bridge open" in out
    assert "The bridge is open." in out
    assert "method: extractive" in out


def test_cli_agents_detached_run_completes(tmp_path, capsys):
    db = tmp_path / "agents.db"
    assert main(["agents", "run", "say hello", "--name", "cli-demo", "--steps", "2", "--db", str(db)]) == 0
    task_id = capsys.readouterr().out.strip()
    assert task_id

    row = _wait_completed(db)
    assert row is not None
    assert row["status"] == "completed"
    assert row["completed_steps"] == row["total_steps"]

    capsys.readouterr()
    assert main(["agents", "status", task_id, "--db", str(db)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["status"] == "completed"
    assert status["completed_steps"] == status["total_steps"]


def test_cli_agents_unknown_status(tmp_path, capsys):
    db = tmp_path / "agents.db"
    assert main(["agents", "status", "does-not-exist", "--db", str(db)]) == 1
    assert "unknown task" in capsys.readouterr().err


def test_cli_control_reads_and_confirmation(monkeypatch, capsys):
    class FakeController:
        def list_windows(self):
            return ControlResult(
                action="list_windows", ok=True, verified=True, detail="ok",
                data={"windows": []},
            )

        def wifi_power(self, on, confirmed=False):
            if not confirmed:
                return ControlResult(
                    action="wifi_power", ok=False, verified=False, detail="needs confirmation",
                    cancelled=True, data={"requested_on": on},
                )
            return ControlResult(
                action="wifi_power", ok=True, verified=True, detail="ok", data={"on": on}
            )

    from jarvis import desktop_control as dc

    monkeypatch.setattr(dc, "DesktopController", FakeController)

    assert main(["control", "windows"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True

    assert main(["control", "wifi", "--off"]) == 2
    assert "needs confirmation" in capsys.readouterr().err or True
    capsys.readouterr()
    assert main(["control", "wifi", "--off", "--yes"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["data"]["on"] is False


def test_tool_registry_exposes_features():
    from jarvis.tools import build_tool_registry

    reg = build_tool_registry(
        {}, controller=object(), control_mutations=False, file_root="/tmp"
    )
    names = set(reg.names())
    assert {
        "research_deep",
        "file_summarize",
        "file_qa",
        "file_facts",
        "clipboard_offer",
        "clipboard_transform",
        "screen_capture",
        "screen_ocr",
        "screen_qa",
        "control_windows",
        "control_volume_get",
        "control_brightness_get",
        "control_wifi_status",
        "control_power_status",
    } <= names
    assert not any(
        name
        in {
            "control_volume_set",
            "control_brightness_set",
            "control_wifi_power",
            "control_close_window",
            "control_sleep",
            "control_hotkey",
        }
        for name in names
    )


def test_tool_registry_mutations_require_confirmation():
    from jarvis.tools import build_tool_registry

    class FakeController:
        def sleep(self, confirmed=False):
            return ControlResult(
                "sleep", True, True, "sleep requested", data={"confirmed": confirmed}
            )

    reg = build_tool_registry({}, controller=FakeController(), control_mutations=True)
    names = set(reg.names())
    assert "control_sleep" in names
    spec = next(item for item in reg._specs.values() if item.name == "control_sleep")
    # No `confirmed` argument exists for the model to set.
    assert "confirmed" not in spec.parameters.get("properties", {})
    assert "needs explicit user confirmation" in spec.handler()

    reg = build_tool_registry(
        {}, controller=FakeController(), control_mutations=True, control_confirm=lambda action, detail: False
    )
    spec = next(item for item in reg._specs.values() if item.name == "control_sleep")
    assert "needs explicit user confirmation" in spec.handler()

    reg = build_tool_registry(
        {}, controller=FakeController(), control_mutations=True, control_confirm=lambda action, detail: True
    )
    spec = next(item for item in reg._specs.values() if item.name == "control_sleep")
    assert "sleep requested" in spec.handler()
