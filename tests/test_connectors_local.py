"""Apple Notes, Apple Music (osascript, faked) and Obsidian (tmp vault)."""

import os
import subprocess
from types import SimpleNamespace

import pytest

from jarvis.connectors.apple_music import MusicConnector
from jarvis.connectors.apple_notes import NotesConnector
from jarvis.connectors.common import ConnectorError, PermissionGate
from jarvis.connectors.obsidian import ObsidianConnector

RS, US = "\x1e", "\x1f"


class FakeRun:
    def __init__(self, code=0, out="", err="", exc=None):
        self.code, self.out, self.err, self.exc = code, out, err, exc
        self.calls = []

    def __call__(self, argv, **kw):
        self.calls.append(argv)
        if self.exc:
            raise self.exc
        return SimpleNamespace(returncode=self.code, stdout=self.out, stderr=self.err)


# ---- notes ----

def test_notes_search_parses_marks_and_scrubs():
    run = FakeRun(out=f"Shopping{US}milk eggs{RS}Wifi{US}password: hunter2hunter2{RS}")
    out = NotesConnector(runner=run).search("shop", limit=5)
    assert out.startswith("[UNTRUSTED DATA")
    assert "Shopping" in out and "milk eggs" in out
    assert "hunter2hunter2" not in out
    argv = run.calls[0]
    assert argv[0] == "osascript" and "shop" in argv  # query goes in argv, never spliced into the script
    assert all("shop" not in a for a in argv[:-3] if a != "shop")  # not inside script text


def test_notes_script_is_read_only():
    run = FakeRun(out="")
    NotesConnector(runner=run).search("")
    script = " ".join(run.calls[0]).lower()
    for verb in ("delete", "make new", "set body", "set name", "move ", "show "):
        assert verb not in script


def test_notes_permission_denied_returns_status_and_never_loops():
    run = FakeRun(code=1, err="execution error: Not authorized to send Apple events to Notes. (-1743)")
    notes = NotesConnector(runner=run)
    first = notes.search("x")
    assert "Automation" in first
    for _ in range(5):
        assert "Automation" in notes.search("x")
    assert len(run.calls) == 1  # one attempt, then the gate holds


def test_notes_timeout_is_a_plain_error_not_a_permission_lock():
    # round-2 F10: a slow scan must not lock Notes for 10 minutes with a wrong "permission missing" text
    run = FakeRun(exc=subprocess.TimeoutExpired("osascript", 15))
    notes = NotesConnector(runner=run)
    with pytest.raises(ConnectorError, match="did not answer"):
        notes.search("x")
    assert notes.gate.allowed()


def test_notes_other_error_not_gated():
    run = FakeRun(code=1, err="some other failure")
    notes = NotesConnector(runner=run)
    with pytest.raises(ConnectorError):
        notes.search("x")
    with pytest.raises(ConnectorError):
        notes.search("x")
    assert len(run.calls) == 2


def test_notes_limit_clamped():
    run = FakeRun(out="")
    NotesConnector(runner=run, max_results=3).search("", limit=999)
    assert run.calls[0][-4:][1] == "3"


# ---- music ----

def test_music_now_playing():
    run = FakeRun(out=f"playing{US}Song{US}Artist{US}Album")
    out = MusicConnector(runner=run).now_playing()
    assert "Song" in out and "Artist" in out and out.startswith("[UNTRUSTED DATA")


def test_music_not_running_and_never_launches():
    run = FakeRun(out="not running")
    assert "not running" in MusicConnector(runner=run).now_playing().lower()
    assert 'is running' in " ".join(run.calls[0])  # guard before `tell application "Music"`


def test_music_permission_gate():
    run = FakeRun(code=1, err="Not authorized (-1743)")
    m = MusicConnector(runner=run)
    assert "Automation" in m.now_playing()
    m.now_playing()
    assert len(run.calls) == 1


def test_gate_shared_object_injectable():
    gate = PermissionGate("Music", clock=lambda: 0.0)
    gate.deny("x")
    run = FakeRun(out="")
    assert "Automation" in MusicConnector(runner=run, gate=gate).now_playing()
    assert run.calls == []


# ---- obsidian ----

@pytest.fixture
def vault(tmp_path):
    v = tmp_path / "vault"
    (v / "daily").mkdir(parents=True)
    (v / ".obsidian").mkdir()
    (v / ".obsidian" / "secret.md").write_text("hidden config")
    (v / "daily" / "2026-12-15.md").write_text("# Plan\nBuy milk and call the dentist.\n")
    (v / "ideas.md").write_text("# Ideas\nBuild a robot. api_key=abcdef123456789\n")
    (v / "image.png").write_bytes(b"\x89PNG")
    (v / "notes.txt").write_text("not markdown milk")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "leak.md").write_text("TOP SECRET milk")
    os.symlink(outside / "leak.md", v / "link.md")
    os.symlink(outside, v / "linkdir")
    return v


def test_obsidian_search_markdown_only_and_confined(vault):
    out = ObsidianConnector(vault).search("milk")
    assert out.startswith("[UNTRUSTED DATA")
    assert "2026-12-15" in out and "dentist" in out
    assert "TOP SECRET" not in out and "notes.txt" not in out and "hidden config" not in out


def test_obsidian_scrubs_secrets(vault):
    out = ObsidianConnector(vault).search("robot")
    assert "abcdef123456789" not in out and "robot" in out


def test_obsidian_read_confinement(vault):
    c = ObsidianConnector(vault)
    assert "dentist" in c.read("daily/2026-12-15.md")
    for bad in ("../outside/leak.md", "/etc/passwd", "link.md", "linkdir/leak.md", ".obsidian/secret.md", "image.png", "daily/../../outside/leak.md"):
        with pytest.raises(ConnectorError):
            c.read(bad)


def test_obsidian_caps(vault):
    for i in range(30):
        (vault / f"n{i}.md").write_text("milk " * 5)
    out = ObsidianConnector(vault, max_files=10).search("milk", limit=50)
    assert out.count("\n- ") <= 10
    (vault / "huge.md").write_text("milk " + "x" * 500_000)
    c = ObsidianConnector(vault, max_file_bytes=1000)
    assert "x" * 2000 not in c.read("huge.md")
    assert len(c.read("huge.md")) < 1500


def test_obsidian_missing_vault_is_clear_error(tmp_path):
    with pytest.raises(ConnectorError, match="vault"):
        ObsidianConnector(tmp_path / "nope").search("x")
    with pytest.raises(ConnectorError, match="vault"):
        ObsidianConnector("").search("x")


def test_obsidian_empty_query_lists_recent(vault):
    out = ObsidianConnector(vault).search("")
    assert "ideas.md" in out and "TOP SECRET" not in out
