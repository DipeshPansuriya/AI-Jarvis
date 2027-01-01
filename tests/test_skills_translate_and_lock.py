"""P3-12 (B-18): Claude-Code tool-name translation, and the state-file flock.

No network and no third-party fetch: everything is built in ``tmp_path``.
The concurrency tests spawn real processes because ``flock`` is per open file
description, so threads in one process would not prove anything.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from pathlib import Path

import pytest

from jarvis import skills
from jarvis.skills import (
    SkillCatalog,
    SkillError,
    TOOL_TRANSLATIONS,
    collect_skills,
    disable_skill,
    enable_skill,
    import_source,
    install_skills,
    state_lock,
    state_transaction,
    translate_tool_names,
    unmapped_tool_names,
)


def write_skill(root: Path, name: str, body: str = "Do the thing.\n") -> Path:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: demo skill for {name}\n---\n{body}"
    )
    return directory


def trusted(*roots) -> dict:
    return {"skills": {"trusted_dirs": [str(r) for r in roots]}}


# ---------------------------------------------------------------------------
# translation table
# ---------------------------------------------------------------------------


def test_every_translation_is_a_real_tool_or_says_why_not():
    from jarvis.tools import build_tool_registry

    known = set(build_tool_registry({}, skills=SkillCatalog.load([])).names())
    assert {"file_read", "file_write", "file_list"} <= known
    for name, translation in TOOL_TRANSLATIONS.items():
        assert name and name == name.strip(), name
        if translation.jarvis:
            assert translation.jarvis in known, f"{name} -> unknown tool {translation.jarvis!r}"
        else:
            assert translation.note, f"{name} has no equivalent but no note explaining that"


def test_known_claude_tools_are_all_in_the_table():
    # The names Claude Code documents; a new one must be added deliberately.
    documented = {
        "Bash", "BashOutput", "Edit", "Glob", "Grep", "KillShell", "LS",
        "MultiEdit", "NotebookEdit", "NotebookRead", "Read", "Task",
        "TodoWrite", "WebFetch", "WebSearch", "Write",
    }
    assert documented <= set(TOOL_TRANSLATIONS)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Use the Read tool on it.", "Use the file_read tool on it."),
        ("Call `Read` first.", "Call `file_read` first."),
        ("Read(path) returns the text.", "file_read(path) returns the text."),
        ("`Edit` and `MultiEdit` both work.", "`file_write` and `file_write` both work."),
        ("Use the LS tool, or the Glob tool.", "Use the file_list tool, or the file_list tool."),
    ],
)
def test_tool_shaped_mentions_are_translated(text, expected):
    assert translate_tool_names(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Read the file, write it back, then grep the log.",
        "A reader reads; a writer writes.",
        "`Reading` and `Editing` are not tool names.",
        "Use `file_read` to read it.",
        "The Router and the Reader are unrelated words.",
        "",
    ],
)
def test_prose_and_unrelated_words_are_untouched(text):
    assert translate_tool_names(text) == text


def test_translation_is_idempotent():
    text = "Use the Read tool, then `Bash`, then the Write tool."
    once = translate_tool_names(text)
    assert once == "Use the file_read tool, then `Bash`, then the file_write tool."
    assert translate_tool_names(once) == once


def test_unmapped_tools_are_reported_in_order_without_duplicates():
    text = "Use `Task`, then `Read`, then `WebFetch` and `Task` again: the Bash tool too."
    assert unmapped_tool_names(text) == ("Task", "WebFetch", "Bash")


def test_unmapped_tools_ignore_plain_prose():
    assert unmapped_tool_names("Start the task, then fetch the page.") == ()


def test_catalog_instructions_translate_and_report_missing_tools(tmp_path: Path):
    root = tmp_path / "skills"
    write_skill(
        root,
        "claude-demo",
        "Use the Read tool to open the file, then the Bash tool to run the tests.\n",
    )
    catalog = SkillCatalog.load([root], config=trusted(root))
    text = catalog.instructions("claude-demo")
    assert "Use the file_read tool to open the file" in text
    assert "Jarvis has no tool for: Bash (Jarvis runs no shell commands)" in text
    assert "never claim it ran" in text
    # The skill body on disk is unchanged: translation is for the agent only.
    assert "the Read tool" in (root / "claude-demo" / "SKILL.md").read_text()
    assert (root / "claude-demo" / "SKILL.md").read_text() == (
        "---\nname: claude-demo\ndescription: demo skill for claude-demo\n---\n"
        "Use the Read tool to open the file, then the Bash tool to run the tests.\n"
    )


def test_instructions_without_claude_names_get_no_note(tmp_path: Path):
    root = tmp_path / "skills"
    write_skill(root, "plain", "Read the file and summarise it.\n")
    text = SkillCatalog.load([root], config=trusted(root)).instructions("plain")
    assert "Claude Code" not in text


# ---------------------------------------------------------------------------
# state-file lock
# ---------------------------------------------------------------------------


def _hold_lock(root: str, held, release) -> None:
    from jarvis.skills import state_lock

    with state_lock(root):
        held.set()
        release.wait(30)


def _disable_worker(root: str, names: list[str], barrier) -> None:
    from jarvis import skills

    barrier.wait(30)
    for name in names:
        skills.disable_skill(root, name)


def test_state_lock_excludes_another_process(tmp_path: Path):
    if skills.fcntl is None:  # pragma: no cover - Windows
        pytest.skip("flock is POSIX only")
    root = tmp_path / "skills"
    root.mkdir()
    ctx = multiprocessing.get_context("spawn")
    held, release = ctx.Event(), ctx.Event()
    holder = ctx.Process(target=_hold_lock, args=(str(root), held, release))
    holder.start()
    try:
        assert held.wait(30), "the holder never took the lock"
        started = time.monotonic()
        with pytest.raises(SkillError, match="locked by another Jarvis process"):
            with state_lock(root, timeout_s=0.2):
                pass
        assert time.monotonic() - started >= 0.1, "it gave up without waiting"
        release.set()
        holder.join(30)
        assert holder.exitcode == 0
        # Once released the lock is free again, without deleting the lock file.
        with state_lock(root, timeout_s=1.0):
            pass
    finally:
        release.set()
        holder.join(5)
        if holder.is_alive():  # pragma: no cover - a hung child must not wedge pytest
            holder.terminate()


def test_two_writers_keep_every_entry(tmp_path: Path):
    """Four processes each disable their own skills: no entry may be lost.

    Each writer's names are unique and written once, so an unsynchronised
    read-modify-write would drop them for good (measured on this pattern: only
    20-21 of the 48 entries survive without the lock).
    """
    if skills.fcntl is None:  # pragma: no cover - Windows
        pytest.skip("flock is POSIX only")
    root = tmp_path / "skills"
    per_worker = 12
    groups = [[f"p{p}-{i:02d}" for i in range(per_worker)] for p in range(4)]
    for group in groups:
        for name in group:
            write_skill(root, name)
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(len(groups))
    workers = [
        ctx.Process(target=_disable_worker, args=(str(root), group, barrier))
        for group in groups
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(120)
        assert worker.exitcode == 0, f"writer failed with exit code {worker.exitcode}"

    state_path = root / skills.STATE_FILENAME
    data = json.loads(state_path.read_text())
    assert data["version"] == 1
    expected = {name for group in groups for name in group}
    assert set(data["skills"]) == expected, "a writer lost another writer's entry"
    for name in expected:
        assert data["skills"][name]["enabled"] is False

    # The lock file itself is not a skill and never becomes part of the catalog.
    assert skills.STATE_LOCK_FILENAME.startswith(".")
    assert {s.name for s in collect_skills(root)} == expected


def test_writer_paths_all_go_through_the_lock(tmp_path: Path, monkeypatch):
    """A future direct read-modify-write would show up here, not in a rare flake."""
    root = tmp_path / "skills"
    write_skill(root, "demo")
    entered: list[str] = []
    real_lock = skills.state_lock

    def counting_lock(path, **kwargs):
        entered.append(str(path))
        return real_lock(path, **kwargs)

    monkeypatch.setattr(skills, "state_lock", counting_lock)
    disable_skill(root, "demo")
    enable_skill(root, "demo")
    assert entered, "enable/disable did not take the state lock"
    entered.clear()

    source = tmp_path / "source"
    write_skill(source, "other")
    install_skills(source, root)
    assert entered, "install did not take the state lock"
    assert {s.name for s in collect_skills(root)} >= {"demo", "other"}
    # And the catalog sees the installed copy as trusted and enabled.
    catalog = SkillCatalog.load([root])
    assert catalog.status("other") == "enabled"

    entered.clear()
    third_party = tmp_path / "third-party"
    write_skill(third_party, "other", "Downloaded text, not the same as the local copy.\n")
    report = import_source(third_party, root, conflict="overwrite")
    assert entered, "import did not take the state lock"
    assert [item.status for item in report.items] == ["imported"]
    # Imported third-party text lands disabled, whatever the source was.
    assert SkillCatalog.load([root]).status("other") == "disabled"


def test_transaction_blocks_a_second_writer_while_open(tmp_path: Path):
    if skills.fcntl is None:  # pragma: no cover - Windows
        pytest.skip("flock is POSIX only")
    root = tmp_path / "skills"
    root.mkdir()
    with state_transaction(root) as entries:
        entries["a"] = {"enabled": True}
        with pytest.raises(SkillError):
            with state_transaction(root, timeout_s=0.05):
                pass


def test_state_transaction_writes_nothing_when_the_block_raises(tmp_path: Path):
    root = tmp_path / "skills"
    root.mkdir()
    with state_transaction(root) as entries:
        entries["x"] = {"enabled": True}
    with pytest.raises(RuntimeError):
        with state_transaction(root) as entries:
            entries["y"] = {"enabled": True}
            raise RuntimeError("boom")
    data = json.loads((root / skills.STATE_FILENAME).read_text())
    assert set(data["skills"]) == {"x"}


def test_unreadable_state_file_is_never_overwritten(tmp_path: Path):
    root = tmp_path / "skills"
    write_skill(root, "demo")
    (root / skills.STATE_FILENAME).write_text("{not json")
    with pytest.raises(SkillError, match="unreadable"):
        disable_skill(root, "demo")
    assert (root / skills.STATE_FILENAME).read_text() == "{not json"


def test_state_file_is_replaced_atomically_not_written_in_place(tmp_path: Path, monkeypatch):
    """A reader must never catch a half-written state file: every write is a replace."""
    root = tmp_path / "skills"
    write_skill(root, "demo")
    seen = []
    real_replace = os.replace

    def tracking_replace(src, dst, *args, **kwargs):
        seen.append((str(src), str(dst)))
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(skills.os, "replace", tracking_replace)
    disable_skill(root, "demo")
    assert seen and Path(seen[-1][1]) == root / skills.STATE_FILENAME
    assert json.loads((root / skills.STATE_FILENAME).read_text())["skills"]["demo"]["enabled"] is False
