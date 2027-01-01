"""Row 2475: TeamBridge - the voice agent assigns ledger tasks and reads status.

Every test runs against a fake runner: the real hub is never called. The
fixture table mirrors `hub ledger show --full` (escaped pipes, a Done note and
one row the hub itself flags as malformed).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from jarvis import team_bridge
from jarvis.team_bridge import (
    DEFAULT_HUB_PATH,
    Assignment,
    LedgerRow,
    TeamBridge,
    TeamBridgeError,
    malformed_rows,
    parse_ledger,
)

ROSTER = ("arjun-fullstack", "anand-devops", "mira-orchestrator")

#: `hub ledger show --full` output: header, separator, open rows (newest first),
#: one closed row, one escaped pipe, one malformed line and one compact line
#: (which only the plain `show` prints and which is deliberately not parsed).
LEDGER = """\
| Row | Request | Project | Owner | State | Blocked on | Updated |
|-----|---------|---------|-------|-------|------------|---------|
| 2479 | Voice: capabilities + skill enable/disable tools | - | arjun-fullstack | **Not started** | - | 2026-12-18 |
| 2478 | UI: Agent Skills/MCP/Plugins page | - | arjun-fullstack | **Not started** | - | 2026-12-18 |
| 2476 | UI+Team: team panel (roster/assign/status) | - | anand-devops | **Blocked** | waiting for tokens; see \\| the spec | 2026-12-17 |
| 2475 | AWB \\| EDI mapping check | Project/AI-Jarvis | arjun-fullstack | **In progress** - commit abc1234 | - | 2026-12-16 |
| 2444 | Old done row | Social | arjun-fullstack | **Done** - merged 4babd57; tests 12 OK | - | 2026-12-15 |
999 | (malformed row: 5 cells)
2470 | compact line (plain show) | - | arjun-fullstack
"""


class Completed:
    """A subprocess.CompletedProcess lookalike."""

    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class FakeHub:
    """Records every hub call; replays queued replies (or raises queued errors)."""

    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[list[str], dict]] = []
        self.last_reply = Completed()

    def __call__(self, argv, **kwargs):
        self.calls.append((list(argv), dict(kwargs)))
        if self.replies:
            reply = self.replies.pop(0)
        else:
            reply = self.last_reply  # repeat the last answer for extra reads
        if isinstance(reply, BaseException):
            raise reply
        self.last_reply = reply
        return reply

    @property
    def last_args(self) -> list[str]:
        return self.calls[-1][0]


@pytest.fixture(autouse=True)
def _no_ambient_config(monkeypatch, tmp_path):
    """No test reads the developer's env or real teams file."""
    for name in ("JARVIS_TEAM_HUB", "JARVIS_TEAM_ROSTER", "JARVIS_TEAM_HUB_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("JARVIS_TEAMS_CONFIG", str(tmp_path / "no-teams.yaml"))


@pytest.fixture
def hub(tmp_path):
    """A hub checkout with the real script path (never executed: runner is fake)."""
    root = tmp_path / "hub"
    (root / ".agents" / "scripts").mkdir(parents=True)
    (root / ".agents" / "scripts" / "hub.py").write_text("# fake hub\n", encoding="utf-8")
    return root


def make(hub: Path, *replies, roster=ROSTER, **kwargs):
    fake = FakeHub(*replies)
    bridge = TeamBridge(hub, roster=list(roster), runner=fake, **kwargs)
    return bridge, fake


def ledger_hub(hub: Path, text: str = LEDGER, **kwargs):
    bridge, fake = make(hub, Completed(stdout=text), **kwargs)
    return bridge, fake


# ---------------------------------------------------------------------------
# assignment: arguments, row id, safety
# ---------------------------------------------------------------------------


def test_assign_runs_ledger_add_with_list_args_and_returns_the_row_id(hub):
    bridge, fake = make(hub, Completed(stdout="added row 2480\n"))
    result = bridge.assign("arjun-fullstack", "Fix the flicker in the settings page")

    assert isinstance(result, Assignment)
    assert result.row == 2480
    assert result.owner == "arjun-fullstack"
    assert result.project == "-"
    assert "row 2480" in result.spoken() and "arjun-fullstack" in result.spoken()

    argv, kwargs = fake.calls[0]
    assert argv[0] == sys.executable
    assert argv[1] == str(hub / ".agents" / "scripts" / "hub.py")
    assert argv[2:] == [
        "ledger", "add", "--owner", "arjun-fullstack", "--",
        "Fix the flicker in the settings page",
    ]
    # A list of args, no shell, a timeout and captured output.
    assert kwargs["capture_output"] is True
    assert kwargs["text"] is True
    assert kwargs["check"] is False
    assert kwargs["timeout"] == team_bridge.DEFAULT_TIMEOUT_S
    assert kwargs["cwd"] == str(hub)
    assert "shell" not in kwargs
    assert isinstance(argv, list)


def test_project_is_passed_only_when_given(hub):
    bridge, fake = make(hub, Completed(stdout="added row 1\n"), Completed(stdout="added row 2\n"))
    bridge.assign("anand-devops", "Deploy the release", project="Social")
    assert fake.last_args[2:] == [
        "ledger", "add", "--owner", "anand-devops", "--project", "Social", "--",
        "Deploy the release",
    ]
    bridge.assign("anand-devops", "Deploy the release")
    assert "--project" not in fake.last_args


def test_owner_must_be_on_the_roster_and_nothing_runs(hub):
    bridge, fake = make(hub)
    with pytest.raises(TeamBridgeError) as excinfo:
        bridge.assign("someone-else", "Do the thing")
    assert "not on the team roster" in str(excinfo.value)
    assert "arjun-fullstack" in str(excinfo.value)  # the refusal names the owners
    assert fake.calls == []


@pytest.mark.parametrize(
    "owner",
    ["", "  ", "arjun-fullstack; rm -rf ~", "arjun fullstack", "--owner", "-", "$(whoami)"],
)
def test_malformed_or_injected_owner_never_reaches_the_hub(hub, owner):
    bridge, fake = make(hub)
    with pytest.raises(TeamBridgeError):
        bridge.assign(owner, "Do the thing")
    assert fake.calls == []


def test_owner_is_matched_case_insensitively_and_keeps_the_roster_spelling(hub):
    bridge, fake = make(hub, Completed(stdout="added row 7\n"))
    result = bridge.assign("Arjun-FullStack", "Check the ledger")
    assert result.owner == "arjun-fullstack"
    assert "Arjun-FullStack" not in fake.last_args


def test_empty_roster_fails_closed(hub):
    bridge = TeamBridge(hub, roster=[], runner=FakeHub())
    assert bridge.roster() == ()
    with pytest.raises(TeamBridgeError) as excinfo:
        bridge.assign("arjun-fullstack", "Do the thing")
    assert "no team roster" in str(excinfo.value)


@pytest.mark.parametrize(
    "task",
    [
        "fix it; rm -rf ~",
        "$(whoami) > /tmp/x",
        "`id` and `rm -rf /`",
        "-rf /",
        "--owner evil",
        "a | b",
        "line one\nline two\r\ttabbed",
        "quote ' and \" and \\ backslash",
    ],
)
def test_injection_shaped_task_text_stays_one_inert_argument(hub, task):
    bridge, fake = make(hub, Completed(stdout="added row 2481\n"))
    bridge.assign("arjun-fullstack", task)

    argv = fake.last_args
    assert argv[2] == "ledger" and argv[3] == "add"
    assert argv[4:6] == ["--owner", "arjun-fullstack"]
    assert argv[6] == "--"  # end of options: even a leading "-" is text
    assert len(argv) == 8
    assert argv[7] == " ".join(task.split())  # newlines collapsed, one argument
    assert argv.count("--owner") == 1  # the task never becomes a flag
    assert "shell" not in fake.calls[0][1]


def test_hub_refusal_surfaces_one_clean_line(hub):
    bridge, fake = make(
        hub,
        Completed(returncode=1, stderr="ledger: owner 'x' is not a persona\nTraceback (most recent call last):"),
    )
    with pytest.raises(TeamBridgeError) as excinfo:
        bridge.assign("arjun-fullstack", "Do the thing")
    message = str(excinfo.value)
    assert message.startswith("the team hub refused it:")
    assert "not a persona" in message
    assert "Traceback" not in message


def test_timeout_is_clean_and_says_nothing_changed(hub):
    bridge, fake = make(hub, subprocess.TimeoutExpired(cmd=["hub"], timeout=15))
    with pytest.raises(TeamBridgeError) as excinfo:
        bridge.assign("arjun-fullstack", "Do the thing")
    assert "did not answer within 15s" in str(excinfo.value)
    assert fake.calls[0][1]["timeout"] == 15.0


def test_a_missing_hub_cli_is_a_clean_error(hub):
    (hub / ".agents" / "scripts" / "hub.py").unlink()
    fake = FakeHub(FileNotFoundError("no hub"))
    bridge = TeamBridge(hub, roster=list(ROSTER), runner=fake)
    with pytest.raises(TeamBridgeError) as excinfo:
        bridge.assign("arjun-fullstack", "Do the thing")
    assert "could not find the team hub" in str(excinfo.value)


def test_a_written_row_without_an_id_is_reported_honestly(hub):
    bridge, _ = make(hub, Completed(returncode=0, stdout="done\n"))
    with pytest.raises(TeamBridgeError) as excinfo:
        bridge.assign("arjun-fullstack", "Do the thing")
    assert "did not report its id" in str(excinfo.value)


def test_task_and_project_are_validated_before_any_call(hub):
    bridge, fake = make(hub)
    with pytest.raises(TeamBridgeError, match="task is empty"):
        bridge.assign("arjun-fullstack", "   ")
    with pytest.raises(TeamBridgeError, match="too long"):
        bridge.assign("arjun-fullstack", "x" * (team_bridge.MAX_TASK_CHARS + 1))
    with pytest.raises(TeamBridgeError, match="project name"):
        bridge.assign("arjun-fullstack", "Do it", project="-rf /")
    with pytest.raises(TeamBridgeError, match="project name"):
        bridge.assign("arjun-fullstack", "Do it", project="a|b")
    assert fake.calls == []


def test_confirmation_is_optional_and_only_the_ui_can_approve(hub):
    bridge, fake = make(hub, Completed(stdout="added row 9\n"))
    assert bridge.assign("arjun-fullstack", "No dialog wired").row == 9  # default: no ask

    refused, fake_refused = make(hub, require_confirm=True, confirm=lambda action, detail: False)
    with pytest.raises(TeamBridgeError, match="did not approve"):
        refused.assign("arjun-fullstack", "Do the thing")
    assert fake_refused.calls == []

    unconnected = TeamBridge(hub, roster=list(ROSTER), runner=FakeHub(), require_confirm=True)
    with pytest.raises(TeamBridgeError, match="no confirmation window"):
        unconnected.assign("arjun-fullstack", "Do the thing")

    approved, fake_ok = make(hub, Completed(stdout="added row 10\n"), require_confirm=True,
                             confirm=lambda action, detail: True)
    assert approved.assign("arjun-fullstack", "Do the thing").row == 10
    assert len(fake_ok.calls) == 1


def test_confirmation_detail_says_what_will_be_written(hub):
    seen = []
    bridge, _ = make(hub, Completed(stdout="added row 11\n"), require_confirm=True,
                     confirm=lambda action, detail: seen.append((action, detail)) or True)
    bridge.assign("anand-devops", "Deploy the release", project="Social")
    assert seen == [("team_assign_task", "assign to anand-devops: Deploy the release (project Social)")]


# ---------------------------------------------------------------------------
# reads: parsing, filters, fallbacks
# ---------------------------------------------------------------------------


def test_parse_ledger_reads_rows_and_unescapes_pipes():
    rows = parse_ledger(LEDGER)
    assert [row.row for row in rows] == [2479, 2478, 2476, 2475, 2444]
    by_id = {row.row: row for row in rows}
    assert by_id[2476].task == "UI+Team: team panel (roster/assign/status)"
    assert by_id[2476].blocked_on == "waiting for tokens; see | the spec"
    assert by_id[2475].task == "AWB | EDI mapping check"
    assert by_id[2475].state == "In progress"
    assert by_id[2475].note == "commit abc1234"
    assert by_id[2475].project == "Project/AI-Jarvis"
    assert by_id[2444].closed and by_id[2444].note.startswith("merged 4babd57")
    assert not by_id[2479].closed
    # the malformed line and the compact line are skipped, never guessed at
    assert 999 not in by_id and 2470 not in by_id
    assert malformed_rows(LEDGER) == 1


def test_status_uses_show_full_and_filters_one_owner(hub):
    bridge, fake = ledger_hub(hub)
    text = bridge.status("arjun-fullstack")

    assert bridge_status_call(fake) == ["ledger", "show", "--full"]
    assert text.startswith("arjun-fullstack: 3 open (2 not started, 1 in progress)")
    assert "oldest 2026-12-16" in text
    assert "1 unreadable row(s) skipped" in text
    assert "2444" not in text  # a Done row is not open work


def bridge_status_call(fake):
    argv = fake.last_args
    return argv[2:]


def test_status_for_the_whole_team_groups_by_owner(hub):
    bridge, _ = ledger_hub(hub)
    text = bridge.status()
    assert text.splitlines()[0].startswith("team: 4 open rows (2 not started, 1 in progress, 1 blocked)")
    assert "arjun-fullstack: 3 open" in text
    assert "anand-devops: 1 open, 1 blocked" in text


def test_tasks_lists_open_rows_newest_first_and_caps(hub):
    bridge, fake = ledger_hub(hub)
    text = bridge.tasks("arjun-fullstack", limit=2)
    lines = text.splitlines()
    assert lines[0] == "#2479 [Not started] Voice: capabilities + skill enable/disable tools (arjun-fullstack, 2026-12-18)"
    assert lines[1].startswith("#2478 [Not started] UI: Agent Skills/MCP/Plugins page")
    assert lines[2] == "... 1 more"
    assert "2444" not in text

    full = bridge.tasks()
    assert "#2476 [Blocked] UI+Team: team panel (roster/assign/status) (anand-devops, 2026-12-17)" in full
    assert bridge_status_call(fake) == ["ledger", "show", "--full"]  # reads only


def test_unknown_owner_on_read_names_the_roster(hub):
    bridge, fake = ledger_hub(hub)
    with pytest.raises(TeamBridgeError, match="not on the team roster"):
        bridge.status("nobody-here")
    assert bridge.tasks("arjun-fullstack")  # a real owner still reads
    assert fake.calls  # the read call happened


def test_status_caps_the_owner_list(tmp_path):
    lines = [
        "| Row | Request | Project | Owner | State | Blocked on | Updated |",
        "|-----|---------|---------|-------|-------|------------|---------|",
    ]
    for index in range(13):
        lines.append(
            f"| {100 + index} | task {index} | - | owner-{index} | **Not started** | - | 2026-12-18 |"
        )
    bridge, _ = make(
        tmp_path / "many-owners",
        Completed(stdout="\n".join(lines)),
        roster=tuple(f"owner-{index}" for index in range(13)),
    )
    text = bridge.status()
    assert len(text.splitlines()) == 1 + team_bridge.MAX_STATUS_OWNERS + 1
    assert "... and 3 more owners" in text


def test_no_open_rows_is_said_plainly(hub):
    bridge, _ = make(hub, Completed(stdout="| Row | Request | Project | Owner | State | Blocked on | Updated |\n"))
    assert bridge.status("arjun-fullstack") == "arjun-fullstack: no open tasks"
    assert bridge.tasks() == "the team: no open tasks"


def test_reads_fall_back_to_work_ledger_md_when_the_hub_cannot_run(tmp_path):
    root = tmp_path / "bare-hub"  # no .agents/scripts/hub.py in this checkout
    root.mkdir()
    (root / "WORK-LEDGER.md").write_text(LEDGER, encoding="utf-8")
    calls = []

    def no_cli(argv, **kwargs):
        calls.append(list(argv))
        raise FileNotFoundError("no hub cli")

    bridge = TeamBridge(root, roster=list(ROSTER), runner=no_cli)

    assert "arjun-fullstack: 3 open" in bridge.status("arjun-fullstack")
    assert "#2475 [In progress] AWB | EDI mapping check (arjun-fullstack, 2026-12-16)" in bridge.tasks("arjun-fullstack")
    assert bridge.rows("anand-devops")[0].row == 2476
    assert len(calls) == 3  # it tried the CLI first every time, then read the file


def test_no_hub_and_no_ledger_is_a_clean_error(tmp_path):
    root = tmp_path / "empty-hub"
    root.mkdir()
    bridge = TeamBridge(root, roster=list(ROSTER), runner=FakeHub(FileNotFoundError("no hub cli")))
    with pytest.raises(TeamBridgeError) as excinfo:
        bridge.tasks()
    assert "could not find the team hub" in str(excinfo.value)


def test_hub_exit_error_on_read_falls_back_to_the_file(hub):
    (hub / "WORK-LEDGER.md").write_text(LEDGER, encoding="utf-8")
    bridge, fake = make(hub, Completed(returncode=2, stderr="hub: bad usage"))
    assert "3 open" in bridge.status("arjun-fullstack")
    assert len(fake.calls) == 1


def test_rows_are_plain_dataclasses_and_closed_is_explicit():
    row = LedgerRow(row=1, task="t", project="-", owner="a", state="Done")
    assert row.closed is True
    assert LedgerRow(row=2, task="t", project="-", owner="a", state="Blocked").closed is False


def test_reads_never_use_a_write_subcommand(hub):
    bridge, fake = ledger_hub(hub)
    bridge.status()
    bridge.tasks()
    for argv, _kwargs in fake.calls:
        assert argv[2] == "ledger"
        assert argv[3] == "show"  # never add/set/close/archive/restore/migrate


def test_the_module_never_uses_a_shell():
    import inspect

    run_source = inspect.getsource(team_bridge.TeamBridge._run)
    assert "shell=" not in run_source  # the only subprocess call site
    assert "capture_output=True" in run_source
    assert "timeout=" in run_source


def test_default_hub_is_the_checkout_behind_the_home_link(monkeypatch, tmp_path):
    checkout = tmp_path / "checkout"
    (checkout / ".agents").mkdir(parents=True)
    (tmp_path / ".agents").mkdir()
    (tmp_path / ".agents" / "hub").symlink_to(checkout / ".agents")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert team_bridge.default_hub_path() == str(checkout.resolve())


def test_hub_path_defaults_and_env_override(monkeypatch):
    assert TeamBridge().hub_path == Path(DEFAULT_HUB_PATH)
    monkeypatch.setenv("JARVIS_TEAM_HUB", "/tmp/other-hub")
    assert TeamBridge().hub_path == Path("/tmp/other-hub")
    assert TeamBridge("/tmp/explicit").hub_path == Path("/tmp/explicit")


def test_roster_can_come_from_the_env(monkeypatch):
    monkeypatch.setenv("JARVIS_TEAM_ROSTER", "arjun-fullstack, Neha-Research")
    bridge = TeamBridge("/tmp/no-such-hub")
    assert bridge.roster() == ("arjun-fullstack", "neha-research")
    with pytest.raises(TeamBridgeError, match="not on the team roster"):
        bridge.validate_owner("anand-devops")


def test_roster_falls_back_to_the_hub_personas(tmp_path):
    root = tmp_path / "hub-with-agents"
    (root / ".agents" / "agents").mkdir(parents=True)
    for name in ("arjun-fullstack.md", "mira-orchestrator.md", "not a slug.md"):
        (root / ".agents" / "agents" / name).write_text("x", encoding="utf-8")
    assert TeamBridge(root).roster() == ("arjun-fullstack", "mira-orchestrator")


def test_no_test_here_touched_the_real_hub(monkeypatch):
    """A guard: with a fake runner, subprocess.run is never reached."""

    def bomb(*args, **kwargs):  # pragma: no cover - only on failure
        raise AssertionError("the real hub was called")

    monkeypatch.setattr(team_bridge.subprocess, "run", bomb)
    root = Path("/tmp/never-used-hub")
    bridge = TeamBridge(root, roster=list(ROSTER), runner=FakeHub(Completed(stdout="added row 3\n")))
    assert bridge.assign("arjun-fullstack", "Do the thing").row == 3
