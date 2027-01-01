"""Row 2401 (lane K5): `jarvis system ...`. A fake SystemAccess runner and a fake terminal; nothing real runs."""

import argparse
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jarvis import cli_system, shell_policy as sp, system_access as sa  # noqa: E402
from jarvis.desktop_control import ActingLock, CommandResult  # noqa: E402
from jarvis.killswitch import KillSwitch  # noqa: E402


class Runner:
    def __call__(self, argv, timeout=20.0):
        argv = list(argv)
        if argv[0] == "sw_vers":
            return CommandResult(argv, 0, "ProductName:\tmacOS\nProductVersion:\t15.2\nBuildVersion:\t24C101\n")
        if argv[0] == "ps":
            return CommandResult(argv, 0, " 10 5.0 1.0 /usr/bin/foo\n 11 9.0 2.0 /usr/bin/bar\n")
        if argv[0] == "osascript":
            return CommandResult(argv, 0, "Finder, Mail\n")
        return CommandResult(argv, 1, "", "no")


class Exec:
    def __init__(self):
        self.calls = []

    def __call__(self, spec, cancelled=None):
        self.calls.append(spec)
        return sp.ExecResult(list(spec.argv), 0, "hello\n")


def make(tmp_path, **raw):
    base = {"audit_path": str(tmp_path / "audit.jsonl"), "shell_cwd": str(tmp_path), "commands": True,
            "templates": [{"name": "say", "argv": ["/bin/echo", "{who}"], "params": {"who": {"type": "word"}}}]}
    base.update(raw)
    lock = ActingLock()
    ex = Exec()
    acc = sa.SystemAccess(sa.SystemAccessConfig.from_raw(base, home=str(tmp_path)), runner=Runner(), exec_runner=ex,
                          lock=lock, killswitch=KillSwitch(lock=lock), home=str(tmp_path), resolve=lambda p: p)
    acc.test_exec = ex
    return acc


def parse(argv):
    parser = argparse.ArgumentParser(prog="jarvis")
    sub = parser.add_subparsers(dest="cmd", required=True)
    cli_system.register(sub)
    return parser.parse_args(argv)


def test_commands_constant_and_help_lists_the_subcommands():
    assert cli_system.COMMANDS == frozenset({"system"})
    args = parse(["system", "info", "--json"])
    assert args.system_cmd == "info" and args.json is True


def test_info_apps_top_print_and_exit_zero(tmp_path, capsys):
    acc = make(tmp_path)
    for argv in (["system", "info"], ["system", "apps"], ["system", "top", "--by", "mem", "--limit", "1"]):
        assert cli_system.run(parse(argv), access=acc) == 0
    out = capsys.readouterr().out
    assert "macOS 15.2" in out and "Finder" in out and "bar" in out


def test_info_json_is_machine_readable(tmp_path, capsys):
    assert cli_system.run(parse(["system", "info", "--json"]), access=make(tmp_path)) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["action"] == "system_info" and data["outcome"] in ("verified", "unverified")


def test_run_template_asks_on_the_terminal_and_declining_runs_nothing(tmp_path, capsys):
    acc = make(tmp_path)
    asked = []
    args = parse(["system", "run-template", "say", "--param", "who=world"])
    code = cli_system.run(args, access=acc, ask=lambda text: asked.append(text) or False)
    assert code == 1 and acc.test_exec.calls == [] and "/bin/echo world" in asked[0]
    code = cli_system.run(args, access=acc, ask=lambda text: True)
    assert code == 0 and acc.test_exec.calls[0].argv == ["/bin/echo", "world"]


def test_without_a_terminal_there_is_no_way_to_say_yes(tmp_path, capsys):
    acc = make(tmp_path)
    args = parse(["system", "run-template", "say", "--param", "who=world"])
    code = cli_system.run(args, access=acc, ask=None, interactive=False)
    assert code == 1 and acc.test_exec.calls == []
    assert "terminal" in capsys.readouterr().err.lower()


def test_there_is_no_yes_flag():
    with pytest.raises(SystemExit):
        parse(["system", "run-template", "say", "--param", "who=world", "--yes"])
    with pytest.raises(SystemExit):
        parse(["system", "run-template", "say", "--param", "who=world", "--confirmed"])


def test_bad_param_syntax_and_injection_are_refused(tmp_path, capsys):
    acc = make(tmp_path)
    assert cli_system.run(parse(["system", "run-template", "say", "--param", "nokeyvalue"]), access=acc, ask=lambda t: True) == 2
    assert cli_system.run(parse(["system", "run-template", "say", "--param", "who=-rf"]), access=acc, ask=lambda t: True) == 1
    assert cli_system.run(parse(["system", "run-template", "say", "--param", "who=a", "--param", "who=b"]), access=acc, ask=lambda t: True) == 2
    assert acc.test_exec.calls == []


def test_audit_prints_the_last_entries_and_json(tmp_path, capsys):
    acc = make(tmp_path)
    cli_system.run(parse(["system", "info"]), access=acc)
    capsys.readouterr()
    assert cli_system.run(parse(["system", "audit", "--last", "5"]), access=acc) == 0
    assert "system_info" in capsys.readouterr().out
    assert cli_system.run(parse(["system", "audit", "--json"]), access=acc) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[-1]["who"] == "cli"


def test_status_shows_tiers_without_secrets(tmp_path, capsys):
    acc = make(tmp_path)
    assert cli_system.run(parse(["system", "status"]), access=acc) == 0
    out = capsys.readouterr().out
    assert "files" in out and "shell" in out and "off" in out.lower()


def test_main_standalone_never_raises_on_a_broken_config(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text(": not yaml [")
    code = cli_system.main(["status", "--config", str(bad)])
    assert code in (0, 1)
