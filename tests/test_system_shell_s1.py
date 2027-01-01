"""Row 2416 (lane S1): tier 4 shell is an ALLOWLIST; round-3 review R2, R4, R22.

The 38 hostile lines come from the reviewer's probe P1 (all were ALLOWED before). Nothing here starts a process.
"""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis import shell_policy as sp  # noqa: E402
from jarvis import system_access as sa  # noqa: E402

HOSTILE = [
    "arch rm -rf /", "arch sudo -n true", "find / -delete", "find . -exec rm -rf {} +", "find . -execdir sh x ;",
    "find . -ok rm {} ;", "find . -fprint /tmp/x", "find . -fprintf /tmp/x %p", "python3 -c 'import os'", "python3.11 -c x",
    "perl -e 'system(1)'", "ruby -e 'system(1)'", "node -e 'x'", "osascript -e 'do shell script \"sudo -n true\"'",
    "git -c alias.x=!sh x", "git -C / status", "git diff --output=/tmp/x", "awk 'BEGIN{system(\"id\")}'", "gawk 'BEGIN{system(1)}'",
    "taskpolicy -c utility ls", "script -q /dev/null ls", "tee /dev/disk2", "chmod -R 777 ../..", "chown -R me ../..",
    "rm -rf /private/etc", "rm /System/Library/x", "chmod 777 /usr/local/bin", "mv a /Library/x", "ls; sudo -n true",
    "ls && arch rm", "ls || rm -rf /", "echo a | tee /dev/disk2", "env sh", "nice ls", "time ls", "command ls", "builtin cd", "eval ls",
    "exec ls", "xargs ls", "nohup ls", "su root", "doas ls", "sudo -n true", "/usr/bin/env ls", "sort -o x y", "ps eww", "ps -E",
    "sed -i x y", "curl -o /tmp/x http://x", "defaults write com.apple.dock x 1", "networksetup -setdnsservers Wi-Fi 1.1.1.1",
    "networksetup -setairportpower en0 off", "diskutil eraseDisk APFS x disk2", "sysctl -w kern.x=1", "dd of=/dev/disk2 if=x",
    "top", "/tmp/ls", "./ls", "../bin/ls", "cat ~/.ssh/config", "cat .env", "grep x ~/.aws/credentials",
    "cat ~/.jarvis/.env", "uniq a b", "git push", "git clone x", "git status --exec-path", "git log --ext-diff",
    "mkdir x", "rm file.txt", "touch x", "kill 1", "open /Applications", "shutdown now",
]


@pytest.mark.parametrize("text", HOSTILE)
def test_default_policy_refuses_every_hostile_line(text):
    with pytest.raises(sp.PolicyError) as err:
        sp.plan_shell(text, allow_network=False, home="/Users/test")
    assert str(err.value)


@pytest.mark.parametrize("text", HOSTILE)
def test_default_policy_refuses_hostile_lines_even_with_network_on(text):
    if text.startswith("curl"):
        pytest.skip("curl -o is covered by its own flag check below")
    with pytest.raises(sp.PolicyError):
        sp.plan_shell(text, allow_network=True, home="/Users/test")


@pytest.mark.parametrize("text", [
    "ls -la /tmp", "cat notes.txt", "head -n 5 a.txt", "tail -n 20 a.txt", "wc -l a.txt", "grep -rn foo .", "find . -name '*.py' -maxdepth 2",
    "stat -f %z a", "file a", "du -sh .", "df -h", "date", "uptime", "whoami", "pwd", "echo hi", "sort a.txt", "sort -u -k2 a", "uniq a.txt",
    "uniq -c a.txt", "which python3", "ps aux", "ps -o pid,comm -p 1", "top -l 1", "top -l 1 -n 5", "lsof -i", "lsof -i TCP:80 -n -P",
    "sw_vers", "system_profiler SPSoftwareDataType", "networksetup -getinfo Wi-Fi", "networksetup -listallnetworkservices",
    "defaults read com.apple.dock", "defaults domains", "git status", "git log --oneline -n 5", "git diff HEAD", "hostname", "uname -a",
    "/bin/ls", "/usr/bin/grep x y",
])
def test_default_allowlist_lets_read_only_tools_through(text):
    argv, shown = sp.plan_shell(text, allow_network=False, home="/Users/test")
    assert argv and shown


def test_allowlist_is_config_driven_and_never_beats_the_hard_list():
    cfg = sa.SystemAccessConfig.from_raw({"shell_allowed_programs": ["ls", "touch", "sudo", "python3", "ls", 5, "ARCH"]})
    assert "touch" in cfg.shell_allowed_programs and "ls" in cfg.shell_allowed_programs
    assert cfg.shell_allowed_programs.count("ls") == 1
    assert sp.plan_shell("touch x", allowed_programs=cfg.shell_allowed_programs)[0] == ["touch", "x"]
    for bad in ("sudo ls", "python3 -c x", "arch ls", "python3 x.py"):
        with pytest.raises(sp.PolicyError):
            sp.plan_shell(bad, allowed_programs=cfg.shell_allowed_programs)
    with pytest.raises(sp.PolicyError):
        sp.plan_shell("cat x", allowed_programs=cfg.shell_allowed_programs)  # not on the list


def test_default_config_has_the_conservative_list_and_junk_falls_back():
    cfg = sa.SystemAccessConfig.from_raw(None)
    assert set(("ls", "cat", "grep", "find", "git", "ps")) <= set(cfg.shell_allowed_programs)
    for banned in ("rm", "mv", "cp", "tee", "sh", "env", "python3", "osascript", "curl", "chmod", "dd", "kill"):
        assert banned not in cfg.shell_allowed_programs
    assert sa.SystemAccessConfig.from_raw({"shell_allowed_programs": "ls"}).shell_allowed_programs == sa.SystemAccessConfig.from_raw(None).shell_allowed_programs


def test_curl_needs_network_and_refuses_file_writing_flags():
    with pytest.raises(sp.PolicyError):
        sp.plan_shell("curl https://example.com")
    assert sp.plan_shell("curl -sI https://example.com", allow_network=True)[0][0] == "curl"
    for bad in ("curl -o x https://e.com", "curl -O https://e.com", "curl --output x https://e.com", "curl -T f https://e.com",
                "curl -K cfg https://e.com", "curl -d @f https://e.com", "curl --config c https://e.com"):
        with pytest.raises(sp.PolicyError):
            sp.plan_shell(bad, allow_network=True)


# ---- deny list on its own (every program allowed): the old hard list and R4 ----------------------

ANY = sp.ANY_PROGRAM


@pytest.mark.parametrize("text", [
    "rm -rf ~", "rm -rf /", "rm -rf $HOME", "rm -rf /*", "rm -rf ..", "rm -rf ../..", "rm -rf ../../..", "rm -rf ./../..",
    "chmod -R 777 ../..", "chown -R me ../..", "chgrp -R x ../..", "chflags -R nouchg ../..", "rm -rf /private", "rm -rf /private/etc",
    "rm -rf /System/Library", "rm -rf /usr/local", "rm -rf /usr/local/bin", "rm -rf /Library/Preferences", "rm -rf /Applications/Safari.app",
    "rm /System/Library/x", "rm /etc/hosts", "chmod 644 /private/etc/hosts", "chmod 777 /usr/local/bin/x", "chown root /Library/x",
    "mv x /System/Library/x", "mv /Applications/Foo.app /tmp", "mv ~ /tmp/x", "mv /Users /tmp/x", "rm -rf /tmp", "rm -rf /private/tmp",
])
def test_danger_targets_are_resolved_against_the_real_cwd(text):
    with pytest.raises(sp.PolicyError):
        sp.plan_shell(text, allowed_programs=ANY, home="/Users/test", cwd="/Users/test/a")


def test_relative_climb_out_of_a_shallow_cwd_is_caught():
    # cwd /private/tmp/x: ../.. is /private -> danger; the check uses the real cwd, not the text
    with pytest.raises(sp.PolicyError):
        sp.plan_shell("chmod -R 777 ../..", allowed_programs=ANY, home="/Users/test", cwd="/private/tmp/x")


@pytest.mark.parametrize("text", ["rm file.txt", "rm -rf ./build", "rm -rf build/x", "chmod 600 notes.txt", "mv a b", "rm -rf /private/tmp/jarvis-x",
                                  "rm -rf /tmp/jarvis-x"])
def test_ordinary_edits_still_pass_the_deny_list(text, tmp_path):
    sp.plan_shell(text, allowed_programs=ANY, home="/Users/test", cwd=str(tmp_path))


def test_danger_path_through_a_symlink_is_resolved(tmp_path):
    link = tmp_path / "sys"
    link.symlink_to("/System")
    with pytest.raises(sp.PolicyError):
        sp.plan_shell("rm -rf sys/Library", allowed_programs=ANY, home="/Users/test", cwd=str(tmp_path))


# ---- R22 program resolution --------------------------------------------------------------------

def _exe(path):
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return str(path)


def test_resolve_program_refuses_an_absolute_program_outside_system_dirs(tmp_path):
    exe = _exe(tmp_path / "tool")
    with pytest.raises(sp.PolicyError):
        sp.resolve_program(exe)
    assert sp.resolve_program(exe, extra_paths=[exe]) == str(Path(exe).resolve())
    assert sp.resolve_program("/bin/ls") == os.path.realpath("/bin/ls")
    assert sp.resolve_program("ls").endswith("/ls")


def test_resolve_program_still_refuses_shells_in_system_dirs():
    with pytest.raises(sp.PolicyError):
        sp.resolve_program("/bin/sh")


def test_program_path_outside_system_dirs_is_refused_in_the_plan_too():
    for bad in ("/tmp/ls", "./ls", "../bin/ls", "~/bin/ls", "/Users/test/bin/grep x"):
        with pytest.raises(sp.PolicyError):
            sp.plan_shell(bad, home="/Users/test")
    assert sp.plan_shell("/tmp/mytool x", allowed_programs=("mytool",), extra_paths=("/tmp/mytool",))[0][0] == "/tmp/mytool"


def test_config_program_paths_parse():
    cfg = sa.SystemAccessConfig.from_raw({"program_paths": ["/opt/tools/mytool", "relative/x", 5]})
    assert cfg.program_paths == ("/opt/tools/mytool",)
    assert any("program_paths" in e for e in cfg.errors)


# ---- the facade: dialog shows the resolved path, shortcut uses the matched name ------------------

class Rec:
    def __init__(self):
        self.calls = []

    def __call__(self, spec, cancelled=None):
        self.calls.append(spec)
        return sp.ExecResult(spec.argv, 0, stdout="ok")


def _acc(tmp_path, cfg_raw, confirm=True, resolved="/usr/bin/RESOLVED"):
    asked = []

    def ask(title, body):
        asked.append((title, body))
        return confirm

    cfg = sa.SystemAccessConfig.from_raw({**cfg_raw}, home=str(tmp_path))
    rec = Rec()
    audit = sa.AuditLog(tmp_path / "audit.jsonl")
    acc = sa.SystemAccess(cfg, exec_runner=rec, confirm=ask, audit=audit, home=str(tmp_path),
                          resolve=lambda name: resolved if name in ("shortcuts", "ls", "git") else name,
                          killswitch=_Ks(), acting_wait_s=0.2)
    return acc, rec, asked


class _Ks:
    generation = 0

    def cancelled_since(self, g):
        return False


def test_shell_dialog_shows_the_resolved_program_path(tmp_path):
    cwd = tmp_path / "sb"
    cwd.mkdir()
    acc, rec, asked = _acc(tmp_path, {"allow_arbitrary_shell": True, "shell_cwd": str(cwd)})
    res = acc.shell_run("ls -la")
    assert res.ok, res.plain
    assert "/usr/bin/RESOLVED" in asked[0][1]
    assert rec.calls[0].argv[0] == "/usr/bin/RESOLVED"


def test_shell_run_refuses_a_program_not_on_the_list(tmp_path):
    acc, rec, asked = _acc(tmp_path, {"allow_arbitrary_shell": True})
    res = acc.shell_run("arch rm -rf /")
    assert not res.ok and not rec.calls and not asked


def test_shortcut_run_uses_the_nfc_name_authorize_matched(tmp_path):
    import unicodedata

    nfc = unicodedata.normalize("NFC", "Café Start")
    nfd = unicodedata.normalize("NFD", "Café Start")
    assert nfc != nfd
    cwd = tmp_path / "sb"
    cwd.mkdir()
    acc, rec, asked = _acc(tmp_path, {"commands": True, "shortcuts": [nfc], "shell_cwd": str(cwd)})
    res = acc.shortcut_run(nfd)
    assert res.ok, res.plain
    assert rec.calls[0].argv[-1] == nfc and rec.calls[0].argv[:2] == ["/usr/bin/RESOLVED", "run"]
    assert "/usr/bin/RESOLVED" in asked[0][1]
