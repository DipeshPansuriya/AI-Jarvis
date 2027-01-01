"""Row 2401 (lane K5): tier 0 reads + the small tier 1 OS-state helpers. A fake runner answers every call;
nothing here touches the real machine."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis import system_info as si  # noqa: E402
from jarvis.desktop_control import CommandResult  # noqa: E402

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               50000.
Pages active:                            400000.
Pages inactive:                          300000.
Pages speculative:                        10000.
Pages wired down:                        200000.
Pages occupied by compressor:            100000.
"""
PS = """  1 0.5 0.1 /sbin/launchd
 411 55.2 3.4 /Applications/Safari.app/Contents/MacOS/Safari
 502 12.0 8.9 /Applications/Google Chrome.app/Contents/MacOS/Google Chrome
 733 0.0 0.0 /usr/sbin/cfprefsd
 900 3.3 12.5 /Applications/Xcode.app/Contents/MacOS/Xcode
"""
PMSET = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t87%; discharging; 3:12 remaining present: true\n"


class Fake:
    def __init__(self, **over):
        self.calls = []
        self.over = over

    def __call__(self, argv, timeout=20.0):
        argv = list(argv)
        self.calls.append(argv)
        key = " ".join(argv[:3]) if argv[0] != "osascript" else "osascript"
        for k, v in self.over.items():
            if " ".join(argv).startswith(k):
                return v if isinstance(v, CommandResult) else CommandResult(argv, 0, v)
        table = {
            "sw_vers": "ProductName:\t\tmacOS\nProductVersion:\t\t15.2\nBuildVersion:\t\t24C101\n",
            "sysctl -n kern.boottime": "{ sec = 1000000000, usec = 0 } Mon Sep  9 03:46:40 2001\n",
            "sysctl -n hw.memsize": str(16 * 1024**3),
            "sysctl -n hw.ncpu": "8",
            "sysctl -n machdep.cpu.brand_string": "Apple M3\n",
            "vm_stat": VM_STAT,
            "pmset -g batt": PMSET,
            "ps -Ao": PS,
            "route -n get": "   route to: default\n  interface: en0\n",
            "networksetup -listallhardwareports": "Hardware Port: Wi-Fi\nDevice: en0\n",
            "networksetup -getairportnetwork": "Current Wi-Fi Network: HomeNet\n",
        }
        for k, v in table.items():
            if " ".join(argv).startswith(k):
                return CommandResult(argv, 0, v)
        return CommandResult(argv, 1, "", "unknown command in fake")


NOW = 1000000000 + 3 * 86400 + 5 * 3600


def info(**over):
    return si.system_info(Fake(**over), clock=lambda: NOW, load_avg=lambda: (1.5, 1.0, 0.5),
                          disk_usage=lambda p: (500 * 10**9, 200 * 10**9, 300 * 10**9), cpu_count=lambda: 8)


def test_system_info_reads_everything_without_confirmation():
    res = info()
    d = res.data
    assert res.ok and res.verified and res.outcome == "verified"
    assert d["os"] == "macOS 15.2 (24C101)"
    assert d["uptime_seconds"] == 3 * 86400 + 5 * 3600 and "3 days" in d["uptime"]
    assert d["memory"]["total_gb"] == 16.0 and 0 < d["memory"]["used_percent"] < 100
    assert d["disk"]["total_gb"] == 500.0 and d["disk"]["free_gb"] == 300.0
    assert d["battery"]["percent"] == 87 and d["battery"]["charging"] is False
    assert d["network"] == {"up": True, "ssid": "HomeNet", "interface": "en0"}
    assert d["cpu"]["cores"] == 8 and d["cpu"]["load_1m"] == 1.5
    assert "macOS 15.2" in res.detail


def test_a_failing_probe_leaves_that_field_empty_not_the_whole_answer():
    res = info(**{"pmset -g batt": CommandResult(["pmset"], 1, "", "no")})
    assert res.ok and res.data["battery"] is None and res.data["os"].startswith("macOS")
    assert not res.verified  # something is missing: say so


def test_desktop_mac_without_battery():
    res = info(**{"pmset -g batt": "Now drawing from 'AC Power'\n"})
    assert res.data["battery"] == {"percent": None, "charging": None, "source": "AC Power"}


def test_ssid_hidden_by_macos_is_said_plainly():
    res = info(**{"networksetup -getairportnetwork": "Current Wi-Fi Network: <redacted>\n"})
    assert res.data["network"]["ssid"] is None and res.data["network"]["ssid_hidden"] is True


def test_not_associated_wifi():
    res = info(**{"networksetup -getairportnetwork": "You are not associated with an AirPort network.\n"})
    assert res.data["network"]["ssid"] is None and res.data["network"]["up"] is True


def test_network_down_when_no_default_route():
    res = info(**{"route -n get": CommandResult(["route"], 1, "", "not in table")})
    assert res.data["network"]["up"] is False and res.data["network"]["ssid"] is None


def test_hostile_runner_output_cannot_break_parsing():
    res = info(**{"sw_vers": "x" * 100000, "vm_stat": "garbage\n" * 1000, "sysctl -n hw.memsize": "NaN",
                  "sysctl -n kern.boottime": "{ sec = -5 }"})
    assert res.ok  # no exception; some fields empty
    assert len(json.dumps(res.data)) < 5000


def test_runner_that_raises_is_a_failed_field_not_a_crash():
    def boom(argv, timeout=20.0):
        raise RuntimeError("boom")

    res = si.system_info(boom, clock=lambda: NOW, load_avg=lambda: (0, 0, 0),
                         disk_usage=lambda p: (1, 1, 0), cpu_count=lambda: 1)
    assert res.ok and not res.verified


# ---------------------------------------------------------------- processes and apps

def test_top_processes_names_and_pids_only_sorted():
    res = si.top_processes(Fake(), by="cpu", limit=3)
    rows = res.data["processes"]
    assert [r["name"] for r in rows] == ["Safari", "Google Chrome", "Xcode"]
    assert set(rows[0]) == {"pid", "name", "cpu_percent", "mem_percent"}
    assert "/Applications" not in json.dumps(rows)  # no paths, no arguments
    mem = si.top_processes(Fake(), by="mem", limit=2)
    assert [r["name"] for r in mem.data["processes"]] == ["Xcode", "Google Chrome"]


@pytest.mark.parametrize("by, limit", [("disk", 3), ("cpu", 0), ("cpu", 999), ("cpu", "x"), (None, 3)])
def test_top_processes_validates_input(by, limit):
    res = si.top_processes(Fake(), by=by, limit=limit)
    if by in ("cpu", "mem") and limit == 999:
        assert res.ok and len(res.data["processes"]) <= si.MAX_PROCESSES
    else:
        assert not res.ok


def test_running_apps_user_apps_not_helpers():
    fake = Fake(**{"osascript": "Finder, Safari, Safari Web Content (Renderer), Google Chrome Helper, Mail\n"})
    res = si.running_apps(fake)
    assert res.data["apps"] == ["Finder", "Mail", "Safari"] and res.ok


def test_running_apps_failure_is_failed_with_the_reason():
    res = si.running_apps(Fake(**{"osascript": CommandResult(["osascript"], 1, "", "not authorised (-1743)")}))
    assert not res.ok and "authoris" in res.detail.lower() or "permission" in res.detail.lower()


# ---------------------------------------------------------------- tier 1 helpers

def test_dark_mode_set_verifies_and_reports_before():
    state = {"dark": False}

    def runner(argv, timeout=20.0):
        script = argv[-1]
        if "set dark mode to" in script:
            state["dark"] = script.rstrip().endswith("true")
            return CommandResult(argv, 0, "")
        if "get dark mode" in script:
            return CommandResult(argv, 0, "true\n" if state["dark"] else "false\n")
        return CommandResult(argv, 1, "", "?")

    res = si.dark_mode_set(runner, True)
    assert res.ok and res.verified and state["dark"] and res.data["before"] is False
    toggled = si.dark_mode_set(runner, None)  # None = flip
    assert toggled.ok and state["dark"] is False and toggled.data["before"] is True
    assert not si.dark_mode_set(runner, "yes").ok  # strictly bool/None


def test_dark_mode_set_not_verified_when_reread_disagrees():
    def runner(argv, timeout=20.0):
        if "set dark mode to" in argv[-1]:
            return CommandResult(argv, 0, "")
        return CommandResult(argv, 0, "false\n")

    res = si.dark_mode_set(runner, True)
    assert not res.ok and "re-read" in res.detail


def test_focus_status_reads_the_assertions_file(tmp_path):
    db = tmp_path / "Library" / "DoNotDisturb" / "DB"
    db.mkdir(parents=True)
    (db / "Assertions.json").write_text(json.dumps({"data": [{"storeAssertionRecords": [
        {"assertionDetails": {"assertionDetailsModeIdentifier": "com.apple.donotdisturb.mode.default"}}]}]}))
    res = si.focus_status(home=str(tmp_path))
    assert res.ok and res.data["active"] is True and res.data["mode"] == "Do Not Disturb"
    (db / "Assertions.json").write_text(json.dumps({"data": [{"storeAssertionRecords": []}]}))
    assert si.focus_status(home=str(tmp_path)).data["active"] is False


def test_focus_status_unreadable_is_unverified_not_a_guess(tmp_path):
    res = si.focus_status(home=str(tmp_path))
    assert res.ok and not res.verified and res.data["active"] is None
    (tmp_path / "Library" / "DoNotDisturb" / "DB").mkdir(parents=True)
    (tmp_path / "Library" / "DoNotDisturb" / "DB" / "Assertions.json").write_text("{not json")
    assert si.focus_status(home=str(tmp_path)).data["active"] is None


def test_lock_screen_runs_display_sleep_and_is_honest():
    fake = Fake(**{"pmset displaysleepnow": ""})
    res = si.lock_screen(fake)
    assert res.ok and not res.verified and fake.calls[-1] == ["pmset", "displaysleepnow"]
    assert "password" in res.detail.lower()
    bad = si.lock_screen(Fake(**{"pmset displaysleepnow": CommandResult(["pmset"], 1, "", "no")}))
    assert not bad.ok
