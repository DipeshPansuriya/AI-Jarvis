"""Hostile input for the tier-0 reads in ``system_info``: every probe answer is a fake runner's string.

The contract this file pins: a read either gives a real, finite value or it leaves the field empty and says
so. It never puts ``NaN``/``Infinity`` (invalid JSON), a negative percentage or an impossible battery charge
into the answer, and a hostile SSID/assertion file cannot break a line of the detail.
"""

import json

import pytest

from jarvis import system_info as si
from jarvis.desktop_control import CommandResult

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               50000.
Pages active:                            400000.
Pages inactive:                          300000.
Pages wired down:                        200000.
Pages occupied by compressor:            100000.
"""


class Fake:
    """A runner that answers by the first words of argv; ``over`` wins over the table."""

    def __init__(self, **over):
        self.calls = []
        self.over = over

    def __call__(self, argv, timeout=20.0):
        argv = list(argv)
        self.calls.append(argv)
        for key, value in self.over.items():
            if " ".join(argv).startswith(key):
                return value if isinstance(value, CommandResult) else CommandResult(argv, 0, value)
        table = {
            "sw_vers": "ProductName:\t\tmacOS\nProductVersion:\t\t15.2\nBuildVersion:\t\t24C101\n",
            "sysctl -n kern.boottime": "{ sec = 1000000000, usec = 0 } Mon Sep  9 03:46:40 2001\n",
            "sysctl -n hw.memsize": str(16 * 1024**3),
            "vm_stat": VM_STAT,
            "pmset -g batt": "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t87%; discharging; 3:12\n",
            "ps -Ao": " 1 0.5 0.1 /sbin/launchd\n 411 55.2 3.4 /Applications/Safari.app/Contents/MacOS/Safari\n",
            "route -n get": "   route to: default\n  interface: en0\n",
            "networksetup -listallhardwareports": "Hardware Port: Wi-Fi\nDevice: en0\n",
            "networksetup -getairportnetwork": "Current Wi-Fi Network: HomeNet\n",
        }
        for key, value in table.items():
            if " ".join(argv).startswith(key):
                return CommandResult(argv, 0, value)
        return CommandResult(argv, 1, "", "unknown command in fake")


NOW = 1000000000 + 3 * 86400


def info(**over):
    return si.system_info(Fake(**over), clock=lambda: NOW, load_avg=lambda: (1.5, 1.0, 0.5),
                          disk_usage=lambda p: (500 * 10**9, 200 * 10**9, 300 * 10**9), cpu_count=lambda: 8)


def plain(text: str) -> bool:
    return all(ch.isprintable() for ch in text)


# ---------------------------------------------------------------- numbers


def test_non_finite_process_numbers_never_reach_the_payload():
    fake = Fake(**{"ps -Ao": " 42 nan 3.5 /x\n 43 inf 0.1 /y\n 44 -5 1e400 /z\n 45 12.5 2.0 /ok\n"})
    res = si.top_processes(fake, by="cpu", limit=5)
    assert res.ok
    rows = res.data["processes"]
    assert rows and all(isinstance(r["cpu_percent"], float) and r["cpu_percent"] >= 0 for r in rows)
    assert all(isinstance(r["mem_percent"], float) and r["mem_percent"] >= 0 for r in rows)
    json.dumps(res.data, allow_nan=False)  # NaN/Infinity would be invalid JSON for every consumer
    assert "nan" not in res.detail.casefold() and "inf" not in res.detail.casefold()


def test_a_nan_process_line_cannot_report_the_cpu_as_fully_busy():
    fake = Fake(**{"ps -Ao": " 1 nan 0.1 /x\n"})
    cpu = info(**{"ps -Ao": fake.over["ps -Ao"]}).data["cpu"]
    assert cpu["busy_percent"] == 0.0


@pytest.mark.parametrize("raw, percent", [("999%", None), ("101%", None), ("100%", 100), ("0%", 0), ("87%", 87)])
def test_an_impossible_battery_percentage_is_not_reported(raw, percent):
    res = info(**{"pmset -g batt": f"Now drawing from 'Battery Power'\n -Internal-0 (id=1)\t{raw}; discharging;\n"})
    assert res.data["battery"]["percent"] == percent
    if percent is None:
        assert "999%" not in res.detail and "101%" not in res.detail


def test_a_battery_with_no_percentage_at_all_is_still_read():
    res = info(**{"pmset -g batt": "Now drawing from 'AC Power'\n"})
    assert res.data["battery"] == {"percent": None, "charging": None, "source": "AC Power"}


def test_hostile_memory_numbers_are_clamped_or_empty_never_huge():
    zero_page = Fake(**{"vm_stat": "page size of 0 bytes\nPages active: 1\n"})
    memory = si.system_info(zero_page, clock=lambda: NOW, load_avg=lambda: (0, 0, 0),
                            disk_usage=lambda p: (1, 1, 0), cpu_count=lambda: 1).data["memory"]
    assert memory["used_percent"] == 0.0  # a zero page size cannot invent usage (and never divides by zero)
    huge = Fake(**{"vm_stat": "page size of 16384 bytes\nPages active: 999999999999999999999\n"
                              "Pages wired down: 999999999999999999999\n",
                   "sysctl -n hw.memsize": str(16 * 1024**3)})
    memory = si.system_info(huge, clock=lambda: NOW, load_avg=lambda: (0, 0, 0),
                            disk_usage=lambda p: (1, 1, 0), cpu_count=lambda: 1).data["memory"]
    assert memory["used_percent"] == 100.0 and memory["used_gb"] == memory["total_gb"]


def test_memsize_zero_or_garbage_is_no_reading():
    for bad in ("0", "NaN", "-5", "9" * 40):
        res = info(**{"sysctl -n hw.memsize": bad})
        if bad == "9" * 40:
            assert res.data["memory"]["total_gb"] > 0
        else:
            assert res.data["memory"] is None


def test_a_boottime_in_the_future_is_not_a_negative_uptime():
    res = info(**{"sysctl -n kern.boottime": "{ sec = 999999999999, usec = 0 }\n"})
    assert res.data["uptime_seconds"] is None and res.data["uptime"] is None
    assert "could not read: uptime" in res.detail and not res.verified


# ---------------------------------------------------------------- strings


def test_a_hostile_ssid_is_printed_but_never_controls_the_screen():
    res = info(**{"networksetup -getairportnetwork":
                  "Current Wi-Fi Network: Cafe\x1b[2J\rEvil\nsecond line\n"})
    ssid = res.data["network"]["ssid"]
    assert ssid and plain(ssid) and "\n" not in res.detail and "\x1b" not in json.dumps(res.data)


def test_a_hostile_os_name_stays_on_one_line():
    res = info(**{"sw_vers": "ProductName:\tmacOS\nProductVersion:\t15.2\nProductName:\t<b>Evil</b>\n"})
    assert res.data["os"].startswith("macOS 15.2") and plain(res.data["os"])


def test_focus_status_survives_a_huge_or_wrong_shaped_assertions_file(tmp_path):
    db = tmp_path / "Library" / "DoNotDisturb" / "DB"
    db.mkdir(parents=True)
    (db / "Assertions.json").write_text('{"data": [{"storeAssertionRecords": [' + "9," * 300_000 + "9]}]}")
    assert si.focus_status(home=str(tmp_path)).data["active"] is None  # truncated/invalid -> unverified
    (db / "Assertions.json").write_text(json.dumps({"data": [{"storeAssertionRecords": [1, 2, 3]}]}))
    res = si.focus_status(home=str(tmp_path))
    assert res.ok and res.data["active"] is True and plain(res.data["mode"])
    (db / "Assertions.json").write_text(json.dumps({"data": [{"storeAssertionRecords": [
        {"assertionDetails": {"assertionDetailsModeIdentifier": {"nested": "x"}}}]}]}))
    assert si.focus_status(home=str(tmp_path)).ok
    (db / "Assertions.json").unlink()
    (db / "Assertions.json").mkdir()  # a directory where the file belongs
    assert si.focus_status(home=str(tmp_path)).data["active"] is None


def test_lock_screen_is_honest_even_when_the_status_probe_is_empty_or_noisy():
    empty = si.lock_screen(Fake(**{"sysadminctl -screenLock": "", "pmset displaysleepnow": ""}))
    assert empty.data["locks_immediately"] is None and empty.ok
    noisy = si.lock_screen(Fake(**{"sysadminctl -screenLock": "immediate\n<script>\n",
                                   "pmset displaysleepnow": ""}))
    assert noisy.data["locks_immediately"] is True and plain(noisy.detail)


def test_system_info_payload_is_json_safe_for_every_hostile_probe():
    res = info(**{"ps -Ao": " 1 nan inf /x\n", "pmset -g batt": "Now drawing from 'Battery Power'\n 999%;\n",
                  "vm_stat": "page size of 1 bytes\nPages active: -3\n", "networksetup -getairportnetwork":
                  "Current Wi-Fi Network: \x00\x1b\n"})
    json.dumps(res.data, allow_nan=False)
    assert res.ok
