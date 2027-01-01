"""P3-05 (B-09): tier-0 read phrases answered without the LLM ("battery", "system info",
"what is using my CPU"). A fake runner or a fake reader answers every read; nothing here touches
the real machine, and nothing here may change it.
"""

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis.desktop_control import CommandResult, ControlResult  # noqa: E402
from jarvis.fast_path import FastPath  # noqa: E402

BOOTTIME = int(time.time()) - (3 * 86400 + 5 * 3600)  # the fake Mac booted 3 days and 5 hours ago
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

#: every command a tier-0 read is allowed to run; anything else would be a mutation or an app launch
READ_ONLY = (
    ("sw_vers",), ("sysctl", "-n"), ("vm_stat",), ("pmset", "-g", "batt"), ("ps", "-Ao"),
    ("route", "-n", "get"), ("networksetup", "-listallhardwareports"), ("networksetup", "-getairportnetwork"),
)


def read_only(argv) -> bool:
    return any(tuple(argv[:len(prefix)]) == prefix for prefix in READ_ONLY)


class Fake:
    """The same fake runner `test_system_info` uses: canned stdout, every argv recorded."""

    def __init__(self, **over):
        self.calls = []
        self.over = over

    def __call__(self, argv, timeout=20.0):
        argv = list(argv)
        self.calls.append(argv)
        for prefix, value in self.over.items():
            if " ".join(argv).startswith(prefix):
                return value if isinstance(value, CommandResult) else CommandResult(argv, 0, value)
        table = {
            "sw_vers": "ProductName:\t\tmacOS\nProductVersion:\t\t15.2\nBuildVersion:\t\t24C101\n",
            "sysctl -n kern.boottime": f"{{ sec = {BOOTTIME}, usec = 0 }} Mon Sep  9 03:46:40 2001\n",
            "sysctl -n hw.memsize": str(16 * 1024**3),
            "vm_stat": VM_STAT,
            "pmset -g batt": PMSET,
            "ps -Ao": PS,
            "route -n get": "   route to: default\n  interface: en0\n",
            "networksetup -listallhardwareports": "Hardware Port: Wi-Fi\nDevice: en0\n",
            "networksetup -getairportnetwork": "Current Wi-Fi Network: HomeNet\n",
        }
        for prefix, value in table.items():
            if " ".join(argv).startswith(prefix):
                return CommandResult(argv, 0, value)
        return CommandResult(argv, 1, "", "unknown command in fake")


def result(data, ok=True, verified=True):
    return ControlResult("system_info", ok, verified, "fake", data=data)


class Reader:
    """Fake tier-0 reader: one canned ControlResult per intent; records the intents asked for."""

    def __init__(self, **results):
        self.results = results
        self.calls = []

    def __call__(self, intent):
        self.calls.append(intent)
        return self.results.get(intent)


PROCESSES = {"processes": [
    {"pid": 411, "name": "Safari", "cpu_percent": 55.2, "mem_percent": 3.4},
    {"pid": 502, "name": "Google Chrome", "cpu_percent": 12.0, "mem_percent": 8.9},
    {"pid": 900, "name": "Xcode", "cpu_percent": 3.3, "mem_percent": 12.5},
    {"pid": 733, "name": "cfprefsd", "cpu_percent": 0.0, "mem_percent": 0.1},
]}
SYSINFO = {"os": "macOS 15.2 (24C101)", "uptime": "3 days, 5 hours",
           "cpu": {"cores": 8, "load_1m": 1.5, "busy_percent": 12.3},
           "memory": {"used_percent": 55.4}, "disk": {"free_gb": 300.0},
           "battery": None, "network": {"up": True, "ssid": "HomeNet", "interface": "en0"}}
CPU_TEXT = ("Most CPU right now: Safari at 55.2 percent, Google Chrome at 12 percent, "
            "and Xcode at 3.3 percent.")


# ---- the phrases ---------------------------------------------------------------------------


@pytest.mark.parametrize("text,intent,lang", [
    ("battery", "battery", "en"),
    ("Battery level", "battery", "en"),
    ("battery status", "battery", "en"),
    ("battery percentage", "battery", "en"),
    ("what's my battery at", "battery", "en"),
    ("what is the battery", "battery", "en"),
    ("how much battery is left", "battery", "en"),
    ("how much battery do I have", "battery", "en"),
    ("how much power is left", "battery", "en"),
    ("jarvis battery", "battery", "en"),
    ("battery kitni hai", "battery", "hi"),
    ("battery kitni bachi hai", "battery", "hi"),
    ("battery kitne percent hai", "battery", "hi"),
    ("बैटरी कितनी है", "battery", "hi"),
    ("बैटरी स्टेटस", "battery", "hi"),
    ("system info", "system_info", "en"),
    ("system information", "system_info", "en"),
    ("system status", "system_info", "en"),
    ("system report", "system_info", "en"),
    ("tell me the system status", "system_info", "en"),
    ("how is my mac doing", "system_info", "en"),
    ("how is the system running", "system_info", "en"),
    ("system ki jankari", "system_info", "hi"),
    ("system ka status", "system_info", "hi"),
    ("सिस्टम की जानकारी", "system_info", "hi"),
    ("सिस्टम कैसा चल रहा है", "system_info", "hi"),
    ("what is using my CPU", "cpu", "en"),
    ("what's using the cpu", "cpu", "en"),
    ("what is eating my cpu", "cpu", "en"),
    ("what is taking up the cpu", "cpu", "en"),
    ("what is taking cpu", "cpu", "en"),
    ("what is using cpu", "cpu", "en"),
    ("what is using all the cpu", "cpu", "en"),
    ("which app is using the cpu", "cpu", "en"),
    ("which processes are using my cpu", "cpu", "en"),
    ("what is my cpu usage", "cpu", "en"),
    ("cpu usage", "cpu", "en"),
    ("cpu load", "cpu", "en"),
    ("how much cpu am i using", "cpu", "en"),
    ("hey jarvis what's using my cpu", "cpu", "en"),
    ("cpu kya use kar raha hai", "cpu", "hi"),
    ("cpu kaun use kar raha hai", "cpu", "hi"),
    ("सीपीयू क्या इस्तेमाल कर रहा है", "cpu", "hi"),
])
def test_read_phrases_are_whole_utterance_matches(text, intent, lang):
    assert FastPath().classify(text) == (intent, lang)


@pytest.mark.parametrize("text", [
    # a question about the battery that needs a real answer is the model's job
    "battery life", "how do i improve battery life", "replace the battery", "battery is dead",
    "my battery", "battery level of my iphone", "how much battery does the iphone have",
    # ditto for the system: updates, meetings, and anything with extra words
    "system update", "update the system", "system info for the meeting", "the system is down",
    # and a CPU question with a condition or a different target is not the whole phrase
    "what is using my cpu in docker", "cpu temperature", "why is my cpu so hot", "is my cpu fast",
    "what is using my cpu right now in chrome",
])
def test_anything_more_than_the_exact_phrase_goes_to_the_llm(text):
    p = FastPath()
    assert p.classify(text) is None
    assert p.handle(text) is None


# ---- battery -------------------------------------------------------------------------------


def test_battery_charging_is_spoken_from_the_injected_read():
    reader = Reader(battery=result({"battery": {"percent": 64, "charging": True, "source": "AC Power"}}))
    hit = FastPath(system_reader=reader).handle("Battery level")
    assert hit.intent == "battery" and hit.lang == "en"
    assert hit.reply == "Battery is at 64% and charging."
    assert not hit.acted
    assert reader.calls == ["battery"]


def test_battery_discharging_is_spoken_from_the_injected_read():
    reader = Reader(battery=result({"battery": {"percent": 41, "charging": False, "source": "Battery Power"}}))
    hit = FastPath(system_reader=reader).handle("how much battery is left")
    assert hit.reply == "Battery is at 41%, running on battery power."


def test_battery_reply_in_hindi_never_says_a_bare_digit():
    reader = Reader(battery=result({"battery": {"percent": 41, "charging": False, "source": "Battery Power"}}))
    hit = FastPath(system_reader=reader).handle("battery kitni hai")
    assert hit.lang == "hi" and "बैटरी" in hit.reply and "प्रतिशत" in hit.reply
    assert "41" not in hit.reply and "%" not in hit.reply


def test_a_desktop_mac_with_no_battery_is_said_as_such():
    # pmset answered (it named a power source) but reports no battery: that is a fact, not a failure
    reader = Reader(battery=result({"battery": {"percent": None, "charging": None, "source": "AC Power"}}))
    hit = FastPath(system_reader=reader).handle("battery")
    assert hit.reply == "This Mac has no battery."
    hi = FastPath(system_reader=reader).handle("बैटरी कितनी है")
    assert hi.lang == "hi" and "बैटरी नहीं है" in hi.reply


@pytest.mark.parametrize("data", [
    {"battery": None},
    {"battery": {"percent": None, "charging": None}},
    {"battery": {"percent": 130, "charging": False}},
    {"battery": {"percent": -1, "charging": False}},
    {"battery": {"percent": float("nan"), "charging": False}},
    {"battery": {"percent": True, "charging": False}},
    {},
])
def test_an_unreadable_battery_says_so_instead_of_guessing(data):
    hit = FastPath(system_reader=Reader(battery=result(data))).handle("battery", duration_s=1.0)
    assert hit is not None and hit.intent == "battery"
    assert "could not read a battery" in hit.reply


# ---- cpu -----------------------------------------------------------------------------------


def test_cpu_reply_names_the_busiest_three_without_command_lines():
    hit = FastPath(system_reader=Reader(cpu=result(PROCESSES))).handle("what is using my CPU")
    assert hit.intent == "cpu" and hit.reply == CPU_TEXT
    assert "/" not in hit.reply  # names only, never a command line (a path can hold a secret)
    assert "cfprefsd" not in hit.reply  # the fourth busiest is left out


def test_cpu_rows_are_sorted_here_even_if_the_probe_was_not():
    shuffled = {"processes": list(reversed(PROCESSES["processes"]))}
    hit = FastPath(system_reader=Reader(cpu=result(shuffled))).handle("cpu usage")
    assert hit.reply == CPU_TEXT


def test_an_idle_cpu_is_said_plainly():
    rows = {"processes": [{"pid": 1, "name": "launchd", "cpu_percent": 0.0, "mem_percent": 0.1}]}
    hit = FastPath(system_reader=Reader(cpu=result(rows))).handle("cpu usage")
    assert hit.reply == "The CPU is basically idle right now."


def test_two_busy_processes_are_joined_naturally():
    rows = {"processes": [{"pid": 1, "name": "Safari", "cpu_percent": 30.0},
                          {"pid": 2, "name": "Xcode", "cpu_percent": 20.0}]}
    hit = FastPath(system_reader=Reader(cpu=result(rows))).handle("cpu usage")
    assert hit.reply == "Most CPU right now: Safari at 30 percent and Xcode at 20 percent."


def test_cpu_reply_in_hindi_uses_hindi_numbers():
    hit = FastPath(system_reader=Reader(cpu=result(PROCESSES))).handle("cpu kya use kar raha hai")
    assert hit.lang == "hi" and "सीपीयू" in hit.reply and "प्रतिशत" in hit.reply
    assert "55" not in hit.reply


def test_damaged_process_rows_never_become_nan_or_a_fake_name():
    junk = {"processes": [
        {"pid": 1, "name": "", "cpu_percent": 90.0},
        {"pid": 2, "name": "ghost", "cpu_percent": "nan"},
        {"pid": 3, "name": "floatnan", "cpu_percent": float("nan")},
        {"pid": 4, "name": "bool", "cpu_percent": True},
        "junk",
    ]}
    assert FastPath(system_reader=Reader(cpu=result(junk))).handle("cpu usage") is None
    partly = {"processes": [{"pid": 2, "name": "ghost", "cpu_percent": "nan"},
                            {"pid": 5, "name": "Safari", "cpu_percent": 7.5}]}
    hit = FastPath(system_reader=Reader(cpu=result(partly))).handle("cpu usage")
    assert hit.reply == "Most CPU right now: Safari at 7.5 percent."


# ---- system info ---------------------------------------------------------------------------


def test_system_info_reply_is_one_short_sentence():
    hit = FastPath(system_reader=Reader(system_info=result(SYSINFO))).handle("system info")
    assert hit.intent == "system_info"
    assert hit.reply == ("macOS 15.2 (24C101); up 3 days, 5 hours; CPU about 12.3% busy; "
                         "memory 55.4% used; 300 GB free on disk.")


def test_hindi_system_info_uses_hindi_numbers():
    hit = FastPath(system_reader=Reader(system_info=result(SYSINFO))).handle("सिस्टम की जानकारी")
    assert hit.lang == "hi" and "मेमोरी" in hit.reply and "डिस्क" in hit.reply
    assert "55" not in hit.reply and "300" not in hit.reply


def test_system_info_with_nothing_readable_leaves_the_turn_to_the_llm():
    assert FastPath(system_reader=Reader(system_info=result({}))).handle("system info") is None
    lonely_disk = {"os": None, "uptime": None, "cpu": None, "memory": None, "disk": {"free_gb": 637.1}}
    assert FastPath(system_reader=Reader(system_info=result(lonely_disk))).handle("system info") is None


def test_a_partly_read_system_still_answers_with_what_it_has():
    partly = {"os": "macOS 15.2 (24C101)", "uptime": None, "cpu": None, "memory": None,
              "disk": {"free_gb": 300.0}, "battery": None}
    hit = FastPath(system_reader=Reader(system_info=result(partly, verified=False))).handle("system info")
    assert hit.reply == "macOS 15.2 (24C101); 300 GB free on disk."


# ---- failure is "not handled", never a guess or a crash ------------------------------------


@pytest.mark.parametrize("intent_text", [("battery", "battery"), ("system info", "system_info"),
                                         ("what is using my cpu", "cpu")])
def test_a_failed_read_leaves_the_turn_to_the_llm(intent_text):
    text, intent = intent_text
    failed = ControlResult(intent, False, False, "nope")
    p = FastPath(system_reader=Reader(**{intent: failed}))
    assert p.handle(text) is None


def test_a_reader_that_returns_junk_is_not_handled_either():
    class Junk:
        def __call__(self, intent):
            return object()

    assert FastPath(system_reader=Junk(), logger=lambda m: None).handle("battery") is None


def test_a_broken_reader_logs_the_type_and_returns_none():
    def reader(intent):
        raise RuntimeError("secret detail")

    log = []
    assert FastPath(system_reader=reader, logger=log.append).handle("battery") is None
    assert log and "RuntimeError" in log[0] and "secret" not in log[0]


def test_a_dead_command_runner_falls_back_to_the_llm_and_never_raises():
    class Dead:
        def __init__(self):
            self.calls = []

        def __call__(self, argv, timeout=20.0):
            self.calls.append(list(argv))
            return CommandResult(list(argv), 1, "", "no such command")

    dead = Dead()
    p = FastPath(system_runner=dead, logger=lambda m: None)
    battery = p.handle("battery")
    assert battery is not None and "could not read a battery" in battery.reply  # honest, no model
    assert p.handle("system info") is None  # disk alone is not a system report
    assert p.handle("what is using my cpu") is None
    assert dead.calls and all(read_only(argv) for argv in dead.calls)


def test_a_runner_that_raises_is_one_missing_read_not_a_crash():
    def boom(argv, timeout=20.0):
        raise OSError("no subprocess")

    p = FastPath(system_runner=boom, logger=lambda m: None)
    assert p.handle("system info") is None
    assert p.handle("what is using my cpu") is None


# ---- it must never mutate ------------------------------------------------------------------


class _NoTouch:
    """Any attribute read is a failure: a tier-0 read has no business with the desktop controller."""

    def __getattr__(self, name):
        raise AssertionError(f"a tier-0 read touched the desktop controller ({name})")


def _no_confirm(action, detail):
    raise AssertionError("a tier-0 read must never open a confirmation dialog")


def test_reads_never_touch_the_controller_or_the_confirm_dialog():
    reader = Reader(battery=result({"battery": {"percent": 50, "charging": False}}),
                    cpu=result(PROCESSES), system_info=result(SYSINFO))
    p = FastPath(system_reader=reader, controller=_NoTouch(), confirm=_no_confirm)
    for text in ("battery", "system info", "what is using my cpu"):
        assert p.handle(text) is not None
    assert reader.calls == ["battery", "system_info", "cpu"]


def test_the_real_tier0_probes_answer_from_a_fake_runner_and_run_read_only_commands():
    fake = Fake()
    p = FastPath(system_runner=fake)
    battery = p.handle("battery", duration_s=1.0)
    assert battery.reply == "Battery is at 87%, running on battery power."
    cpu = p.handle("what is using my cpu")
    assert cpu.reply == CPU_TEXT
    system = p.handle("system info")
    assert system.reply.startswith("macOS 15.2 (24C101)")
    assert "up 3 days, 5 hours" in system.reply
    assert "memory" in system.reply and "GB free on disk" in system.reply
    assert fake.calls
    assert all(read_only(argv) for argv in fake.calls), [a for a in fake.calls if not read_only(a)]
    flat = " ".join(" ".join(argv) for argv in fake.calls)
    for mutation in ("displaysleepnow", "osascript", "dark mode", "defaults write", "shutdown"):
        assert mutation not in flat


# ---- the usual fast-path gates still apply -------------------------------------------------


def test_a_one_word_read_needs_a_minimum_clip_like_any_other_command():
    reader = Reader(battery=result({"battery": {"percent": 50, "charging": False}}), cpu=result(PROCESSES))
    p = FastPath(system_reader=reader)
    assert p.handle("battery", duration_s=0.05) is None
    assert p.handle("battery", duration_s=0.6, confidence=0.1) is None
    assert p.handle("battery", duration_s=0.6, confidence=0.9).intent == "battery"
    assert p.handle("what is using my cpu", duration_s=0.1).intent == "cpu"  # a full sentence is not gated


def test_commands_off_sends_the_reads_to_the_llm():
    p = FastPath(commands=False)
    for text in ("battery", "system info", "what is using my cpu"):
        assert p.classify(text) is None
    assert p.classify("what time is it") is None


def test_from_config_has_the_reads_on_when_the_fast_path_is_on():
    assert FastPath.from_config({"fast_path": {"enabled": False}}) is None
    p = FastPath.from_config({"fast_path": {"enabled": True}})
    assert p.classify("battery") == ("battery", "en")
    assert p.classify("system info") == ("system_info", "en")
    assert p.classify("what is using my cpu") == ("cpu", "en")
