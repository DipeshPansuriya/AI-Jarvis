"""Tests for desktop control with a fake command runner (no real OS changes)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis.desktop_control import (  # noqa: E402
    CommandResult,
    DesktopController,
)


class FakeRunner:
    def __init__(self, windows=None, volume=30, brightness=0.4, wifi_power="On", pmset=None):
        self.windows = list(windows or [("Safari", "Docs"), ("Mail", "Inbox")])
        self.volume = volume
        self.brightness = brightness
        self.wifi_power = wifi_power
        self.calls: list[list[str]] = []
        self.pmset = pmset or {
            "ps": "Now drawing from 'Battery Power'\nCurrent Power Source: Battery\n",
            "batt": "Now drawing from 'Battery Power'\n87%; 3:12 remaining remaining\n",
        }

    def __call__(self, argv, timeout=20.0):
        argv = list(argv)
        self.calls.append(argv)
        if argv[:2] == ["brightness", "set"]:
            self.brightness = int(argv[2]) / 100.0
            return CommandResult(argv, 0, "")
        if argv[:1] == ["brightness"]:
            return CommandResult(argv, 0, str(self.brightness))
        if argv[:2] == ["networksetup", "-setairportpower"]:
            self.wifi_power = "On" if argv[-1] == "on" else "Off"
            return CommandResult(argv, 0, "")
        if argv[:2] == ["networksetup", "-getairportpower"]:
            return CommandResult(argv, 0, f"Wi-Fi Power: {self.wifi_power}")
        if argv[:3] == ["pmset", "-g", "ps"]:
            return CommandResult(argv, 0, self.pmset["ps"])
        if argv[:3] == ["pmset", "-g", "batt"]:
            return CommandResult(argv, 0, self.pmset["batt"])
        if argv[:2] == ["osascript", "-e"]:
            script = argv[2]
            if "get windows" in script:
                return CommandResult(argv, 0, "\n".join(f"{a}\t{t}" for a, t in self.windows))
            if "close window" in script:
                # tell application "X" to close window "Y"
                app = script.split('"')[1]
                title = script.split('"')[3]
                self.windows = [(a, t) for a, t in self.windows if not (a == app and t == title)]
                return CommandResult(argv, 0, "")
            if "keystroke" in script:
                return CommandResult(argv, 0, "")
            if "get name of first application process" in script:
                return CommandResult(argv, 0, "Safari")
            if "get volume settings" in script:
                return CommandResult(argv, 0, f"output volume {self.volume}, {self.volume} output device")
            if "set volume" in script:
                self.volume = int(script.split("output volume")[-1])
                return CommandResult(argv, 0, "")
            return CommandResult(argv, 0, "")
        if argv[:1] == ["pmset", "sleepnow"]:
            return CommandResult(argv, 0, "")
        return CommandResult(argv, 0, "")


def test_list_windows_parses_and_verifies():
    controller = DesktopController(FakeRunner())
    result = controller.list_windows()
    assert result.ok and result.verified
    assert "Safari :: Docs" in result.detail
    assert any("Safari" in e for e in result.evidence)


def test_list_windows_reports_permission_failure():
    def runner(argv, timeout=20):
        return CommandResult(argv, 1, stderr="Not authorized to send Apple events")

    result = DesktopController(runner).list_windows()
    assert not result.ok
    assert "Accessibility" in result.detail


def test_focus_window_verifies_by_rereading():
    controller = DesktopController(FakeRunner())
    result = controller.focus_window("Safari", "Docs")
    assert result.ok and result.verified
    assert any("AXRaise" in " ".join(call) for call in controller.runner.calls)
    missing = controller.focus_window("Safari", "Missing")
    assert not missing.ok
    assert "could not verify" in missing.detail


def test_close_window_requires_confirmation_then_verifies_absence():
    runner = FakeRunner()
    controller = DesktopController(runner)
    blocked = controller.close_window("Safari", "Docs")
    assert blocked.cancelled and not blocked.ok
    assert not any("close window" in " ".join(call) for call in runner.calls)

    done = controller.close_window("Safari", "Docs", confirmed=True)
    assert done.ok and done.verified
    assert ("Safari", "Docs") not in runner.windows


def test_close_window_requires_a_title():
    runner = FakeRunner()
    result = DesktopController(runner).close_window("Safari", "", confirmed=True)
    assert not result.ok
    assert "title is required" in result.detail
    assert not any("close window" in " ".join(call) for call in runner.calls)


def test_hotkey_requires_confirmation_and_is_not_marked_observable():
    runner = FakeRunner()
    controller = DesktopController(runner)
    blocked = controller.send_hotkey("cmd+c")
    assert blocked.cancelled
    assert not any("keystroke" in " ".join(call) for call in runner.calls)

    result = controller.send_hotkey("cmd+c", app="Safari", confirmed=True)
    assert result.ok
    assert result.verified is False  # keystroke effect is not observable
    assert "not observable" in result.detail
    assert any("keystroke" in " ".join(call) for call in runner.calls)


def test_hotkey_rejects_unknown_modifier_and_injection():
    runner = FakeRunner()
    controller = DesktopController(runner)
    bad = controller.send_hotkey("bogus+c", confirmed=True)
    assert not bad.ok and "unknown modifier" in bad.detail
    inject = controller.focus_window('Safari"; do shell script "true', "Docs")
    assert not inject.ok
    assert not any("osascript" in call[:2] for call in runner.calls)


def test_volume_set_verifies_by_reread():
    runner = FakeRunner(volume=30)
    controller = DesktopController(runner)
    assert controller.volume_get().detail == "output volume 30%"
    changed = controller.volume_set(42)
    assert changed.ok and changed.verified
    assert "42%" in changed.detail
    assert runner.volume == 42
    assert controller.volume_set(101).ok is False
    assert not any("set volume" in " ".join(call) for call in runner.calls[-1:])


def test_brightness_set_and_get_with_fake_tool():
    runner = FakeRunner(brightness=0.4)
    controller = DesktopController(runner)
    assert "40%" in controller.brightness_get().detail
    changed = controller.brightness_set(75)
    assert changed.ok and changed.verified
    assert "75%" in changed.detail


def test_brightness_unavailable_without_binary(monkeypatch):
    from jarvis import desktop_control

    monkeypatch.setattr(desktop_control.shutil, "which", lambda name: None)
    controller = DesktopController()  # default runner; never calls a missing binary
    result = controller.brightness_get()
    assert not result.ok
    assert "not installed" in result.detail
    assert "Nothing was changed" in result.detail


def _wifi_runner(device="en1", network="Current Wi-Fi Network: Home Net 5G"):
    runner = FakeRunner()

    def run(argv, timeout=20):
        argv = list(argv)
        if argv[:2] == ["networksetup", "-listallhardwareports"]:
            return CommandResult(argv, 0, "Hardware Port: Ethernet\nDevice: en5\n\n"
                                          f"Hardware Port: Wi-Fi\nDevice: {device}\nEthernet Address: aa\n")
        if argv[:2] == ["networksetup", "-getairportnetwork"]:
            assert argv[2] == device
            return CommandResult(argv, 0, network)
        return runner(argv, timeout)

    return run, runner


def test_wifi_status_uses_networksetup_and_parses_ssid_with_spaces():
    run, _ = _wifi_runner()
    status = DesktopController(run).wifi_status()
    assert status.ok and "Home Net 5G" in status.detail and "en1" in status.detail


def test_wifi_status_not_connected_and_garbage_are_clean():
    run, _ = _wifi_runner(network="You are not associated with an AirPort network.")
    assert "not connected" in DesktopController(run).wifi_status().detail
    run, _ = _wifi_runner(network="Error: something odd\x00 <script>")
    assert DesktopController(run).wifi_status().ok is False


def test_wifi_never_calls_airport_binary_and_power_needs_confirmation(monkeypatch):
    run, runner = _wifi_runner()
    seen = []

    def spy(argv, timeout=20):
        seen.append(list(argv))
        return run(argv, timeout)

    controller = DesktopController(spy)
    controller.wifi_status()
    assert not any("airport" in a[0] for a in seen)
    blocked = controller.wifi_power(False)
    assert blocked.cancelled
    assert not any("-setairportpower" in call[:2] for call in seen)
    done = controller.wifi_power(False, confirmed=True)
    assert done.ok and done.verified and runner.wifi_power == "Off"
    assert ["networksetup", "-setairportpower", "en1", "off"] in seen  # detected device, not en0


def test_power_status_parses_and_sleep_requires_confirmation():
    runner = FakeRunner(
        pmset={
            "ps": "Now drawing from 'AC Power'\nCurrent Power Source: AC Power\n",
            "batt": "Now drawing from 'AC Power'\n80%; 1:30 remaining remaining\n",
        }
    )
    controller = DesktopController(runner)
    status = controller.power_status()
    assert status.ok and "AC Power" in status.detail and "80%" in status.detail

    blocked = controller.sleep()
    assert blocked.cancelled
    done = controller.sleep(confirmed=True)
    assert done.ok and done.verified is False
    assert "not observable" in done.detail


def test_control_result_is_json_friendly():
    result = DesktopController(FakeRunner()).volume_get()
    payload = result.as_dict()
    assert payload["action"] == "volume_get"
    assert payload["ok"] is True
    assert isinstance(payload["evidence"], list)

def test_hotkey_single_key_injection_is_rejected():
    runner = FakeRunner()
    controller = DesktopController(runner)
    for hostile in ('a" & (do shell script "id") & "', 'x"y', "ab", "\\", "", "+", "cmd+", 'cmd+a"b'):
        result = controller.send_hotkey(hostile, confirmed=True)
        assert not result.ok, hostile
    assert not any("osascript" in call[0] for call in runner.calls)


def test_hotkey_without_modifier_has_no_empty_using_and_special_keys_use_key_code():
    runner = FakeRunner()
    controller = DesktopController(runner)
    assert controller.send_hotkey("a", confirmed=True).ok
    assert controller.send_hotkey("return", confirmed=True).ok
    assert controller.send_hotkey("cmd+tab", confirmed=True).ok
    joined = "\n".join(" ".join(c) for c in runner.calls)
    assert 'using \n' not in joined and 'using""' not in joined
    assert 'keystroke "a"\n' in joined
    assert "key code 36" in joined and 'keystroke "return"' not in joined
    assert "key code 48 using {command down}" in joined


def test_hotkey_bad_app_name_is_a_clean_failure():
    controller = DesktopController(FakeRunner())
    result = controller.send_hotkey("cmd+c", app='Safari"; do shell script "x', confirmed=True)
    assert not result.ok
