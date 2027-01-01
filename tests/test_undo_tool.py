"""The undo_last tool: only in the mutations branch, no `confirmed` argument (row 2365, H3)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jarvis.desktop_control import DesktopController  # noqa: E402
from jarvis.tools import build_control_tools  # noqa: E402
from test_desktop_control_undo import RichRunner  # noqa: E402


def tools_for(*, allow, confirm=None, wifi="On"):
    runner = RichRunner(volume=30, wifi_power=wifi)
    ctl = DesktopController(runner, sleep=lambda s: None)
    specs = {t.name: t for t in build_control_tools(ctl, allow_mutations=allow, confirm=confirm)}
    return ctl, runner, specs


def test_not_offered_in_the_read_only_registry():
    _ctl, _r, specs = tools_for(allow=False)
    assert "undo_last" not in specs


def test_has_no_confirmed_argument_for_the_model_to_set():
    _ctl, _r, specs = tools_for(allow=True)
    params = specs["undo_last"].parameters
    assert params["properties"] == {} and "confirmed" not in str(params)


def test_undoes_a_reversible_action():
    ctl, runner, specs = tools_for(allow=True, confirm=lambda a, d: True)
    specs["control_volume_set"].handler(level=80)
    assert runner.volume == 80
    out = specs["undo_last"].handler()
    assert "'outcome': 'verified'" in out and runner.volume == 30


def test_nothing_to_undo_and_irreversible_say_so():
    ctl, runner, specs = tools_for(allow=True, confirm=lambda a, d: True)
    assert "nothing to undo" in specs["undo_last"].handler().lower()
    ctl.close_window("Safari", "Docs", confirmed=True)
    assert "cannot be undone" in specs["undo_last"].handler().lower()


def test_wifi_undo_needs_the_ui_yes_the_model_cannot_give():
    ctl, runner, specs = tools_for(allow=True, confirm=lambda a, d: a != "undo_last")
    ctl.wifi_power(False, confirmed=True)
    out = specs["undo_last"].handler()
    assert "needs explicit user confirmation" in out and runner.wifi_power == "Off"
    ctl2, runner2, specs2 = tools_for(allow=True, confirm=lambda a, d: True)
    ctl2.wifi_power(False, confirmed=True)
    assert "'outcome': 'verified'" in specs2["undo_last"].handler() and runner2.wifi_power == "On"


def test_confirmed_undo_applies_only_to_the_entry_that_was_peeked():
    """F16: the entry that asked for the yes is the entry that is undone."""
    ctl, runner, specs = tools_for(allow=True, confirm=lambda a, d: True)
    ctl.wifi_power(False, confirmed=True)
    real_peek = ctl.peek_undo

    def peek_then_change():
        entry = real_peek()
        ctl.volume_set(80)  # a newer action lands between peek and the confirmed undo
        return entry

    ctl.peek_undo = peek_then_change  # type: ignore[method-assign]
    out = specs["undo_last"].handler()
    assert "changed" in out.lower()
    assert runner.wifi_power == "Off" and runner.volume == 80
