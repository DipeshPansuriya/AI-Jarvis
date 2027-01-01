"""Splash unload/restore with an injected runner (never touches the real app)."""

import subprocess

from jarvis.haru.splash import SplashController


def _result(args, code=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(args, code, stdout, stderr)


def test_stop_unloads_splash_and_restores():
    calls = []
    state = {"pgrep_calls": 0}

    def runner(args, timeout_s=10.0):
        calls.append(args)
        if args[0] == "pgrep":
            state["pgrep_calls"] += 1
            # The first probe finds the app; every later probe (after the quit)
            # finds nothing, which is what the stop loop waits for.
            return _result(args, 0, "123\n" if state["pgrep_calls"] == 1 else "")
        return _result(args)

    ports = {"open": True}

    def port_open(_port):
        ports["open"] = False
        return False

    controller = SplashController(
        action="quit",
        runner=runner,
        port_open=port_open,
        sleep=lambda _seconds: None,
    )
    result = controller.stop()
    assert result.ok is True
    assert any("tell application \"Splash\" to quit" in " ".join(call) for call in calls)
    # Restore after the session.

    opened = {"value": False}

    def port_open_after_restore(_port):
        return opened["value"]

    controller2 = SplashController(
        action="quit",
        runner=runner,
        port_open=port_open_after_restore,
        sleep=lambda _seconds: None,
    )
    def restore_runner(args, timeout_s=10.0):
        result = runner(args, timeout_s=timeout_s)
        if args[:2] == ["open", "-a"]:
            opened["value"] = True
        return result

    controller2 = SplashController(
        action="quit",
        runner=restore_runner,
        port_open=port_open_after_restore,
        sleep=lambda _seconds: None,
    )
    restored = controller2.restore()
    assert restored.ok is True
    assert any(call[:2] == ["open", "-a"] for call in calls)


def test_none_action_touches_nothing():
    calls = []

    def runner(args, timeout_s=10.0):
        calls.append(args)
        return _result(args)

    controller = SplashController(action="none", runner=runner, port_open=lambda _p: True)
    assert controller.stop().ok is True
    assert controller.restore().ok is True
    assert calls == []


def test_stop_reports_failure_when_splash_stays_up():
    def runner(args, timeout_s=10.0):
        if args[0] == "pgrep":
            return _result(args, 0, "123\n")
        return _result(args)

    controller = SplashController(
        action="quit",
        runner=runner,
        port_open=lambda _p: True,
        sleep=lambda _seconds: None,
    )
    result = controller.stop()
    assert result.ok is False
    assert "did not stop" in result.message


def test_restore_reports_missing_app():
    controller = SplashController(
        action="quit",
        relaunch=True,
        app_path="/nonexistent/Splash.app",
        runner=lambda args, timeout_s=10.0: _result(args),
        port_open=lambda _p: False,
    )
    result = controller.restore()
    assert result.ok is False
    assert "not found" in result.message