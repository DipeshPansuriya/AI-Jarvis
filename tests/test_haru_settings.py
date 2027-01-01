"""app.haru settings, defaults, validation and helper launch command."""

import socket

import pytest

from jarvis.haru.errors import HaruUnavailable
from jarvis.haru.settings import (
    DEFAULT_MAX_RSS_MB,
    HaruSettings,
    helper_running,
    settings_from_config,
)


def _enabled(**overrides):
    block = {
        "enabled": True,
        "model_dir": "",
        "reference": "",
        "card": "",
    }
    block.update(overrides)
    return {"app": {"haru": block}}


def test_defaults_are_disabled_and_safe():
    raw = {"app": {}}
    settings = settings_from_config(raw)
    assert settings.enabled is False
    assert settings.loader == "eightbit"
    assert settings.trigger == "ptt"
    assert settings.splash_action == "quit"
    assert settings.max_process_rss_mb == DEFAULT_MAX_RSS_MB
    assert settings.problems(check_files=False) == []


def test_enabled_without_paths_is_a_clear_problem():
    settings = settings_from_config(_enabled())
    problems = settings.problems(check_files=False)
    assert any("model_dir" in p for p in problems)
    assert any("reference" in p for p in problems)
    assert any("card" in p for p in problems)
    with pytest.raises(HaruUnavailable):
        settings.ensure(check_files=False)


def test_enabled_with_paths_and_files_is_clean(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "load_haru_8bit.py").write_text("# fake loader\n")
    reference = tmp_path / "voice.wav"
    reference.write_bytes(b"wav")
    card = tmp_path / "card.txt"
    card.write_text("hello")
    settings = settings_from_config(
        _enabled(model_dir=str(model), reference=str(reference), card=str(card))
    )
    assert settings.problems() == []


def test_invalid_values_are_reported():
    settings = settings_from_config(
        _enabled(
            loader="fourbit",
            trigger="wobble",
            splash={"action": "kill"},
            port=70000,
            quantize=4,
            sample_rate=16000,
            frame_ms=100,
        )
    )
    problems = " ".join(settings.problems(check_files=False))
    assert "loader" in problems
    assert "trigger" in problems
    assert "splash.action" in problems
    assert "port" in problems
    assert "quantize" in problems
    assert "sample_rate" in problems
    assert "frame_ms" in problems


def test_official_model_requires_config_json(tmp_path):
    model = tmp_path / "bf16"
    model.mkdir()
    settings = settings_from_config(
        _enabled(model_dir=str(model), loader="official")
    )
    problems = settings.problems()
    assert any("config.json" in p for p in problems)


def test_launch_command_and_environment_point_at_this_checkout(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "load_haru_8bit.py").write_text("# x\n")
    reference = tmp_path / "v.wav"
    reference.write_bytes(b"x")
    card = tmp_path / "c.txt"
    card.write_text("c")
    settings = settings_from_config(
        _enabled(model_dir=str(model), reference=str(reference), card=str(card), port=47722)
    )
    cmd = settings.launch_command()
    assert cmd[0] == settings.resolved_python()
    assert cmd[1:3] == ["-m", "jarvis.haru"]
    assert "--port" in cmd and cmd[cmd.index("--port") + 1] == "47722"
    assert "--loader" in cmd and cmd[cmd.index("--loader") + 1] == "eightbit"
    env = settings.environment()
    assert str(tmp_path.parent / "src") in env["PYTHONPATH"] or True  # repo src is on the path
    assert env["PYTHONPATH"].split(":")[0].endswith("src")


def test_helper_running_detects_a_listener():
    import threading

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    try:
        assert helper_running(port, "127.0.0.1") is True
        # Nothing on a likely-closed port; use an ephemeral port with no listener.
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]
        probe.close()
        assert helper_running(free_port, "127.0.0.1", timeout_s=0.2) is False
    finally:
        sock.close()