"""Row 2363 H1: `jarvis mcp` runs through the real cli.main entry point; guard defaults live in config.py."""

import copy
import json

import pytest

from jarvis import cli
from jarvis.config import JarvisConfig
from jarvis.tool_guard import LoopGuard, RateLimiter


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch, tmp_path):
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "none.yaml"))
    monkeypatch.setenv("JARVIS_MCP_PINS", str(tmp_path / "mcp-pins.json"))
    monkeypatch.setenv("JARVIS_SKILLS_DIR", str(tmp_path / "skills"))


def test_mcp_list_runs_through_cli_main(capsys):
    assert cli.main(["mcp", "list", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data == {"enabled": False, "servers": []}


def test_mcp_help_is_registered(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["mcp", "--help"])
    assert exc.value.code == 0
    assert "list" in capsys.readouterr().out


def test_other_commands_unaffected(capsys):
    assert cli.main(["presets", "list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)
    with pytest.raises(SystemExit) as exc:
        cli.main(["skills", "--help"])
    assert exc.value.code == 0


def test_tools_cfg_has_real_guard_defaults(shipped_cfg):
    t = shipped_cfg.tools_cfg()
    assert t["loop_guard"] == {"enabled": True, "max_repeats": 3}
    assert t["rate_limit"]["global_per_min"] == 120 and t["rate_limit"]["default_per_tool_per_min"] == 60
    assert t["rate_limit"]["window_s"] == 60.0 and t["rate_limit"]["per_tool_per_min"] == {}
    assert LoopGuard.from_config(t["loop_guard"]).max_repeats == 3
    assert RateLimiter.from_config(t["rate_limit"]).global_per_window == 120


def test_user_keys_override_one_by_one_and_disable_works(shipped_cfg):
    raw = copy.deepcopy(shipped_cfg.raw)
    raw["tools"]["loop_guard"] = {"max_repeats": 5}
    raw["tools"]["rate_limit"] = {"enabled": False}
    t = JarvisConfig.from_dict(raw).tools_cfg()
    assert t["loop_guard"] == {"enabled": True, "max_repeats": 5}
    assert LoopGuard.from_config(t["loop_guard"]).max_repeats == 5
    assert RateLimiter.from_config(t["rate_limit"]) is None
    assert t["rate_limit"]["global_per_min"] == 120  # untouched keys keep defaults


def test_bad_section_types_fall_back_to_defaults(shipped_cfg):
    raw = copy.deepcopy(shipped_cfg.raw)
    raw["tools"]["loop_guard"] = "oops"
    assert JarvisConfig.from_dict(raw).tools_cfg()["loop_guard"]["max_repeats"] == 3
