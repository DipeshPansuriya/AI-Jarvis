"""MCP launch env and dashboard scrubbing see Keychain and .env keys too (row 2397 follow-up). Fakes only."""

import os

import pytest

from jarvis import dashboard_data, mcp_client

VALUE = "zz-wired-fake-value-0001"


@pytest.fixture()
def project_env(tmp_path, monkeypatch):
    path = tmp_path / "project.env"
    monkeypatch.setenv("JARVIS_ENV_FILE", str(path))
    return path


def _server(*names):
    raw = {"mcp": {"enabled": True, "servers": {"notes": {"command": "/bin/echo", "args": [], "env": list(names), "tools": ["t"]}}}}
    return mcp_client.parse_config(raw).servers["notes"]


def test_mcp_env_comes_from_env_keychain_and_dotenv_by_name_only(monkeypatch, fake_keychain, project_env):
    for n in ("MCPW_A", "MCPW_B", "MCPW_C", "MCPW_NONE"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("MCPW_A", "from-env-value-1")
    fake_keychain.add("AI-OS", "MCPW_B", "from-keychain-value-1")
    project_env.write_text("MCPW_C=from-dotenv-value-1\nUNLISTED_ONE=must-not-leak-1\n")
    _cmd, _args, env = mcp_client.build_launch(_server("MCPW_A", "MCPW_B", "MCPW_C", "MCPW_NONE"))
    assert env == {"MCPW_A": "from-env-value-1", "MCPW_B": "from-keychain-value-1", "MCPW_C": "from-dotenv-value-1"}
    assert "UNLISTED_ONE" not in env  # only the NAMES the server lists are passed on
    assert "MCPW_C" not in os.environ  # and nothing is exported into this process


def test_dashboard_scrubs_values_held_in_the_keychain_or_dotenv(monkeypatch, fake_keychain, project_env):
    monkeypatch.delenv("DASHW_A", raising=False)
    monkeypatch.delenv("DASHW_B", raising=False)
    fake_keychain.add("AI-OS", "DASHW_A", "keychain-held-secret-1")
    project_env.write_text("DASHW_B=dotenv-held-secret-22\n")
    values = dashboard_data.secret_env_values({"x": {"a_env": "DASHW_A", "b_env": "DASHW_B", "c_env": "DASHW_NONE"}})
    assert "keychain-held-secret-1" in values and "dotenv-held-secret-22" in values
    text, count = dashboard_data.redact_text("token is keychain-held-secret-1 and dotenv-held-secret-22", values)
    assert "keychain-held-secret-1" not in text and "dotenv-held-secret-22" not in text and count >= 2
