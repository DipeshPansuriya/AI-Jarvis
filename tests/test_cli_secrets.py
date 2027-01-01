"""`jarvis secrets list|set|delete|check|export-names` (row 2397, lane K1).

A fake Keychain, a temp .env, injected value reader: nothing real is read or written, no network, and no
test lets a value reach stdout or stderr.
"""

from __future__ import annotations

import json
import os
import stat

import pytest
from fakes import FakeKeychain

from jarvis import cli_secrets, secrets

VALUE = "zz-cli-fake-value-0123456789"
TOKEN = "123456789:AAH-abcdefghijklmnopqrstuvwxyz0123"


@pytest.fixture()
def env(tmp_path):
    return {"kc": FakeKeychain(), "env_file": tmp_path / ".env", "environ": {}}


def run(argv, env, value=None, **kw):
    reader = (lambda prompt: value) if value is not None else (lambda prompt: "")
    return cli_secrets.main(["secrets", *argv], backend=env["kc"], env_file=env["env_file"],
                            environ=env["environ"], read_value=reader, **kw)


def no_value_shown(capsys, *values):
    captured = capsys.readouterr()
    for v in values:
        assert v not in captured.out and v not in captured.err
    return captured


def test_set_stores_in_keychain_by_default_and_shows_only_stored(env, capsys):
    assert run(["set", "FAL_KEY"], env, value=VALUE) == 0
    assert env["kc"].items[("AI-OS", "FAL_KEY")] == VALUE
    out = no_value_shown(capsys, VALUE, VALUE[:6], VALUE[-6:]).out
    assert "stored FAL_KEY" in out and "Keychain" in out
    assert not env["env_file"].exists()


def test_set_dotenv_is_0600_and_not_keychain(env, capsys):
    assert run(["set", "TELEGRAM_BOT_TOKEN", "--dotenv"], env, value=TOKEN) == 0
    assert stat.S_IMODE(env["env_file"].stat().st_mode) == 0o600
    assert secrets.read_dotenv(env["env_file"])["TELEGRAM_BOT_TOKEN"] == TOKEN
    assert env["kc"].items == {}
    out = no_value_shown(capsys, TOKEN, TOKEN[:8]).out
    assert "stored TELEGRAM_BOT_TOKEN" in out


def test_set_never_takes_the_value_from_argv(env, capsys):
    assert run(["set", "FAL_KEY", VALUE], env, value=VALUE) == 2  # no positional value exists
    assert run(["set", "FAL_KEY", "--value", VALUE], env, value=VALUE) == 2
    assert run(["set", "FAL_KEY", "--password", VALUE], env, value=VALUE) == 2
    captured = no_value_shown(capsys, VALUE)  # the refusal never echoes what was typed
    assert "command line" in captured.err
    assert env["kc"].items == {}


def test_set_rejects_empty_bad_names_and_multiline(env, capsys):
    assert run(["set", "FAL_KEY"], env, value="") != 0
    assert run(["set", "bad name"], env, value=VALUE) != 0
    assert run(["set", "FAL_KEY"], env, value="line1\nline2-abcdefghijkl") != 0
    assert env["kc"].items == {}
    no_value_shown(capsys, VALUE)


def test_set_warns_when_the_shape_looks_wrong_but_still_stores(env, capsys):
    assert run(["set", "TELEGRAM_BOT_TOKEN"], env, value="not-a-token-at-all") == 0
    out = no_value_shown(capsys, "not-a-token-at-all").out
    assert "does not look like" in out and "check" in out
    assert ("AI-OS", "TELEGRAM_BOT_TOKEN") in env["kc"].items


def test_set_warns_when_the_environment_already_overrides(env, capsys):
    env["environ"]["FAL_KEY"] = "exported-value-in-shell-1"
    assert run(["set", "FAL_KEY"], env, value=VALUE) == 0
    out = no_value_shown(capsys, VALUE, "exported-value-in-shell-1").out
    assert "environment" in out and "wins" in out


def test_set_keychain_error_is_scrubbed(env, capsys):
    from jarvis import keychain

    class Broken(FakeKeychain):
        def add(self, service, account, password):
            raise keychain.KeychainError(f"security failed near {password}")

    env["kc"] = Broken()
    assert run(["set", "FAL_KEY"], env, value=VALUE) != 0
    no_value_shown(capsys, VALUE)


def test_list_shows_status_and_source_never_values(env, capsys):
    env["kc"].add("AI-OS", "FAL_KEY", VALUE)
    env["env_file"].write_text(f"TELEGRAM_BOT_TOKEN={TOKEN}\n")
    env["environ"]["SARVAM_API_KEY"] = "env-sarvam-value-123456"
    assert run(["list", "--json"], env) == 0
    out = no_value_shown(capsys, VALUE, TOKEN, "env-sarvam-value-123456").out
    rows = {r["name"]: r for r in json.loads(out)["secrets"]}
    assert rows["FAL_KEY"]["status"] == "set" and rows["FAL_KEY"]["source"] == "keychain"
    assert rows["TELEGRAM_BOT_TOKEN"]["source"] == "dotenv"
    assert rows["SARVAM_API_KEY"]["source"] == "env"
    assert rows["JARVIS_EMAIL_PASSWORD"]["status"] == "missing" and rows["JARVIS_EMAIL_PASSWORD"]["source"] == "missing"
    assert all(set(r) >= {"name", "feature", "status", "source"} for r in rows.values())
    assert run(["list"], env) == 0
    text = no_value_shown(capsys, VALUE, TOKEN).out
    assert "FAL_KEY" in text and "keychain" in text and "missing" in text


def test_list_includes_custom_names_from_a_config(env, tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("mcp:\n  servers:\n    notes:\n      env: [NOTES_API_KEY]\n")
    assert run(["list", "--json", "--config", str(cfg)], env) == 0
    names = {r["name"] for r in json.loads(capsys.readouterr().out)["secrets"]}
    assert "NOTES_API_KEY" in names


def test_delete_removes_keychain_and_dotenv_and_reports_env_left(env, capsys):
    env["kc"].add("AI-OS", "FAL_KEY", VALUE)
    env["env_file"].write_text(f"FAL_KEY={VALUE}\nOTHER_ONE=keepme-value\n")
    env["environ"]["FAL_KEY"] = "still-exported-value-1"
    assert run(["delete", "FAL_KEY", "--yes"], env) == 0
    out = no_value_shown(capsys, VALUE, "still-exported-value-1").out
    assert ("AI-OS", "FAL_KEY") not in env["kc"].items
    assert secrets.read_dotenv(env["env_file"]) == {"OTHER_ONE": "keepme-value"}
    assert "Keychain" in out and ".env" in out and "environment" in out
    assert run(["delete", "FAL_KEY", "--yes"], env) == 0  # idempotent
    assert "nothing to delete" in capsys.readouterr().out.lower()


def test_delete_only_one_store(env, capsys):
    env["kc"].add("AI-OS", "FAL_KEY", VALUE)
    env["env_file"].write_text(f"FAL_KEY={VALUE}\n")
    assert run(["delete", "FAL_KEY", "--yes", "--only", "dotenv"], env) == 0
    assert ("AI-OS", "FAL_KEY") in env["kc"].items and "FAL_KEY" not in secrets.read_dotenv(env["env_file"])
    capsys.readouterr()


def test_delete_without_yes_and_without_a_terminal_does_nothing(env, capsys):
    env["kc"].add("AI-OS", "FAL_KEY", VALUE)
    assert run(["delete", "FAL_KEY"], env) != 0
    assert ("AI-OS", "FAL_KEY") in env["kc"].items
    capsys.readouterr()


def test_check_one_and_all(env, capsys):
    env["kc"].add("AI-OS", "TELEGRAM_BOT_TOKEN", "wrong-value-zz9")
    env["kc"].add("AI-OS", "FAL_KEY", "a" * 20)
    assert run(["check", "FAL_KEY"], env) == 0
    assert "FAL_KEY" in no_value_shown(capsys, "a" * 20).out
    assert run(["check", "TELEGRAM_BOT_TOKEN"], env) == 1
    out = no_value_shown(capsys, "wrong-value-zz9").out
    assert "does not look like" in out
    assert run(["check", "JARVIS_EMAIL_PASSWORD"], env) == 1  # named but missing
    assert "missing" in capsys.readouterr().out
    assert run(["check"], env) == 1  # one set secret has a wrong shape
    capsys.readouterr()
    env["kc"].add("AI-OS", "TELEGRAM_BOT_TOKEN", TOKEN)
    assert run(["check", "--json"], env) == 0
    data = json.loads(no_value_shown(capsys, TOKEN, "a" * 20).out)
    assert {r["name"]: r["result"] for r in data["secrets"]}["FAL_KEY"] == "ok"


def test_check_online_only_when_asked_and_uses_the_injected_tester(env, capsys):
    env["kc"].add("AI-OS", "TELEGRAM_BOT_TOKEN", TOKEN)
    calls = []

    def tester(name, raw):
        calls.append(name)
        return True, "fake ok"

    assert run(["check", "TELEGRAM_BOT_TOKEN"], env, online_tester=tester) == 0
    assert calls == []  # offline unless --online
    assert run(["check", "TELEGRAM_BOT_TOKEN", "--online"], env, online_tester=tester) == 0
    assert calls == ["TELEGRAM_BOT_TOKEN"]
    out = no_value_shown(capsys, TOKEN).out
    assert "fake ok" in out


def test_export_names_has_names_only(env, capsys):
    env["kc"].add("AI-OS", "FAL_KEY", VALUE)
    assert run(["export-names"], env) == 0
    out = no_value_shown(capsys, VALUE).out
    names = out.split()
    assert "FAL_KEY" in names and "SARVAM_API_KEY" in names and all(secrets.valid_name(n) for n in names)
    assert run(["export-names", "--json"], env) == 0
    assert "FAL_KEY" in json.loads(capsys.readouterr().out)["names"]


def test_wired_into_the_real_cli_main(tmp_path, monkeypatch, capsys):
    from jarvis import cli

    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "none.yaml"))
    assert cli.main(["secrets", "export-names"]) == 0
    assert "FAL_KEY" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        cli.main(["secrets", "--help"])
    assert exc.value.code == 0
    assert "check" in capsys.readouterr().out
