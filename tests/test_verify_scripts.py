"""P2-02: the guarded live verification scripts, exercised with fakes only.

No real Keychain, IMAP or Telegram is touched: every lookup and every live
check is a fake, and the refusal path is asserted to run before any of them.
"""

import importlib.util
import io
from pathlib import Path

from jarvis import secrets as secrets_mod

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = REPO_ROOT / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


secrets_live = _load("verify_secrets_live")
telegram_live = _load("verify_telegram_live")

GOOD_SARVAM = "abcdef1234567890"  # 16 chars: matches the SARVAM_API_KEY shape
TG_TOKEN = "123456:AAAAAAAAAAAAAAAAAAAA"  # matches the telegram shape
IMAP_PASSWORD = "app-password-123"


def raw_config() -> dict:
    """Config-shaped fixture with no real host: both live targets are named here."""
    return {
        "channels": {"telegram": {"enabled": False, "token_env": "TG_TOKEN_TEST"}},
        "email": {
            "enabled": False,
            "imap": {
                "host": "imap.example.test",
                "port": 993,
                "username": "me@example.test",
                "password_env": "MAIL_PASS_TEST",
            },
        },
    }


class FakeResolver:
    """NAME -> (Secret | None, source); records every lookup so refusal can be asserted."""

    def __init__(self, items=None):
        self.items = dict(items or {})
        self.calls = []

    def __call__(self, name):
        self.calls.append(name)
        item = self.items.get(name)
        if item is None:
            return None, "missing"
        if isinstance(item, tuple):
            return item
        return secrets_mod.Secret(name, item), "env"


class RecordingChecks:
    """Fake live checks for verify_secrets_live.main."""

    def __init__(self, telegram_result=(True, "fake getMe ok"), imap_result=(True, "fake login ok")):
        self.telegram_result = telegram_result
        self.imap_result = imap_result
        self.telegram_calls = []
        self.imap_calls = []

    def telegram(self, name, section, secret):
        self.telegram_calls.append((name, dict(section), secret.reveal()))
        return self.telegram_result

    def imap(self, imap, name, secret):
        self.imap_calls.append((name, dict(imap), secret.reveal()))
        return self.imap_result


def run_secrets(argv, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    code = secrets_live.main(argv, out=out, err=err, **kwargs)
    return code, out.getvalue(), err.getvalue()


def run_telegram(argv, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    code = telegram_live.main(argv, out=out, err=err, **kwargs)
    return code, out.getvalue(), err.getvalue()


def row_for(output: str, name: str) -> list[str]:
    """The table row of ``name`` as tokens: [NAME, STATE, SOURCE, SHAPE]."""
    for line in output.splitlines():
        tokens = line.split()
        if tokens and tokens[0] == name:
            return tokens
    raise AssertionError(f"no table row for {name} in: {output!r}")


# ---------------------------------------------------------------------------
# scripts/verify_secrets_live.py
# ---------------------------------------------------------------------------


def test_secrets_script_refuses_without_the_approval_flag():
    resolver = FakeResolver({"SARVAM_API_KEY": GOOD_SARVAM})
    code, out, err = run_secrets([], raw=raw_config(), resolver=resolver)
    assert code == 2
    assert "refused" in err.lower()
    assert "--i-have-approval" in err
    assert resolver.calls == []
    assert "SARVAM_API_KEY" not in out


def test_secrets_script_refuses_before_reading_the_config(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("the config was read before approval")

    monkeypatch.setattr(secrets_live, "load_raw", boom)
    code, _, err = run_secrets([], raw=None, resolver=FakeResolver())
    assert code == 2
    assert "--i-have-approval" in err


def test_secrets_script_prints_names_states_and_never_a_value():
    resolver = FakeResolver({"SARVAM_API_KEY": GOOD_SARVAM})
    code, out, err = run_secrets(
        ["--i-have-approval", "--names", "SARVAM_API_KEY"],
        raw=raw_config(),
        resolver=resolver,
    )
    assert code == 0
    assert "SARVAM_API_KEY" in out
    assert row_for(out, "SARVAM_API_KEY") == ["SARVAM_API_KEY", "set", "env", "ok"]
    assert GOOD_SARVAM not in out
    assert GOOD_SARVAM not in err


def test_secrets_script_reports_missing_and_fails():
    code, out, _ = run_secrets(
        ["--i-have-approval", "--names", "TELEGRAM_BOT_TOKEN"],
        raw=raw_config(),
        resolver=FakeResolver(),
    )
    assert code == 1
    assert "TELEGRAM_BOT_TOKEN" in out
    assert "missing" in out


def test_secrets_script_reports_bad_shape_without_the_value():
    bad = "tinyvalue"  # 9 chars: not the SARVAM shape, and not a substring of the message
    resolver = FakeResolver({"SARVAM_API_KEY": bad})
    code, out, err = run_secrets(
        ["--i-have-approval", "--names", "SARVAM_API_KEY"],
        raw=raw_config(),
        resolver=resolver,
    )
    assert code == 1
    assert row_for(out, "SARVAM_API_KEY")[1:] == ["set", "env", "bad"]
    assert bad not in out
    assert bad not in err


def test_secrets_script_checks_a_renamed_token_as_the_telegram_kind():
    """A custom token_env is still shape-checked with the telegram rule, not the generic one."""
    resolver = FakeResolver({"TG_TOKEN_TEST": "not-a-token"})
    code, out, _ = run_secrets(
        ["--i-have-approval", "--names", "TG_TOKEN_TEST"],
        raw=raw_config(),
        resolver=resolver,
    )
    assert code == 1
    assert row_for(out, "TG_TOKEN_TEST")[3] == "bad"


def test_secrets_script_refuses_to_read_an_invalid_name():
    resolver = FakeResolver()
    code, out, _ = run_secrets(
        ["--i-have-approval", "--names", "BAD-NAME"],
        raw=raw_config(),
        resolver=resolver,
    )
    assert code == 1
    assert "invalid-name" in out
    assert resolver.calls == []


def test_secrets_script_online_checks_are_opt_in():
    resolver = FakeResolver({"TG_TOKEN_TEST": TG_TOKEN})
    checks = RecordingChecks()
    code, out, _ = run_secrets(
        ["--i-have-approval", "--names", "TG_TOKEN_TEST"],
        raw=raw_config(),
        resolver=resolver,
        telegram_check=checks.telegram,
        imap_check=checks.imap,
    )
    assert code == 0
    assert checks.telegram_calls == []
    assert checks.imap_calls == []
    assert "online: skipped" in out
    assert TG_TOKEN not in out


def test_secrets_script_online_checks_the_configured_name_with_a_fake():
    resolver = FakeResolver({"TG_TOKEN_TEST": TG_TOKEN})
    checks = RecordingChecks()
    code, out, _ = run_secrets(
        ["--i-have-approval", "--names", "TG_TOKEN_TEST", "--online"],
        raw=raw_config(),
        resolver=resolver,
        telegram_check=checks.telegram,
        imap_check=checks.imap,
    )
    assert code == 0
    assert [call[0] for call in checks.telegram_calls] == ["TG_TOKEN_TEST"]
    assert checks.imap_calls == []
    assert "fake getMe ok" in out
    assert TG_TOKEN not in out


def test_secrets_script_scrubs_an_online_error_that_echoes_the_value():
    resolver = FakeResolver({"TG_TOKEN_TEST": TG_TOKEN})

    def bad_telegram(name, section, secret):
        return False, f"rejected {secret.reveal()}"

    code, out, _ = run_secrets(
        ["--i-have-approval", "--names", "TG_TOKEN_TEST", "--online"],
        raw=raw_config(),
        resolver=resolver,
        telegram_check=bad_telegram,
        imap_check=RecordingChecks().imap,
    )
    assert code == 1
    assert "FAILED" in out
    assert TG_TOKEN not in out
    assert "[redacted]" in out


def test_secrets_script_checks_each_enabled_imap_account_by_name():
    raw = raw_config()
    raw["email"]["accounts"] = [
        {
            "name": "work",
            "backend": "imap",
            "enabled": True,
            "imap": {
                "host": "imap.work.test",
                "port": 993,
                "username": "me@work.test",
                "password_env": "MAIL_PASS_WORK",
            },
        }
    ]
    resolver = FakeResolver({"MAIL_PASS_WORK": IMAP_PASSWORD})
    checks = RecordingChecks()
    code, out, _ = run_secrets(
        ["--i-have-approval", "--names", "MAIL_PASS_WORK", "--online"],
        raw=raw,
        resolver=resolver,
        telegram_check=checks.telegram,
        imap_check=checks.imap,
    )
    assert code == 0
    assert [call[0] for call in checks.imap_calls] == ["MAIL_PASS_WORK"]
    assert checks.imap_calls[0][1]["host"] == "imap.work.test"
    assert "fake login ok" in out
    assert IMAP_PASSWORD not in out


# ---------------------------------------------------------------------------
# scripts/verify_telegram_live.py
# ---------------------------------------------------------------------------


def test_telegram_script_refuses_without_the_approval_flag():
    def factory(*args, **kwargs):
        raise AssertionError("a channel was built before approval")

    resolver = FakeResolver({"TG_TOKEN_TEST": TG_TOKEN})
    code, out, err = run_telegram([], raw=raw_config(), resolver=resolver, channel_factory=factory)
    assert code == 2
    assert "refused" in err.lower()
    assert "--i-have-approval" in err
    assert resolver.calls == []
    assert TG_TOKEN not in out


def test_telegram_script_refuses_before_reading_the_config(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("the config was read before approval")

    monkeypatch.setattr(telegram_live, "load_raw", boom)
    code, _, err = run_telegram([], raw=None, resolver=FakeResolver())
    assert code == 2
    assert "--i-have-approval" in err


def test_telegram_script_prints_the_env_name_and_state_only():
    resolver = FakeResolver({"TG_TOKEN_TEST": (secrets_mod.Secret("TG_TOKEN_TEST", TG_TOKEN), "keychain")})
    code, out, err = run_telegram(["--i-have-approval"], raw=raw_config(), resolver=resolver)
    assert code == 0
    assert "enabled=no" in out
    assert "TG_TOKEN_TEST" in out
    assert "set (keychain)" in out
    assert "shape ok" in out
    assert TG_TOKEN not in out
    assert TG_TOKEN not in err


def test_telegram_script_reports_a_missing_token_and_fails():
    code, out, _ = run_telegram(["--i-have-approval"], raw=raw_config(), resolver=FakeResolver())
    assert code == 1
    assert "TG_TOKEN_TEST" in out
    assert "missing" in out


def test_telegram_script_reports_bad_shape_without_the_value():
    bad = "not-a-token"
    resolver = FakeResolver({"TG_TOKEN_TEST": bad})
    code, out, err = run_telegram(["--i-have-approval"], raw=raw_config(), resolver=resolver)
    assert code == 1
    assert "shape bad" in out
    assert bad not in out
    assert bad not in err


def test_telegram_script_uses_the_default_name_when_the_config_omits_it():
    raw = {"channels": {"telegram": {"enabled": False}}}
    resolver = FakeResolver({"TELEGRAM_BOT_TOKEN": TG_TOKEN})
    code, out, _ = run_telegram(["--i-have-approval"], raw=raw, resolver=resolver)
    assert code == 0
    assert "TELEGRAM_BOT_TOKEN" in out
    assert "default" in out


class FakeChannel:
    """Stands in for TelegramChannel: records the getMe call, never opens a socket."""

    def __init__(self, token, section):
        self.token = token
        self.section = dict(section)
        self.calls = []

    def _call(self, method, payload, timeout):
        self.calls.append((method, payload))
        return {"ok": True, "result": {}}


def test_telegram_script_without_online_never_builds_a_channel():
    def factory(*args, **kwargs):
        raise AssertionError("no channel may be built without --online")

    resolver = FakeResolver({"TG_TOKEN_TEST": TG_TOKEN})
    code, out, _ = run_telegram(["--i-have-approval"], raw=raw_config(), resolver=resolver, channel_factory=factory)
    assert code == 0
    assert "live: skipped" in out


def test_telegram_script_online_getme_ok_prints_no_token():
    made = []

    def factory(token, section):
        channel = FakeChannel(token, section)
        made.append(channel)
        return channel

    resolver = FakeResolver({"TG_TOKEN_TEST": TG_TOKEN})
    code, out, err = run_telegram(
        ["--i-have-approval", "--online"], raw=raw_config(), resolver=resolver, channel_factory=factory
    )
    assert code == 0
    assert len(made) == 1
    assert made[0].token == TG_TOKEN
    assert made[0].calls == [("getMe", {})]
    assert "getMe ok" in out
    assert TG_TOKEN not in out
    assert TG_TOKEN not in err


def test_telegram_script_scrubs_a_live_error_that_echoes_the_token():
    class ExplodingChannel:
        def _call(self, method, payload, timeout):
            raise RuntimeError(f"Telegram rejected bot{self.token}/getMe")

        def __init__(self, token, section):
            self.token = token

    def factory(token, section):
        return ExplodingChannel(token, section)

    resolver = FakeResolver({"TG_TOKEN_TEST": TG_TOKEN})
    code, out, err = run_telegram(
        ["--i-have-approval", "--online"], raw=raw_config(), resolver=resolver, channel_factory=factory
    )
    assert code == 1
    assert "FAILED" in out
    assert TG_TOKEN not in out
    assert TG_TOKEN not in err
    assert "[redacted]" in out
