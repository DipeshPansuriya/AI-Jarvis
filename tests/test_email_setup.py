"""End-user email setup (`jarvis email setup`): non-secret writes + readonly check.

Every test uses a mocked imaplib client: no network, no real mailbox, no
real credential. The invariants under test:

- only NON-SECRET fields are written (never a password);
- the password comes from the env var named in config and is never echoed;
- the connection check selects the mailbox `readonly=True` and reports a
  message count (or a clean, scrubbed error);
- a full config file is edited in place with its comments kept.
"""

import imaplib
from pathlib import Path

import pytest
import yaml

from jarvis import cli, email_setup
from jarvis.config import JarvisConfig
from jarvis.email_setup import (
    ImapSettings,
    run_check,
    run_setup,
    write_email_settings,
)
from jarvis.mail import EmailError, ImapEmailBackend

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config" / "jarvis.yaml"
SECRET = "app-password-super-secret-123"


class FakeImap:
    """Minimal imaplib.IMAP4_SSL stand-in (no sockets, no credentials)."""

    def __init__(self, host="", port=993, timeout=None):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.login_args = None
        self.selected = None
        self.commands = []
        self.closed = False
        self.logged_out = False
        self.fail_login = False
        self.messages = b"1 2 3 4 5"

    def login(self, user, password):
        self.login_args = (user, password)
        if self.fail_login:
            raise imaplib.IMAP4.error(
                f"[AUTHENTICATIONFAILED] Invalid credentials for {password}"
            )
        return "OK", [b"logged in"]

    def select(self, mailbox="INBOX", readonly=False):
        self.selected = (mailbox, readonly)
        return "OK", [b"5"]

    def uid(self, command, *args):
        self.commands.append((command, args))
        if command == "search":
            return "OK", [self.messages]
        return "BAD", []

    def close(self):
        self.closed = True
        return "OK", []

    def logout(self):
        self.logged_out = True
        return "BYE", []


def factory_for(client):
    def factory(host, port, timeout=None):
        client.host, client.port, client.timeout = host, port, timeout
        return client

    return factory


def setup_args(tmp_path, **extra):
    args = {
        "config_path": CONFIG_PATH,
        "write_path": tmp_path / "config.yaml",
        "host": "imap.gmail.com",
        "port": 993,
        "username": "someone@gmail.com",
        "password_env": "JARVIS_TEST_EMAIL_PW",
        "assume_yes": True,
        "out": lambda *a, **k: None,
    }
    args.update(extra)
    return args


def test_setup_writes_only_non_secret_fields(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_TEST_EMAIL_PW", SECRET)
    client = FakeImap()
    written = tmp_path / "config.yaml"
    rc = run_setup(**setup_args(tmp_path), imap_factory=factory_for(client))
    assert rc == 0
    text = written.read_text()
    assert SECRET not in text
    data = yaml.safe_load(text)
    email = data["email"]
    assert email["enabled"] is True and email["backend"] == "imap"
    assert email["imap"]["host"] == "imap.gmail.com"
    assert email["imap"]["port"] == 993
    assert email["imap"]["username"] == "someone@gmail.com"
    assert email["imap"]["password_env"] == "JARVIS_TEST_EMAIL_PW"
    assert "password" not in email and "password" not in email["imap"]


def test_setup_never_echoes_or_logs_the_password(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("JARVIS_TEST_EMAIL_PW", SECRET)
    client = FakeImap()
    lines = []
    rc = run_setup(**setup_args(tmp_path, out=lines.append), imap_factory=factory_for(client))
    assert rc == 0
    output = "\n".join(lines)
    assert SECRET not in output
    assert "JARVIS_TEST_EMAIL_PW" in output
    assert "export JARVIS_TEST_EMAIL_PW" in output
    assert "connected: 5 message(s)" in output
    assert client.login_args == ("someone@gmail.com", SECRET)


def test_connection_check_selects_readonly_and_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_TEST_EMAIL_PW", SECRET)
    client = FakeImap()
    run_setup(**setup_args(tmp_path), imap_factory=factory_for(client))
    assert client.selected == ("INBOX", True)
    assert client.commands and client.commands[0][0] == "search"
    assert client.closed is True and client.logged_out is True


def test_setup_skips_check_when_password_env_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("JARVIS_TEST_EMAIL_PW", raising=False)
    lines = []
    client = FakeImap()
    rc = run_setup(**setup_args(tmp_path, out=lines.append), imap_factory=factory_for(client))
    assert rc == 0
    output = "\n".join(lines)
    assert "not set in this shell" in output
    assert "jarvis email setup --check-only" in output
    assert client.login_args is None  # no connection attempted
    assert (tmp_path / "config.yaml").exists()


def test_check_only_uses_user_override_and_reports_count(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("JARVIS_TEST_EMAIL_PW", SECRET)
    override = tmp_path / "user-config.yaml"
    write_email_settings(
        override,
        ImapSettings(
            host="imap.fastmail.com",
            username="me@fastmail.com",
            password_env="JARVIS_TEST_EMAIL_PW",
        ).email_section(),
    )
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(override))
    client = FakeImap()
    rc = run_check(config_path=CONFIG_PATH, imap_factory=factory_for(client))
    out = capsys.readouterr().out
    assert rc == 0
    assert client.host == "imap.fastmail.com"
    assert "connected: 5 message(s) in INBOX at imap.fastmail.com:993" in out


def test_check_only_missing_password_is_clean(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("JARVIS_TEST_EMAIL_PW", raising=False)
    override = tmp_path / "user-config.yaml"
    write_email_settings(
        override,
        ImapSettings(
            host="imap.fastmail.com",
            username="me@fastmail.com",
            password_env="JARVIS_TEST_EMAIL_PW",
        ).email_section(),
    )
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(override))
    rc = run_check(config_path=CONFIG_PATH)
    out = capsys.readouterr().out
    assert rc == 1
    assert out.startswith("error:")
    assert "JARVIS_TEST_EMAIL_PW is not set" in out
    assert "Traceback" not in out


def test_login_failure_scrubs_password(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_TEST_EMAIL_PW", SECRET)
    client = FakeImap()
    client.fail_login = True
    lines = []
    rc = run_setup(**setup_args(tmp_path, out=lines.append), imap_factory=factory_for(client))
    output = "\n".join(lines)
    assert rc == 1
    assert SECRET not in output
    assert "IMAP login failed" in output and "***" in output


def test_invalid_host_is_rejected_before_writing(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_TEST_EMAIL_PW", SECRET)
    lines = []
    rc = run_setup(**setup_args(tmp_path, host="imap.gmail.com/evil", out=lines.append))
    assert rc == 1
    assert "invalid IMAP host" in "\n".join(lines)
    assert not (tmp_path / "config.yaml").exists()


def test_full_config_edit_preserves_comments_and_makes_backup(tmp_path):
    path = tmp_path / "jarvis.yaml"
    path.write_text(
        "email:\n"
        "  enabled: false\n"
        "  backend: fake          # fixture pages\n"
        "  limit: 10              # messages per list\n"
        "  body_char_limit: 4000\n"
        "  attachment_metadata_limit: 20\n"
        "  imap:\n"
        '    host: ""             # e.g. imap.fastmail.com\n'
        "    port: 993\n"
        '    username: ""         # e.g. me@example.com\n'
        "    password_env: JARVIS_EMAIL_PASSWORD  # env var NAME\n"
        "    mailbox: INBOX\n"
        "    timeout_s: 15\n"
        "  fake:\n"
        "    fixtures: []\n"
        "browser:\n"
        "  enabled: false\n"
    )
    settings = ImapSettings(host="imap.mail.me.com", username="me@icloud.com")
    write_email_settings(path, settings.email_section())
    text = path.read_text()
    assert "# messages per list" in text
    assert "# e.g. imap.fastmail.com" in text
    assert "enabled: true" in text
    assert "backend: imap" in text
    assert "host: imap.mail.me.com" in text
    assert "username: me@icloud.com" in text
    assert "browser:" in text  # other sections survive
    assert path.with_name("jarvis.yaml.bak").exists()


def test_setup_default_write_path_honors_user_config_env(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_TEST_EMAIL_PW", SECRET)
    override = tmp_path / "from-env.yaml"
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(override))
    args = setup_args(tmp_path)
    args.pop("write_path")
    rc = run_setup(**args, imap_factory=factory_for(FakeImap()))
    assert rc == 0
    assert override.exists()


def test_cli_email_setup_check_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("JARVIS_TEST_EMAIL_PW", SECRET)
    override = tmp_path / "user-config.yaml"
    write_email_settings(
        override,
        ImapSettings(
            host="imap.fastmail.com",
            username="me@fastmail.com",
            password_env="JARVIS_TEST_EMAIL_PW",
        ).email_section(),
    )
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(override))
    client = FakeImap()
    monkeypatch.setattr("jarvis.mail.imaplib.IMAP4_SSL", factory_for(client))
    rc = cli.main(["email", "setup", "--check-only", "--config", str(CONFIG_PATH)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "connected: 5 message(s)" in out
    assert SECRET not in out


def test_write_email_settings_never_writes_secret_looking_keys(tmp_path):
    path = write_email_settings(
        tmp_path / "config.yaml",
        ImapSettings(host="imap.gmail.com", username="me@gmail.com").email_section(),
    )
    data = yaml.safe_load(path.read_text())
    forbidden = {"password", "pass", "secret", "token", "api_key"}
    assert not (forbidden & set(data["email"]))
    assert not (forbidden & set(data["email"]["imap"]))


def test_a_rejected_env_var_name_is_not_echoed_back(tmp_path):
    typed = "abcd efgh ijkl mnop"  # a password pasted into the NAME prompt
    lines: list[str] = []
    code = run_setup(
        config_path=CONFIG_PATH,
        host="imap.example.com",
        username="me@example.com",
        password_env=typed,
        write_path=tmp_path / "user.yaml",
        assume_yes=True,
        check=False,
        out=lines.append,
    )
    assert code == 1
    assert "invalid password env-var name" in "\n".join(lines)
    assert typed not in "\n".join(lines)


@pytest.mark.parametrize("typed", ["abcdefghijklmnop", "Hunter2_x", "ABCDEFGHIJKL"])
def test_a_password_that_looks_like_an_identifier_is_not_accepted_as_a_name(typed):
    with pytest.raises(email_setup.SetupError) as err:
        email_setup.validate_env_name(typed)
    assert typed not in str(err.value)


@pytest.mark.parametrize("name", ["JARVIS_EMAIL_PASSWORD", "MAIL_PASS_WORK_V2", "_MAIL_PW"])
def test_usual_env_var_names_are_accepted(name):
    assert email_setup.validate_env_name(name) == name
