"""One secret resolver (row 2397, lane K1).

Order: process env, then macOS Keychain (service AI-OS), then the project .env read by name only.
No real Keychain, no real ~/.jarvis, no real key and no network: the Keychain is a fake, the .env
lives in tmp_path and every value below is made up.
"""

from __future__ import annotations

import copy
import json
import os
import pickle
import stat
import subprocess

import pytest
from fakes import FakeKeychain

from jarvis import keychain, secrets
from jarvis.secrets import Secret

FAKE = "zz-fake-value-1234567890abcdef"


@pytest.fixture()
def kc():
    return FakeKeychain()


@pytest.fixture()
def envfile(tmp_path):
    return tmp_path / ".env"


def _get(name, *, env=None, kc=None, envfile=None, **kw):
    return secrets.get_secret(name, env=env or {}, backend=kc or FakeKeychain(), env_file=envfile, **kw)


# -- order and source ---------------------------------------------------------------------------


def test_order_env_beats_keychain_beats_dotenv(kc, envfile):
    envfile.write_text(f"FAL_KEY=from-dotenv-value-1\n")
    kc.add("AI-OS", "FAL_KEY", "from-keychain-value-1")
    got = _get("FAL_KEY", env={"FAL_KEY": "from-env-value-1"}, kc=kc, envfile=envfile)
    assert got.reveal() == "from-env-value-1"
    assert secrets.where_is("FAL_KEY", env={"FAL_KEY": "x" * 8}, backend=kc, env_file=envfile) == "env"
    assert secrets.where_is("FAL_KEY", env={}, backend=kc, env_file=envfile) == "keychain"
    assert _get("FAL_KEY", kc=kc, envfile=envfile).reveal() == "from-keychain-value-1"
    kc.delete("AI-OS", "FAL_KEY")
    assert secrets.where_is("FAL_KEY", env={}, backend=kc, env_file=envfile) == "dotenv"
    assert _get("FAL_KEY", kc=kc, envfile=envfile).reveal() == "from-dotenv-value-1"
    envfile.write_text("")
    assert secrets.where_is("FAL_KEY", env={}, backend=kc, env_file=envfile) == "missing"
    assert _get("FAL_KEY", kc=kc, envfile=envfile) is None


def test_blank_values_count_as_missing(kc, envfile):
    envfile.write_text("FAL_KEY=\n")
    kc.add("AI-OS", "FAL_KEY", "   ")
    assert _get("FAL_KEY", env={"FAL_KEY": "  "}, kc=kc, envfile=envfile) is None


def test_keychain_account_can_differ_from_the_env_name(kc):
    """Sarvam keeps one fixed Keychain account even if api_key_env is renamed (old behaviour)."""
    kc.add("AI-OS", "SARVAM_API_KEY", "kc-sarvam-value-12345")
    got = _get("MY_SARVAM", kc=kc, keychain_account="SARVAM_API_KEY")
    assert got.reveal() == "kc-sarvam-value-12345"
    assert secrets.where_is("MY_SARVAM", env={}, backend=kc, env_file=False, keychain_account="SARVAM_API_KEY") == "keychain"


def test_keychain_error_falls_through_and_only_raises_when_asked(envfile):
    class Broken:
        def get(self, service, account):
            raise keychain.KeychainError("locked")

    envfile.write_text("FAL_KEY=dotenv-value-ok-1\n")
    got = secrets.get_secret("FAL_KEY", env={}, backend=Broken(), env_file=envfile)
    assert got.reveal() == "dotenv-value-ok-1"
    assert secrets.get_secret("NOPE_KEY", env={}, backend=Broken(), env_file=envfile) is None
    with pytest.raises(keychain.KeychainError):
        secrets.get_secret("NOPE_KEY", env={}, backend=Broken(), env_file=envfile, raise_keychain=True)
    assert secrets.where_is("NOPE_KEY", env={}, backend=Broken(), env_file=envfile) == "missing"


def test_invalid_names_are_refused(kc):
    for bad in ("", "has space", "1START", "a;b", "x" * 80, "../etc", None):
        with pytest.raises(secrets.SecretError):
            secrets.get_secret(bad, env={}, backend=kc)


def test_dotenv_is_read_by_name_and_never_exported(kc, envfile, monkeypatch):
    envfile.write_text("# note\nexport OTHER=other-value-1\nTELEGRAM_BOT_TOKEN='123:abcdefghijk'  # c\nFAL_KEY=\"q w\"\n")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    before = dict(os.environ)
    assert _get("TELEGRAM_BOT_TOKEN", kc=kc, envfile=envfile).reveal() == "123:abcdefghijk"
    assert _get("FAL_KEY", kc=kc, envfile=envfile).reveal() == "q w"
    assert dict(os.environ) == before  # nothing auto-exported: child processes never inherit it


def test_default_env_file_comes_from_the_override_variable(tmp_path, kc, monkeypatch):
    p = tmp_path / "custom.env"
    p.write_text("FAL_KEY=via-override-value-1\n")
    monkeypatch.setenv("JARVIS_ENV_FILE", str(p))
    assert secrets.get_secret("FAL_KEY", env=os.environ, backend=kc).reveal() == "via-override-value-1"


def test_default_backend_is_the_process_keychain(fake_keychain):
    fake_keychain.add("AI-OS", "FAL_KEY", "kc-default-value-12")
    got = secrets.get_secret("FAL_KEY", env={}, env_file=False)
    assert got.reveal() == "kc-default-value-12"


# -- the Secret wrapper -------------------------------------------------------------------------


def test_secret_never_shows_its_value():
    s = Secret("FAL_KEY", FAKE)
    shown = [repr(s), str(s), f"{s}", f"{s!r}", f"{s:>40}", "%s" % s, "%r" % s, format(s), repr([s]), repr({"k": s}),
             str((s,)), json.dumps({"k": str(s)})]
    for text in shown:
        assert FAKE not in text and FAKE[:8] not in text
    assert "FAL_KEY" in repr(s)
    assert s.reveal() == FAKE
    assert bool(s) is True and bool(Secret("X", "")) is False


def test_secret_cannot_be_pickled_copied_into_a_dict_or_measured():
    s = Secret("FAL_KEY", FAKE)
    with pytest.raises(TypeError):
        pickle.dumps(s)
    assert not hasattr(s, "__dict__")
    assert not hasattr(s, "__len__")  # length is a leak too
    assert copy.copy(s).reveal() == FAKE
    assert Secret("A", "v") == Secret("B", "v") and Secret("A", "v") != Secret("A", "w")
    with pytest.raises(TypeError):
        hash(s)


# -- registry -----------------------------------------------------------------------------------


def test_registry_covers_every_secret_the_app_knows():
    names = set(secrets.REGISTRY)
    assert {"SARVAM_API_KEY", "FAL_KEY", "JARVIS_EMAIL_PASSWORD", "TELEGRAM_BOT_TOKEN"} <= names
    for name, spec in secrets.REGISTRY.items():
        assert spec.name == name
        for field in ("purpose", "feature", "required_for", "used_in", "how_to_create", "rotation"):
            assert getattr(spec, field).strip(), (name, field)
        assert secrets.valid_name(name)


def test_registry_names_match_the_shipped_config_defaults():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "config" / "jarvis.yaml").read_text()
    for name in ("SARVAM_API_KEY", "FAL_KEY", "JARVIS_EMAIL_PASSWORD", "TELEGRAM_BOT_TOKEN"):
        assert name in text


def test_names_from_config_adds_custom_env_names():
    raw = {
        "email": {"imap": {"password_env": "JARVIS_EMAIL_PASSWORD"}, "accounts": {"work": {"imap": {"password_env": "MAIL_PASS_WORK"}}}},
        "mcp": {"servers": {"notes": {"env": ["NOTES_API_KEY"]}}},
        "channels": {"telegram": {"token_env": "TELEGRAM_BOT_TOKEN"}},
        "voice_selection": {"sarvam": {"api_key_env": "MY_SARVAM"}},
    }
    names = secrets.names_from_config(raw)
    assert {"MAIL_PASS_WORK", "NOTES_API_KEY", "MY_SARVAM", "TELEGRAM_BOT_TOKEN"} <= set(names)
    assert names == sorted(set(names))
    assert secrets.names_from_config({}) == [] and secrets.names_from_config(None) == []


def test_export_names_has_no_values():
    names = secrets.export_names({"mcp": {"servers": {"n": {"env": ["NOTES_API_KEY"]}}}})
    assert "NOTES_API_KEY" in names and "FAL_KEY" in names and all(secrets.valid_name(n) for n in names)


# -- shape checks -------------------------------------------------------------------------------


def test_shape_check_per_kind():
    ok, _ = secrets.check_shape("TELEGRAM_BOT_TOKEN", "123456789:AAH-abcdefghijklmnopqrstuvwxyz012345")
    assert ok
    ok, msg = secrets.check_shape("TELEGRAM_BOT_TOKEN", "not-a-token")
    assert not ok and "not-a-token" not in msg
    assert secrets.check_shape("SARVAM_API_KEY", "sk_abcdefgh_" + "a1" * 12)[0]
    assert not secrets.check_shape("SARVAM_API_KEY", "short")[0]
    assert not secrets.check_shape("SARVAM_API_KEY", "has a space inside the key 123456")[0]
    assert not secrets.check_shape("FAL_KEY", "line1\nline2-abcdefghijkl")[0]
    assert secrets.check_shape("JARVIS_EMAIL_PASSWORD", "abcd efgh ijkl mnop")[0]
    assert not secrets.check_shape("JARVIS_EMAIL_PASSWORD", "abc")[0]
    assert secrets.check_shape("SOMETHING_CUSTOM", "valuevalue")[0]
    assert not secrets.check_shape("SOMETHING_CUSTOM", "")[0]


# -- secret-looking text (Settings refuses to save these) ---------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "sk-proj-abcdefghijklmnopqrstuvwx",
        "ghp_" + "A1b2C3d4E5" * 3,
        "AIza" + "SyD-9tSrke72PouQMnMX-a7eZSW0jkFMBWY",
        "hf_" + "aBcDeFgHiJ" * 3,
        "xoxb-1234567890-abcdefghij",
        "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",  # 64 hex
        "dGhpcyBpcyBhIHZlcnkgbG9uZyBiYXNlNjQgc2VjcmV0IHZhbHVl0123456789AB",  # long base64
    ],
)
def test_looks_like_secret_catches_known_shapes(text):
    assert secrets.looks_like_secret(text)


@pytest.mark.parametrize(
    "text",
    ["", "hello world", "JARVIS_EMAIL_PASSWORD", "mlx-community/whisper-large-v3-turbo", "/Users/me/Documents/Projects/Notes",
     "http://127.0.0.1:11434", "bulbul:v3", "Dipesh", "a1b2c3", "14 days"],
)
def test_looks_like_secret_leaves_normal_text_alone(text):
    assert not secrets.looks_like_secret(text)


def test_scrub_removes_the_value_and_known_shapes():
    out = secrets.scrub_text(f"login failed for {FAKE} and sk-abcdefghijklmnopqrstuv", FAKE)
    assert FAKE not in out and "sk-abcdefghijklmnopqrstuv" not in out and out.count("[redacted]") >= 2


# -- .env write / remove / problems -------------------------------------------------------------


def test_write_dotenv_creates_0600_keeps_other_lines_and_replaces(envfile):
    envfile.write_text("# mine\nOTHER=keep-me-1\nFAL_KEY=old-value-1\n")
    os.chmod(envfile, 0o644)
    secrets.write_dotenv("FAL_KEY", "new value", envfile)
    text = envfile.read_text()
    assert "# mine" in text and "OTHER=keep-me-1" in text and "old-value-1" not in text
    assert text.count("FAL_KEY=") == 1
    assert stat.S_IMODE(envfile.stat().st_mode) == 0o600
    assert secrets.read_dotenv(envfile)["FAL_KEY"] == "new value"
    secrets.write_dotenv("NEWONE", "abc#def", envfile)
    assert secrets.read_dotenv(envfile)["NEWONE"] == "abc#def"


def test_write_dotenv_new_file_is_0600(tmp_path):
    p = tmp_path / "sub" / ".env"
    secrets.write_dotenv("FAL_KEY", "v" * 12, p)
    assert stat.S_IMODE(p.stat().st_mode) == 0o600


@pytest.mark.parametrize("bad", ["a\nb", "a\rb", "a\x00b", "both ' and \" quotes here", ""])
def test_write_dotenv_refuses_unsafe_values(envfile, bad):
    with pytest.raises(secrets.SecretError) as err:
        secrets.write_dotenv("FAL_KEY", bad, envfile)
    assert bad.strip() not in str(err.value) or not bad.strip()
    assert not envfile.exists()


def test_remove_dotenv_only_removes_that_name(envfile):
    envfile.write_text("A_KEY=1111111\nB_KEY=2222222\n")
    assert secrets.remove_dotenv("A_KEY", envfile) is True
    assert secrets.read_dotenv(envfile) == {"B_KEY": "2222222"}
    assert secrets.remove_dotenv("A_KEY", envfile) is False
    assert secrets.remove_dotenv("A_KEY", envfile.with_name("missing.env")) is False


def test_dotenv_problems_mode_and_git_ignore(tmp_path):
    p = tmp_path / ".env"
    p.write_text("FAL_KEY=value-1234567\n")
    os.chmod(p, 0o644)

    def runner(rc):
        return lambda argv, **kw: subprocess.CompletedProcess(argv, rc, "", "")

    probs = secrets.dotenv_problems(p, runner=runner(1))
    kinds = {k for k, _ in probs}
    assert kinds == {"mode", "not_ignored"}
    assert all("value-1234567" not in m for _, m in probs)
    os.chmod(p, 0o600)
    assert secrets.dotenv_problems(p, runner=runner(0)) == []
    assert secrets.dotenv_problems(p, runner=runner(128)) == []  # not in a git repo: nothing to commit
    assert secrets.dotenv_problems(tmp_path / "none.env", runner=runner(1)) == []  # no file, no problem


def test_dotenv_problems_real_git_check_ignore(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    p = tmp_path / ".env"
    p.write_text("FAL_KEY=value-1234567\n")
    os.chmod(p, 0o600)
    assert {k for k, _ in secrets.dotenv_problems(p)} == {"not_ignored"}
    (tmp_path / ".gitignore").write_text(".env\n")
    assert secrets.dotenv_problems(p) == []


def test_the_projects_own_gitignore_ignores_env():
    from pathlib import Path

    lines = (Path(__file__).resolve().parents[1] / ".gitignore").read_text().splitlines()
    assert ".env" in [ln.strip() for ln in lines]
