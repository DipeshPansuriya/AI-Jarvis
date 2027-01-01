"""Every feature reads its key through the one resolver (row 2397, lane K1).

Same env var names and the same errors as before; the new part is that mail, media, Sarvam, Telegram and
the IMAP test also find a key in the Keychain (service AI-OS) or the project .env. All fakes, no network.
"""

from __future__ import annotations

import os

import pytest
from fakes import FakeKeychain

from jarvis import keychain, secrets
from jarvis.channels.base import ChannelError, load_secret
from jarvis.channels.telegram import build_telegram
from jarvis.mail import EmailError, ImapEmailBackend
from jarvis.media import FalMediaBackend, MediaError
from jarvis.stages.sarvam import SarvamFundingError, _api_key

VALUE = "zz-migrated-fake-value-0001"


@pytest.fixture()
def project_env(tmp_path, monkeypatch):
    path = tmp_path / "project.env"
    monkeypatch.setenv("JARVIS_ENV_FILE", str(path))
    return path


def _imap(env_name="MIG_MAIL_PW"):
    return ImapEmailBackend({"imap": {"host": "h", "username": "u", "password_env": env_name}},
                            imap_factory=lambda *a, **k: None)


# -- mail ---------------------------------------------------------------------------------------


def test_mail_password_from_env_keychain_and_dotenv(monkeypatch, fake_keychain, project_env):
    backend = _imap()
    monkeypatch.delenv("MIG_MAIL_PW", raising=False)
    with pytest.raises(EmailError, match="MIG_MAIL_PW is not set") as err:
        backend._secret()
    assert "jarvis secrets set MIG_MAIL_PW" in str(err.value)
    project_env.write_text(f"MIG_MAIL_PW={VALUE}\n")
    assert backend._secret() == VALUE
    fake_keychain.add("AI-OS", "MIG_MAIL_PW", "from-keychain-value")
    assert backend._secret() == "from-keychain-value"
    monkeypatch.setenv("MIG_MAIL_PW", "from-env-value")
    assert backend._secret() == "from-env-value"


# -- media --------------------------------------------------------------------------------------


def test_media_key_from_keychain_and_dotenv(tmp_path, monkeypatch, fake_keychain, project_env, shipped_cfg):
    monkeypatch.delenv("FAL_KEY", raising=False)
    media = dict(shipped_cfg.raw["media"], inbox_dir=str(tmp_path / "inbox"), usage_log=str(tmp_path / "u.jsonl"))
    backend = FalMediaBackend(media)
    with pytest.raises(MediaError, match="FAL_KEY is not set"):
        backend._api_key()
    project_env.write_text(f"FAL_KEY={VALUE}\n")
    assert backend._api_key() == VALUE
    fake_keychain.add("AI-OS", "FAL_KEY", "kc-fal-value-12345")
    assert backend._api_key() == "kc-fal-value-12345"


# -- sarvam -------------------------------------------------------------------------------------


def test_sarvam_key_env_then_keychain_account_then_dotenv(monkeypatch, fake_keychain, project_env):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    with pytest.raises(SarvamFundingError, match="SARVAM_API_KEY is not set"):
        _api_key({"api_key_env": "SARVAM_API_KEY"})
    project_env.write_text(f"SARVAM_API_KEY={VALUE}\n")
    assert _api_key({"api_key_env": "SARVAM_API_KEY"}) == VALUE
    fake_keychain.set("kc-sarvam-value-12345")
    assert _api_key({"api_key_env": "SARVAM_API_KEY"}) == "kc-sarvam-value-12345"
    # a renamed env var still finds the one fixed Keychain account (old behaviour)
    monkeypatch.delenv("MY_SARVAM", raising=False)
    assert _api_key({"api_key_env": "MY_SARVAM"}) == "kc-sarvam-value-12345"


def test_sarvam_keychain_failure_still_says_why(monkeypatch, project_env):
    class Broken:
        def get(self, *a):
            raise keychain.KeychainError("locked")

    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    with pytest.raises(SarvamFundingError, match="could not be read"):
        _api_key({"api_key_env": "SARVAM_API_KEY"}, Broken())


def test_keychain_api_key_helpers_also_see_dotenv(monkeypatch, fake_keychain, project_env):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    assert keychain.key_available("SARVAM_API_KEY") is False
    project_env.write_text(f"SARVAM_API_KEY={VALUE}\n")
    assert keychain.key_available("SARVAM_API_KEY") is True
    assert keychain.api_key("SARVAM_API_KEY") == VALUE


# -- telegram / channels ------------------------------------------------------------------------


def test_load_secret_also_reads_the_keychain(tmp_path, monkeypatch, fake_keychain):
    monkeypatch.delenv("MIG_CHAN_TOKEN", raising=False)
    assert load_secret("MIG_CHAN_TOKEN", tmp_path / "none.env") is None
    fake_keychain.add("AI-OS", "MIG_CHAN_TOKEN", "kc-chan-value-1")
    assert load_secret("MIG_CHAN_TOKEN", tmp_path / "none.env") == "kc-chan-value-1"
    with pytest.raises(ChannelError):
        load_secret("bad name", tmp_path / "none.env")


def test_telegram_token_from_keychain(monkeypatch, fake_keychain, tmp_path):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    section = {"enabled": True}
    with pytest.raises(ChannelError, match="TELEGRAM_BOT_TOKEN is not set") as err:
        build_telegram(section, env_file=tmp_path / "none.env")
    assert "jarvis secrets set" in str(err.value)
    fake_keychain.add("AI-OS", "TELEGRAM_BOT_TOKEN", "123456789:AAH-abcdefghijklmnopqrstuvwxyz0")
    channel = build_telegram(section, env_file=tmp_path / "none.env")
    assert channel is not None
    assert "AAH-abcdefghijklmnop" not in repr(channel)


# -- settings IMAP test -------------------------------------------------------------------------


def test_imap_connection_test_uses_the_resolver(monkeypatch, fake_keychain, project_env):
    from jarvis import settings

    monkeypatch.delenv("MIG_IMAP_PW", raising=False)
    ok, message = settings.test_imap("imap.invalid", 993, "me", "MIG_IMAP_PW", timeout=0.1)
    assert not ok and "MIG_IMAP_PW is not set" in message
    fake_keychain.add("AI-OS", "MIG_IMAP_PW", VALUE)

    def no_network(*a, **k):
        raise OSError("blocked in tests")

    monkeypatch.setattr("imaplib.IMAP4_SSL", no_network)
    ok, message = settings.test_imap("imap.invalid", 993, "me", "MIG_IMAP_PW", timeout=0.1)
    assert "is not set" not in message and VALUE not in message  # got as far as the (failing) connect


def test_nothing_is_exported_into_the_environment(monkeypatch, fake_keychain, project_env):
    monkeypatch.delenv("MIG_ONLY_DOTENV", raising=False)
    project_env.write_text(f"MIG_ONLY_DOTENV={VALUE}\n")
    assert secrets.get_secret("MIG_ONLY_DOTENV").reveal() == VALUE
    assert "MIG_ONLY_DOTENV" not in os.environ
