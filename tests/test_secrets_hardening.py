"""Hardening (row 2397, lane K1): no pasted key in config, safe .env, doctor checks, scrubbed errors."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from fakes import FakeKeychain

from jarvis import doctor_secrets, keychain, secrets
from jarvis import settings as st
from jarvis.media import FalMediaBackend, MediaError

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "config" / "jarvis.yaml"
FAKE_TOKENS = [
    "sk-proj-abcdefghijklmnopqrstuvwx",
    "ghp_" + "A1b2C3d4E5" * 3,
    "AIza" + "SyD-9tSrke72PouQMnMX-a7eZSW0jkFMBWY",
    "hf_" + "aBcDeFgHiJ" * 3,
    "xoxb-1234567890-abcdefghij",
    "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
]


@pytest.fixture()
def store(tmp_path, monkeypatch, fake_keychain):
    override = tmp_path / "config.yaml"
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(override))
    return st.SettingsStore(BASE, user_config=override, keychain=fake_keychain)


# -- settings Save refuses a pasted key in any plain field --------------------------------------


@pytest.mark.parametrize("token", FAKE_TOKENS)
def test_save_refuses_a_token_in_a_text_field(store, token):
    result = store.save({"email.imap.host": token})
    assert result["ok"] is False
    assert token not in result["error"] and token[:6] not in result["error"]
    assert "IMAP host" in result["error"] and "jarvis secrets set" in result["error"]
    assert not store.user_path.exists() or token not in store.user_path.read_text()


def test_save_refuses_a_token_inside_a_list_field(store):
    result = store.save({"browser.allowed_domains": ["example.com", FAKE_TOKENS[0]]})
    assert result["ok"] is False and FAKE_TOKENS[0] not in result["error"]
    result = store.save({"browser.allowed_domains": f"example.com, {FAKE_TOKENS[1]}"})
    assert result["ok"] is False and FAKE_TOKENS[1] not in result["error"]


def test_save_refuses_a_token_for_an_unknown_key_too(store):
    result = store.save({"app.some_new_note": FAKE_TOKENS[2]})
    assert result["ok"] is False and FAKE_TOKENS[2] not in result["error"]


def test_save_still_accepts_normal_text(store):
    assert store.save({"email.imap.host": "imap.fastmail.com", "browser.allowed_domains": ["example.com", "docs.python.org"]})["ok"]
    assert store.save({"memory.dir": "~/.jarvis/memory/long-folder-name-with-dashes-and-words"})["ok"]


def test_sarvam_key_field_is_still_the_one_allowed_secret(store, fake_keychain):
    result = store.save({st.SARVAM_KEY_FIELD: "sk_abcdefgh_" + "a1" * 12})
    assert result["ok"] is True
    assert "sk_abcdefgh" not in store.user_path.read_text()
    assert fake_keychain.items[("AI-OS", "SARVAM_API_KEY")].startswith("sk_abcdefgh")


# -- media reads the api_key_env the shipped config actually names ------------------------------


def test_media_honours_fal_api_key_env(tmp_path, monkeypatch, fake_keychain, shipped_cfg):
    media = dict(shipped_cfg.raw["media"], inbox_dir=str(tmp_path / "i"), usage_log=str(tmp_path / "u.jsonl"))
    media["fal"] = dict(media["fal"], api_key_env="MY_FAL_NAME")
    monkeypatch.delenv("MY_FAL_NAME", raising=False)
    backend = FalMediaBackend(media)
    assert backend.api_key_env == "MY_FAL_NAME"
    with pytest.raises(MediaError, match="MY_FAL_NAME is not set"):
        backend._api_key()


# -- keychain errors never echo the value -------------------------------------------------------


def test_keychain_failure_text_hides_the_password():
    pw = "zz-never-show-this-value-1"

    def runner(argv, **kw):
        return subprocess.CompletedProcess(argv, 1, "", f"failed with -w {pw}")

    with pytest.raises(keychain.KeychainError) as err:
        keychain.SecurityKeychain(runner=runner).add("AI-OS", "FAL_KEY", pw)
    assert pw not in str(err.value)


# -- doctor checks ------------------------------------------------------------------------------


def _runner(code):
    return lambda argv, **kw: subprocess.CompletedProcess(argv, code, "", "")


def test_doctor_env_file_check_states(tmp_path):
    p = tmp_path / ".env"
    assert doctor_secrets.check_env_file(p, runner=_runner(1)).status == "pass"  # no file
    p.write_text("FAL_KEY=value-1234567\n")
    os.chmod(p, 0o600)
    assert doctor_secrets.check_env_file(p, runner=_runner(0)).status == "pass"
    os.chmod(p, 0o644)
    c = doctor_secrets.check_env_file(p, runner=_runner(0))
    assert c.status == "warn" and "chmod 600" in c.fix and "value-1234567" not in (c.detail + c.fix)
    os.chmod(p, 0o600)
    c = doctor_secrets.check_env_file(p, runner=_runner(1))
    assert c.status == "fail" and ".gitignore" in c.fix


def test_doctor_keys_required_missing_fails_optional_missing_does_not(tmp_path):
    kc = FakeKeychain()
    common = dict(env={}, backend=kc, env_file=tmp_path / "none.env")
    raw = {"voice_selection": {"provider": "kokoro", "sarvam": {"api_key_env": "SARVAM_API_KEY"}}}
    c = doctor_secrets.check_keys(raw, **common)
    assert c.status == "pass" and "FAL_KEY" in c.detail and "not set" in c.detail
    raw["voice_selection"]["provider"] = "sarvam"
    c = doctor_secrets.check_keys(raw, **common)
    assert c.status == "fail" and "SARVAM_API_KEY" in c.detail and "jarvis secrets set SARVAM_API_KEY" in c.fix
    kc.add("AI-OS", "SARVAM_API_KEY", "kc-value-for-sarvam-1")
    c = doctor_secrets.check_keys(raw, **common)
    assert c.status == "pass" and "SARVAM_API_KEY (keychain)" in c.detail
    assert "kc-value-for-sarvam-1" not in c.detail + c.fix


def test_doctor_keys_follow_enabled_features(tmp_path):
    raw = {
        "email": {"enabled": True, "backend": "imap", "imap": {"password_env": "MAIL_PASS_X"}},
        "media": {"enabled": True, "backend": "fal", "fal": {"api_key_env": "FAL_KEY"}},
        "channels": {"telegram": {"enabled": True, "token_env": "TELEGRAM_BOT_TOKEN"}},
    }
    c = doctor_secrets.check_keys(raw, env={"FAL_KEY": "x" * 12}, backend=FakeKeychain(), env_file=tmp_path / "n.env")
    assert c.status == "fail"
    assert "MAIL_PASS_X" in c.detail and "TELEGRAM_BOT_TOKEN" in c.detail and "FAL_KEY (env)" in c.detail


def test_doctor_run_all_never_raises_and_has_two_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_ENV_FILE", str(tmp_path / "none.env"))
    checks = doctor_secrets.run_checks({})
    assert [c.name for c in checks] == ["secrets file", "secrets"]
    assert all(c.status in ("pass", "warn", "fail") for c in checks)
