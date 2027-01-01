"""App-entered Sarvam key: Keychain storage, env precedence, removal.

Contract under test:
  * Settings > Voice's password field stores the key in the Keychain
    (service AI-OS, account SARVAM_API_KEY) and writes only the env-var NAME
    + enabled flag to the override - never the key.
  * The Sarvam stage resolves the key from the env var first, then the
    Keychain; with neither it raises a clear funding error.
  * Remove key deletes the Keychain item and disables Sarvam (provider + TTS
    stage -> Kokoro), and refuses to run without confirmation.

No real key and no `security` calls: the Keychain is a fake, and the real
backend is exercised through an injected runner that records argv.
"""

import subprocess
from pathlib import Path

import numpy as np
import pytest
from fakes import FakeKeychain, FakeTransport

from jarvis import keychain
from jarvis.config import JarvisConfig
from jarvis.keychain import (
    KEYCHAIN_ACCOUNT,
    KEYCHAIN_SERVICE,
    SecurityKeychain,
)
from jarvis.settings import (
    SARVAM_API_KEY_ENV,
    SARVAM_KEY_FIELD,
    SettingsStore,
    field_groups,
    remove_sarvam_key,
)
from jarvis.stages import SarvamStt, SarvamTts
from jarvis.stages.base import AudioClip
from jarvis.stages.sarvam import SarvamFundingError

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "config" / "jarvis.yaml"

SECRET = "sk-test-never-write-this-to-config"


@pytest.fixture()
def store(tmp_path, monkeypatch, fake_keychain):
    override = tmp_path / "config.yaml"
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(override))
    return SettingsStore(BASE, user_config=override, keychain=fake_keychain)


def _tts_cfg(**overrides) -> dict:
    cfg = {
        "model": "bulbul:v3",
        "persona": "ritu",
        "api_key_env": "SARVAM_API_KEY",
        "language": "en",
        "sample_rate": 22050,
        "max_text_chars": 2500,
        "price_usd_per_million_chars": 0.0,
        "caps": {
            "enabled": True,
            "per_request_usd": 0.05,
            "monthly_usd": 5.0,
            "alert_fraction": 0.8,
        },
        "usage_log": None,
        "enabled": True,
    }
    cfg.update(overrides)
    return cfg


def _stt_cfg(**overrides) -> dict:
    cfg = {
        "model": "saaras:v4",
        "language": "en",
        "api_key_env": "SARVAM_API_KEY",
        "sample_rate": 16000,
        "price_usd_per_million_chars": 0.0,
        "caps": {
            "enabled": True,
            "per_request_usd": 0.05,
            "monthly_usd": 5.0,
            "alert_fraction": 0.8,
        },
        "usage_log": None,
        "enabled": True,
    }
    cfg.update(overrides)
    return cfg


def _completed(returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(
        args=[], returncode=returncode, stdout=stdout, stderr=stderr
    )


class RecordingRunner:
    """Records argv and returns canned responses; never runs security."""

    def __init__(self, responses=None):
        self.calls: list[list[str]] = []
        self.responses = list(responses or [])

    def __call__(self, argv, **kwargs):
        self.calls.append(argv)
        if self.responses:
            return self.responses.pop(0)
        return _completed()


# ---------------------------------------------------------------------------
# the `security` command contract (argv, exit codes, no shell)
# ---------------------------------------------------------------------------


def test_security_keychain_uses_the_documented_commands():
    hexed = "sk-secret".encode().hex()
    runner = RecordingRunner(
        [
            _completed(),  # add (security -i, value as hex on stdin)
            _completed(stdout="sk-secret\n"),  # read-back after add
            _completed(stdout="sk-from-keychain\n"),  # find
            _completed(),  # delete
        ]
    )
    backend = SecurityKeychain(runner=runner)

    backend.add(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT, "sk-secret")
    # the value is never in argv (it would show in `ps`): it goes on stdin of `security -i`, hex encoded
    assert runner.calls[0] == ["/usr/bin/security", "-i"]
    assert all("sk-secret" not in " ".join(call) for call in runner.calls)
    assert runner.calls[1] == [
        "/usr/bin/security",
        "find-generic-password",
        "-s",
        "AI-OS",
        "-a",
        "SARVAM_API_KEY",
        "-w",
    ]
    assert hexed  # (stdin content is asserted in test_keychain_stdin.py)

    assert backend.get(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT) == "sk-from-keychain"
    assert runner.calls[2] == runner.calls[1]

    got = backend.delete(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
    assert got is True
    assert runner.calls[3] == [
        "/usr/bin/security",
        "delete-generic-password",
        "-s",
        "AI-OS",
        "-a",
        "SARVAM_API_KEY",
    ]


def test_security_keychain_not_found_is_none_and_idempotent_delete():
    runner = RecordingRunner(
        [
            _completed(44, stderr="security: The specified item could not be found."),
            _completed(44, stderr="security: The specified item could not be found."),
        ]
    )
    backend = SecurityKeychain(runner=runner)
    assert backend.get(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT) is None
    got = backend.delete(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
    assert got is True


def test_security_keychain_real_errors_raise_without_leaking_the_secret():
    runner = RecordingRunner(
        [_completed(128, stderr="security: errSecInternalComponent")]
    )
    backend = SecurityKeychain(runner=runner)
    with pytest.raises(keychain.KeychainError) as exc:
        backend.add(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT, "sk-should-not-leak")
    assert "sk-should-not-leak" not in str(exc.value)


# ---------------------------------------------------------------------------
# Settings > Voice save: store, config shape, provider readiness
# ---------------------------------------------------------------------------


def test_save_key_stores_in_keychain_and_keeps_config_name_only(store, fake_keychain):
    result = store.save({SARVAM_KEY_FIELD: SECRET})
    assert result["ok"], result
    assert result["secret_saved"] is True

    # Keychain: service AI-OS, account SARVAM_API_KEY, exact value.
    assert fake_keychain.items[(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)] == SECRET
    assert fake_keychain.add_calls == [(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT, SECRET)]

    # Config: only the NAME + enabled flag, no key, provider untouched.
    merged = store.merged()
    sarvam = merged["voice_selection"]["sarvam"]
    assert sarvam["api_key_env"] == SARVAM_API_KEY_ENV == "SARVAM_API_KEY"
    assert sarvam["enabled"] is True
    assert merged["voice_selection"]["provider"] == "kokoro"  # becomes selectable
    assert merged["pipeline"]["stages"]["tts"] == "kokoro"

    text = store.user_path.read_text()
    assert SECRET not in text
    assert "api_key_env: SARVAM_API_KEY" in text
    assert "api_key:" not in text
    assert "voice_selection.sarvam.api_key" not in text  # the field is not config


def test_save_key_and_provider_together_still_stores_no_secret(
    store, fake_keychain, monkeypatch
):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    result = store.save(
        {SARVAM_KEY_FIELD: SECRET, "voice_selection.provider": "sarvam"}
    )
    assert result["ok"], result
    merged = store.merged()
    assert merged["voice_selection"]["provider"] == "sarvam"
    assert merged["pipeline"]["stages"]["tts"] == "sarvam"
    assert merged["voice_selection"]["sarvam"]["api_key_env"] == "SARVAM_API_KEY"
    assert SECRET not in store.user_path.read_text()


def test_env_only_save_does_not_write_the_keychain(store, fake_keychain, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "sk-env-only")
    result = store.save({"voice_selection.provider": "sarvam"})
    assert result["ok"], result
    # The env-only path keeps working and must not touch the Keychain.
    assert fake_keychain.add_calls == []
    assert fake_keychain.items == {}
    assert "sk-env-only" not in store.user_path.read_text()


def test_sarvam_is_savable_from_the_keychain_without_env(
    store, fake_keychain, monkeypatch
):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    fake_keychain.set(SECRET)
    result = store.save({"voice_selection.provider": "sarvam"})
    assert result["ok"], result
    merged = store.merged()
    assert merged["voice_selection"]["provider"] == "sarvam"
    assert merged["pipeline"]["stages"]["tts"] == "sarvam"
    assert SECRET not in store.user_path.read_text()


def test_save_sarvam_refused_without_env_or_keychain(store, fake_keychain, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    result = store.save({"voice_selection.provider": "sarvam"})
    assert result["ok"] is False
    assert "SARVAM_API_KEY" in result["error"]
    assert "Keychain" in result["error"]
    assert not store.user_path.exists()
    assert fake_keychain.items == {}


def test_empty_key_field_keeps_the_stored_key(store, fake_keychain):
    assert store.save({SARVAM_KEY_FIELD: "sk-first"})["ok"]
    adds = len(fake_keychain.add_calls)
    result = store.save({SARVAM_KEY_FIELD: ""})
    assert result["ok"], result
    assert fake_keychain.items[(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)] == "sk-first"
    assert len(fake_keychain.add_calls) == adds  # empty is not a delete


def test_provider_field_is_disabled_without_key_and_enabled_with_it(
    store, fake_keychain, monkeypatch
):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)

    def disabled():
        groups = {g.title: g for g in field_groups(
            store.merged(), keychain_backend=fake_keychain
        )}
        provider = next(
            f for f in groups["Voice"].fields
            if f.key == "voice_selection.provider"
        )
        return provider.disabled

    assert "sarvam" in disabled()
    fake_keychain.set(SECRET)
    assert disabled() == {}
    monkeypatch.setenv("SARVAM_API_KEY", "sk-env")
    assert disabled() == {}


# ---------------------------------------------------------------------------
# stage resolution: env first, then Keychain, then a clear error
# ---------------------------------------------------------------------------


def test_api_key_helper_prefers_env_then_keychain(fake_keychain, monkeypatch):
    fake_keychain.set(SECRET)
    monkeypatch.setenv("SARVAM_API_KEY", "sk-env")
    assert keychain.api_key("SARVAM_API_KEY", fake_keychain) == "sk-env"
    monkeypatch.delenv("SARVAM_API_KEY")
    assert keychain.api_key("SARVAM_API_KEY", fake_keychain) == SECRET
    assert keychain.key_available("SARVAM_API_KEY", fake_keychain) is True


def test_api_key_custom_env_still_falls_back_to_the_canonical_keychain(
    fake_keychain, monkeypatch
):
    fake_keychain.set(SECRET)
    monkeypatch.delenv("MY_SARVAM_KEY", raising=False)
    # The Keychain item is fixed to account SARVAM_API_KEY; the env NAME stays
    # configurable for env-only setups, so the canonical item is the fallback.
    assert keychain.api_key("MY_SARVAM_KEY", fake_keychain) == SECRET


def test_stage_env_takes_precedence_over_keychain(fake_keychain, monkeypatch):
    fake_keychain.set(SECRET)
    monkeypatch.setenv("SARVAM_API_KEY", "sk-env")
    transport = FakeTransport()
    SarvamTts(_tts_cfg(), transport=transport, keychain=fake_keychain).synthesize("hello")
    assert transport.calls[0]["headers"]["API-Subscription-Key"] == "sk-env"


def test_stage_falls_back_to_keychain(fake_keychain, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    fake_keychain.set(SECRET)
    transport = FakeTransport()
    SarvamTts(_tts_cfg(), transport=transport, keychain=fake_keychain).synthesize("hello")
    assert transport.calls[0]["headers"]["API-Subscription-Key"] == SECRET


def test_stt_stage_falls_back_to_keychain(fake_keychain, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    fake_keychain.set(SECRET)
    transport = FakeTransport(response={"transcript": "hello",
                                        "language_code": "en-IN"})
    stt = SarvamStt(_stt_cfg(), transport=transport, keychain=fake_keychain)
    clip = AudioClip(
        samples=np.zeros(1600, dtype="float32"),
        sample_rate=16000,
        source="test",
    )
    transcript = stt.transcribe(clip)
    assert transcript.text == "hello"
    assert transport.calls[0]["headers"]["API-Subscription-Key"] == SECRET


def test_stage_clear_error_without_env_or_keychain(fake_keychain, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    tts = SarvamTts(_tts_cfg(), transport=FakeTransport(), keychain=fake_keychain)
    with pytest.raises(SarvamFundingError) as exc:
        tts.synthesize("hello")
    message = str(exc.value)
    assert "SARVAM_API_KEY" in message
    assert "Keychain" in message
    assert "AI-OS" in message
    assert "Settings > Voice" in message
    assert SECRET not in message


# ---------------------------------------------------------------------------
# Remove key
# ---------------------------------------------------------------------------


def test_remove_key_deletes_and_disables(store, fake_keychain):
    fake_keychain.set(SECRET)
    assert store.save({"voice_selection.provider": "sarvam"})["ok"]

    result = remove_sarvam_key(store, keychain_backend=fake_keychain)
    assert result["ok"], result
    assert result["deleted"] is True
    assert fake_keychain.items == {}
    assert fake_keychain.delete_calls == [(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)]

    merged = store.merged()
    assert merged["voice_selection"]["provider"] == "kokoro"
    assert merged["pipeline"]["stages"]["tts"] == "kokoro"
    assert merged["voice_selection"]["sarvam"]["enabled"] is False
    # Still NAME-only in the override.
    assert SECRET not in store.user_path.read_text()
    # And the result is a valid config.
    JarvisConfig.from_dict(store.merged(), BASE)


def test_remove_key_requires_confirmation(store, fake_keychain):
    fake_keychain.set(SECRET)
    assert store.save({"voice_selection.provider": "sarvam"})["ok"]

    result = remove_sarvam_key(
        store, keychain_backend=fake_keychain, confirmed=False
    )
    assert result["ok"] is False
    assert result["deleted"] is False
    assert fake_keychain.contains(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
    assert store.merged()["voice_selection"]["provider"] == "sarvam"
    assert store.merged()["voice_selection"]["sarvam"]["enabled"] is True

def test_save_key_and_sarvam_model_together(store, fake_keychain, monkeypatch):
    from jarvis.settings import TTS_MODEL_KEY

    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    result = store.save(
        {
            SARVAM_KEY_FIELD: SECRET,
            "voice_selection.provider": "sarvam",
            TTS_MODEL_KEY: "bulbul:v3",
        }
    )
    assert result["ok"], result
    merged = store.merged()
    assert merged["voice_selection"]["provider"] == "sarvam"
    assert merged["voice_selection"]["sarvam"]["tts"]["model"] == "bulbul:v3"
    assert SECRET not in store.user_path.read_text()


def test_remove_key_fails_closed_when_delete_raises(store, fake_keychain):
    class _DeleteFails(FakeKeychain):
        def delete(self, service, account):
            self.delete_calls.append((service, account))
            raise keychain.KeychainError("keychain denied by test")

    fake_keychain.set(SECRET)
    assert store.save({"voice_selection.provider": "sarvam"})["ok"]

    result = remove_sarvam_key(store, keychain_backend=_DeleteFails())
    assert result["ok"] is False
    assert "denied" in result["error"]
    # Sarvam is turned off even though the item could not be deleted: fail
    # closed, and the UI can show the error without leaving Sarvam live.
    assert store.merged()["voice_selection"]["sarvam"]["enabled"] is False
    assert store.merged()["voice_selection"]["provider"] == "kokoro"
