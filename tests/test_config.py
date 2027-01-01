"""Config acceptance: five stages selectable by name, two LLM profiles,
wake-word slot kept, and no model names or endpoints hardcoded in stage code."""

from pathlib import Path

import pytest

from jarvis.config import JarvisConfig, ConfigError
from jarvis.stages import REGISTRIES

STAGE_SRC = Path(__file__).resolve().parents[1] / "src" / "jarvis" / "stages"


def test_config_selects_every_stage_by_name(shipped_cfg: JarvisConfig):
    stages = shipped_cfg.raw["pipeline"]["stages"]
    assert set(stages) == {"wake", "vad", "stt", "tts"}
    for stage, name in stages.items():
        assert name in REGISTRIES[stage], f"stage {stage!r}: unknown name {name!r}"
    # LLM is selected by profile name; every profile names a registered client.
    for profile_name, profile in shipped_cfg.raw["llm"]["profiles"].items():
        assert profile["stage"] in REGISTRIES["llm"], profile_name


def test_two_llm_profiles_ship_with_required_endpoints(cfg: JarvisConfig):
    profiles = cfg.raw["llm"]["profiles"]
    assert {"ollama", "splash"} <= set(profiles)
    assert profiles["ollama"]["base_url"] == "http://localhost:11434"
    assert profiles["splash"]["base_url"] == "http://127.0.0.1:8000/v1"
    # ollama stays the default working profile until Splash bring-up is proven.
    assert cfg.raw["llm"]["active_profile"] in {"ollama", "splash"}


def test_wake_word_enabled_by_default(shipped_cfg: JarvisConfig):
    """2026-12-15: the shipped config ships with "hey jarvis" wake word ON."""
    ww = shipped_cfg.raw["wake"]["wake_word"]
    assert ww["enabled"] is True
    assert ww["engine"] == "openwakeword"
    assert ww["model"] == "hey_jarvis_v0.1"
    assert shipped_cfg.raw["pipeline"]["stages"]["wake"] == "openwakeword"
    # 2026-12-15: 0.5 -> 0.4 after live testing on a quiet mic (the Settings
    # panel's "Test wake word" shows the real score).
    assert ww["threshold"] == 0.4
    assert ww["fallback_to_push_to_talk"] is True


def test_model_versions_named_in_config(cfg: JarvisConfig):
    assert cfg.raw["stt"]["faster_whisper"]["model"]
    assert cfg.raw["tts"]["kokoro"]["model_repo"]
    assert cfg.raw["tts"]["kokoro"]["voice"]
    assert cfg.raw["llm"]["profiles"]["ollama"]["model"]
    assert cfg.raw["vad"]["silero"]["model_version"]


def test_no_model_names_or_endpoints_hardcoded_in_stage_code():
    # Stage/client NAMES selected from config (e.g. "ollama_native") are fine;
    # concrete model names, endpoints and ports are not.
    forbidden = [
        "localhost:11434",
        "127.0.0.1:8000",
        ":11434",
        ":8000",
        "kimi",
        "qwen",
        "llama3",
        "hexgrad",
        "gpt-",
    ]
    for py in sorted(STAGE_SRC.glob("*.py")):
        text = py.read_text()
        for token in forbidden:
            assert token not in text, f"{py.name} hardcodes {token!r}; it belongs in config"


def test_unknown_profile_raises(cfg: JarvisConfig):
    with pytest.raises(ConfigError):
        cfg.llm_profile("nope")


# ---------- phase 3.1 sections: calendar / media ----------


def test_phase3_sections_are_optional_and_disabled(cfg: JarvisConfig):
    import copy

    raw = copy.deepcopy(cfg.raw)
    raw.pop("calendar")
    raw.pop("media")
    c = JarvisConfig.from_dict(raw)
    assert c.calendar_cfg()["enabled"] is False
    assert c.media_cfg()["enabled"] is False


def test_shipped_calendar_and_media_defaults(cfg: JarvisConfig):
    assert cfg.calendar_cfg()["backend"] == "apple"
    assert cfg.calendar_cfg()["read_only"] is True
    assert cfg.calendar_cfg()["apple"]["prompt_for_access"] is False
    media = cfg.media_cfg()
    assert media["backend"] == "fal"
    assert media["caps"]["monthly_usd"] == 25.0
    assert media["caps"]["per_request_usd"] == {"image": 0.05, "video": 1.5}
    assert media["fal"]["video"]["enabled"] is False
    assert media["fal"]["api_key_env"] == "FAL_KEY"


def _with_section(cfg: JarvisConfig, section: str, value: dict) -> JarvisConfig:
    import copy

    raw = copy.deepcopy(cfg.raw)
    raw[section] = value
    return JarvisConfig.from_dict(raw)


def test_calendar_unknown_backend_rejected(cfg: JarvisConfig):
    cal = cfg.calendar_cfg()
    cal["backend"] = "outlook"
    with pytest.raises(ConfigError, match="calendar.backend"):
        _with_section(cfg, "calendar", cal)


def test_calendar_write_mode_rejected(cfg: JarvisConfig):
    cal = cfg.calendar_cfg()
    cal["read_only"] = False
    with pytest.raises(ConfigError, match="read_only"):
        _with_section(cfg, "calendar", cal)


def test_calendar_bad_fixture_rejected(cfg: JarvisConfig):
    cal = cfg.calendar_cfg()
    cal["backend"] = "fake"
    cal["fake"] = {"fixtures": [{"title": "no times"}]}
    with pytest.raises(ConfigError, match="fixtures"):
        _with_section(cfg, "calendar", cal)


def test_calendar_calendar_names_must_be_strings(cfg: JarvisConfig):
    cal = cfg.calendar_cfg()
    cal["apple"]["calendars"] = [1, 2]
    with pytest.raises(ConfigError, match="calendars"):
        _with_section(cfg, "calendar", cal)


def test_media_unknown_backend_rejected(cfg: JarvisConfig):
    media = cfg.media_cfg()
    media["backend"] = "runway"
    with pytest.raises(ConfigError, match="media.backend"):
        _with_section(cfg, "media", media)


def test_media_missing_per_request_cap_rejected(cfg: JarvisConfig):
    media = cfg.media_cfg()
    media["caps"]["per_request_usd"].pop("video")
    with pytest.raises(ConfigError, match="per_request_usd.video"):
        _with_section(cfg, "media", media)


def test_media_nonpositive_monthly_cap_rejected(cfg: JarvisConfig):
    media = cfg.media_cfg()
    media["caps"]["monthly_usd"] = 0
    with pytest.raises(ConfigError, match="monthly_usd"):
        _with_section(cfg, "media", media)


def test_media_alert_fraction_bounds(cfg: JarvisConfig):
    media = cfg.media_cfg()
    media["caps"]["alert_fraction"] = 1.5
    with pytest.raises(ConfigError, match="alert_fraction"):
        _with_section(cfg, "media", media)


def test_media_unknown_pricing_mode_rejected(cfg: JarvisConfig):
    media = cfg.media_cfg()
    media["fal"]["image"]["pricing"]["mode"] = "per_token"
    with pytest.raises(ConfigError, match="pricing.mode"):
        _with_section(cfg, "media", media)


def test_media_video_enabled_requires_endpoint(cfg: JarvisConfig):
    media = cfg.media_cfg()
    media["fal"]["video"]["enabled"] = True
    media["fal"]["video"]["endpoint"] = ""
    with pytest.raises(ConfigError, match="video.endpoint"):
        _with_section(cfg, "media", media)


# ---------- phase 3.2 sections: email / browser ----------


def test_phase32_sections_are_optional_and_disabled(cfg: JarvisConfig):
    import copy

    raw = copy.deepcopy(cfg.raw)
    raw.pop("email")
    raw.pop("browser")
    c = JarvisConfig.from_dict(raw)
    assert c.email_cfg()["enabled"] is False
    assert c.browser_cfg()["enabled"] is False


def test_shipped_email_and_browser_defaults(cfg: JarvisConfig):
    # Read the shipped file without a ~/.jarvis/config.yaml override so the
    # assertions stay about the tracked defaults.
    shipped = JarvisConfig.load(
        Path(__file__).resolve().parents[1] / "config" / "jarvis.yaml",
        user_config=False,
    )
    email = shipped.email_cfg()
    assert email["backend"] == "fake"
    assert email["limit"] == 10
    assert email["body_char_limit"] == 4000
    assert email["imap"]["password_env"] == "JARVIS_EMAIL_PASSWORD"
    assert email["imap"]["port"] == 993
    browser = shipped.browser_cfg()
    assert browser["backend"] == "fake"
    assert browser["dry_run"] is True
    assert browser["deny_categories"] == ["banking", "payments", "passwords"]
    assert browser["max_steps"] == 20 and browser["max_pages"] == 10
    assert browser["allowed_domains"] == [] and browser["denied_domains"] == []
    assert browser["profile_dir"].endswith("browser/profile")
    assert browser["audit_log"].endswith("audit.jsonl")
    assert browser["headless"] is True and browser["timeout_s"] == 30
    assert browser["max_text_chars"] == 200000 and browser["max_links"] == 100


def test_user_config_override_merges_over_shipped(tmp_path, monkeypatch):
    override = tmp_path / "user-config.yaml"
    override.write_text(
        "email:\n"
        "  backend: imap\n"
        "  imap:\n"
        "    host: imap.fastmail.com\n"
        "    username: me@fastmail.com\n"
    )
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(override))
    config_path = Path(__file__).resolve().parents[1] / "config" / "jarvis.yaml"
    merged = JarvisConfig.load(config_path)
    assert merged.email_cfg()["backend"] == "imap"
    assert merged.email_cfg()["imap"]["host"] == "imap.fastmail.com"
    # Other sections are untouched, and the override is opt-out.
    assert merged.browser_cfg()["backend"] == "fake"
    plain = JarvisConfig.load(config_path, user_config=False)
    assert plain.email_cfg()["imap"]["host"] == ""


def test_email_unknown_backend_rejected(cfg: JarvisConfig):
    email = cfg.email_cfg()
    email["backend"] = "graph"
    with pytest.raises(ConfigError, match="email.backend"):
        _with_section(cfg, "email", email)


@pytest.mark.parametrize("key", ["password", "pass", "secret", "token", "api_key"])
def test_email_password_in_config_is_rejected(cfg: JarvisConfig, key):
    email = cfg.email_cfg()
    email["imap"][key] = "hunter2"
    with pytest.raises(ConfigError, match="password_env"):
        _with_section(cfg, "email", email)
    email = cfg.email_cfg()
    email[key] = "hunter2"
    with pytest.raises(ConfigError, match="password_env"):
        _with_section(cfg, "email", email)


@pytest.mark.parametrize("value", ["hunter2!", "not a name", "", 123, "JARVIS_EMAIL_PASSWORD\n"])
def test_email_password_env_must_be_a_name(cfg: JarvisConfig, value):
    email = cfg.email_cfg()
    email["imap"]["password_env"] = value
    with pytest.raises(ConfigError, match="password_env"):
        _with_section(cfg, "email", email)


def test_voice_sarvam_api_key_env_must_be_a_name(cfg: JarvisConfig):
    """J-46: `$` let a trailing newline through; the env-var NAME must be exact."""
    import copy

    raw = copy.deepcopy(cfg.raw)
    raw["voice_selection"]["sarvam"]["api_key_env"] = "SARVAM_API_KEY\n"
    with pytest.raises(ConfigError, match="api_key_env"):
        JarvisConfig.from_dict(raw)


def test_email_enabled_imap_requires_host_and_username(cfg: JarvisConfig):
    email = cfg.email_cfg()
    email["enabled"] = True
    email["backend"] = "imap"
    with pytest.raises(ConfigError, match="email.imap.host"):
        _with_section(cfg, "email", email)
    email["imap"]["host"] = "imap.example.com"
    with pytest.raises(ConfigError, match="email.imap.username"):
        _with_section(cfg, "email", email)


def test_email_bad_port_and_fixture_rejected(cfg: JarvisConfig):
    email = cfg.email_cfg()
    email["imap"]["port"] = 70000
    with pytest.raises(ConfigError, match="email.imap.port"):
        _with_section(cfg, "email", email)
    email = cfg.email_cfg()
    email["fake"] = {"fixtures": [{"subject": "no uid"}]}
    with pytest.raises(ConfigError, match="needs a uid"):
        _with_section(cfg, "email", email)


def test_email_limit_bounds(cfg: JarvisConfig):
    email = cfg.email_cfg()
    email["limit"] = 0
    with pytest.raises(ConfigError, match="email.limit"):
        _with_section(cfg, "email", email)
    email["limit"] = 51
    with pytest.raises(ConfigError, match="email.limit"):
        _with_section(cfg, "email", email)


def test_browser_unknown_backend_rejected(cfg: JarvisConfig):
    browser = cfg.browser_cfg()
    browser["backend"] = "selenium"
    with pytest.raises(ConfigError, match="browser.backend"):
        _with_section(cfg, "browser", browser)


def test_browser_caps_must_be_positive_integers(cfg: JarvisConfig):
    browser = cfg.browser_cfg()
    browser["max_pages"] = 0
    with pytest.raises(ConfigError, match="max_pages"):
        _with_section(cfg, "browser", browser)
    browser = cfg.browser_cfg()
    browser["max_steps"] = True  # bool is not an integer here
    with pytest.raises(ConfigError, match="max_steps"):
        _with_section(cfg, "browser", browser)
    browser = cfg.browser_cfg()
    browser["max_duration_s"] = 0
    with pytest.raises(ConfigError, match="max_duration_s"):
        _with_section(cfg, "browser", browser)


def test_browser_unknown_deny_category_rejected(cfg: JarvisConfig):
    browser = cfg.browser_cfg()
    browser["deny_categories"] = ["banking", "gambling"]
    with pytest.raises(ConfigError, match="deny_categories"):
        _with_section(cfg, "browser", browser)


def test_browser_deny_categories_cannot_be_empty(cfg: JarvisConfig):
    browser = cfg.browser_cfg()
    browser["deny_categories"] = []
    with pytest.raises(ConfigError, match="must not be empty"):
        _with_section(cfg, "browser", browser)


def test_browser_domain_lists_must_be_strings(cfg: JarvisConfig):
    browser = cfg.browser_cfg()
    browser["allowed_domains"] = ["ok.example", 5]
    with pytest.raises(ConfigError, match="allowed_domains"):
        _with_section(cfg, "browser", browser)
    browser = cfg.browser_cfg()
    browser["denied_domains"] = [""]
    with pytest.raises(ConfigError, match="denied_domains"):
        _with_section(cfg, "browser", browser)


def test_browser_fake_pages_shape(cfg: JarvisConfig):
    browser = cfg.browser_cfg()
    browser["fake"] = {"pages": {"not-a-url": {"text": "x"}}}
    with pytest.raises(ConfigError, match="http"):
        _with_section(cfg, "browser", browser)
    browser = cfg.browser_cfg()
    browser["fake"] = {"pages": {"https://example.com": {"text": 5}}}
    with pytest.raises(ConfigError, match="text must be a string"):
        _with_section(cfg, "browser", browser)
    browser = cfg.browser_cfg()
    browser["fake"] = {"pages": {"https://example.com": {"links": "nope"}}}
    with pytest.raises(ConfigError, match="links"):
        _with_section(cfg, "browser", browser)


def test_browser_dry_run_must_be_bool_and_ttl_positive(cfg: JarvisConfig):
    browser = cfg.browser_cfg()
    browser["dry_run"] = "yes"
    with pytest.raises(ConfigError, match="dry_run"):
        _with_section(cfg, "browser", browser)
    browser = cfg.browser_cfg()
    browser["approval_ttl_s"] = 0
    with pytest.raises(ConfigError, match="approval_ttl_s"):
        _with_section(cfg, "browser", browser)


def test_browser_paths_must_be_non_empty(cfg: JarvisConfig):
    browser = cfg.browser_cfg()
    browser["audit_log"] = ""
    with pytest.raises(ConfigError, match="audit_log"):
        _with_section(cfg, "browser", browser)
    browser = cfg.browser_cfg()
    browser["profile_dir"] = ""
    with pytest.raises(ConfigError, match="profile_dir"):
        _with_section(cfg, "browser", browser)


def test_kokoro_stage_cfg_requires_model_repo_from_config(cfg: JarvisConfig):
    import copy

    from jarvis.stages import _kokoro_stage_cfg

    assert _kokoro_stage_cfg(cfg)["model_repo"] == cfg.raw["tts"]["kokoro"]["model_repo"]
    raw = copy.deepcopy(cfg.raw)
    del raw["tts"]["kokoro"]["model_repo"]
    with pytest.raises(ConfigError, match="model_repo"):
        _kokoro_stage_cfg(JarvisConfig.from_dict(raw))


class _FakeKeychain:
    def __init__(self, stored=None):
        self.stored = stored

    def get(self, service, account):
        return self.stored


def test_sarvam_key_available_reads_the_keychain_without_env(monkeypatch):
    from jarvis.config import sarvam_key_available

    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    raw = {"voice_selection": {"provider": "sarvam", "sarvam": {"api_key_env": "SARVAM_API_KEY"}}}
    assert sarvam_key_available(raw, _FakeKeychain("dummy-key")) is True
    assert sarvam_key_available(raw, _FakeKeychain(None)) is False
    assert sarvam_key_available(raw, _FakeKeychain("   ")) is False


def test_bug17_yaml_error_is_one_clean_line(tmp_path):
    from jarvis.config import ConfigError, JarvisConfig

    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [unclosed\nb: 2\n")
    with pytest.raises(ConfigError) as exc:
        JarvisConfig.load(bad, user_config=False)
    msg = str(exc.value)
    assert "\n" not in msg and msg.startswith("invalid YAML in") and "line" in msg
    assert len(msg) < 300


def test_strict_bool_fails_closed():
    from jarvis.config import strict_bool

    assert [strict_bool(v) for v in (True, "true", "YES", " on ", "1")] == [True] * 5
    assert [strict_bool(v) for v in (False, "false", "no", "0", 0, 1, [], {}, "maybe", "")] == [False] * 10
    assert strict_bool(None, default=True) is True


def test_j70_required_sections_and_profiles_must_be_mappings(shipped_cfg):
    """A malformed section/shape is a ConfigError, never AttributeError or TypeError.

    A hand-edited file (or a user override deep-merged over the shipped config)
    can replace a whole section with a string, a list, a number or null; every
    consumer of the section calls ``.get`` on it, so validation has to refuse it
    up front with a message that names the section.
    """
    import copy

    for section in ("pipeline", "wake", "vad", "stt", "llm", "tts"):
        for value in ("nope", ["nope"], 5, None):
            raw = copy.deepcopy(shipped_cfg.raw)
            raw[section] = value
            with pytest.raises(ConfigError) as excinfo:
                JarvisConfig.from_dict(raw)
            assert section in str(excinfo.value)
    for profile in (None, 3, "stage", ["stage"]):
        raw = copy.deepcopy(shipped_cfg.raw)
        raw["llm"] = {**raw["llm"], "profiles": {"broken": profile}}
        with pytest.raises(ConfigError) as excinfo:
            JarvisConfig.from_dict(raw)
        assert "broken" in str(excinfo.value)


def test_j70_a_hostile_file_never_escapes_as_a_traceback(tmp_path):
    path = tmp_path / "hostile.yaml"
    path.write_text("pipeline: [1, 2]\nwake: {}\nvad: {}\nstt: {}\nllm: {}\ntts: {}\n")
    with pytest.raises(ConfigError):
        JarvisConfig.load(path, user_config=False)
