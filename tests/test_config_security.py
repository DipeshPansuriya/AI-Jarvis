"""P3-07 / C-OJ-14: personal and shared security profile validation.

`personal` is the default and keeps today's behavior: capability checks are
opt-in, so nothing new is refused. `shared` turns the checks on with
default-deny for channels and teams, and it never accepts a wildcard bind.
"""

import copy

import pytest

from jarvis.config import ConfigError, JarvisConfig, security_cfg


def _raw(shipped_cfg: JarvisConfig) -> dict:
    raw = copy.deepcopy(shipped_cfg.raw)
    raw["security"] = {"profile": "personal"}
    return raw


def _shared(shipped_cfg: JarvisConfig) -> dict:
    raw = _raw(shipped_cfg)
    raw["security"] = {"profile": "shared"}
    raw["channels"] = {
        "telegram": {
            "enabled": False,
            "allowed_chat_ids": [],
            "allowed_sender_ids": [],
            "tools": [],
        }
    }
    raw["teams"] = {"enabled": False}
    raw["phone"] = {"enabled": False, "allow_lan": False}
    return raw


def test_personal_is_the_default_profile(shipped_cfg: JarvisConfig):
    raw = copy.deepcopy(shipped_cfg.raw)
    raw.pop("security", None)
    cfg = JarvisConfig.from_dict(raw)
    assert security_cfg(raw) == {
        "profile": "personal",
        "capabilities": {"enabled": False, "default_deny": False, "allow": []},
    }
    # Capability checks are opt-in, so today's behavior is unchanged.
    assert cfg.capability_allowed("channels") is True
    assert cfg.capability_allowed("teams") is True
    assert cfg.teams_cfg() == {"enabled": True}
    # Unknown capability names always fail closed.
    assert cfg.capability_allowed("root") is False


def test_personal_adds_no_new_refusals(shipped_cfg: JarvisConfig):
    raw = _raw(shipped_cfg)
    raw["channels"]["telegram"]["enabled"] = True
    raw["channels"]["telegram"]["allowed_chat_ids"] = ["42"]
    raw["teams"] = {"enabled": True}
    raw["phone"]["allow_lan"] = True
    raw["phone"]["advertise_host"] = "192.168.1.20"
    raw["phone"]["bind_host"] = "192.168.1.20"
    cfg = JarvisConfig.from_dict(raw)
    assert cfg.capability_allowed("channels") is True
    assert cfg.capability_allowed("teams") is True
    assert cfg.teams_cfg()["enabled"] is True


def test_shared_profile_defaults_to_deny(shipped_cfg: JarvisConfig):
    raw = copy.deepcopy(shipped_cfg.raw)
    raw["security"] = {"profile": "shared"}
    raw["channels"] = {"telegram": {"enabled": False, "allowed_chat_ids": []}}
    raw["teams"] = {"enabled": False}
    raw["phone"] = {"enabled": False, "allow_lan": False}
    cfg = JarvisConfig.from_dict(raw)
    assert cfg.security_cfg()["capabilities"] == {
        "enabled": True,
        "default_deny": True,
        "allow": [],
    }
    assert cfg.capability_allowed("channels") is False
    assert cfg.capability_allowed("teams") is False
    assert cfg.teams_cfg()["enabled"] is False


def test_shared_denies_an_enabled_channel_without_a_grant(shipped_cfg: JarvisConfig):
    raw = _shared(shipped_cfg)
    raw["channels"]["telegram"]["enabled"] = True
    raw["channels"]["telegram"]["allowed_chat_ids"] = ["42"]
    with pytest.raises(ConfigError, match="denies channels by default"):
        JarvisConfig.from_dict(raw)


def test_shared_enabled_channel_needs_an_explicit_allowlist(shipped_cfg: JarvisConfig):
    raw = _shared(shipped_cfg)
    raw["security"]["capabilities"] = {"allow": ["channels"]}
    raw["channels"]["telegram"]["enabled"] = True
    with pytest.raises(ConfigError, match="allowed_chat_ids"):
        JarvisConfig.from_dict(raw)


def test_shared_channel_with_a_grant_and_ids_is_allowed(shipped_cfg: JarvisConfig):
    raw = _shared(shipped_cfg)
    raw["security"]["capabilities"] = {"allow": ["channels"]}
    raw["channels"]["telegram"]["enabled"] = True
    raw["channels"]["telegram"]["allowed_chat_ids"] = ["42"]
    cfg = JarvisConfig.from_dict(raw)
    assert cfg.capability_allowed("channels") is True
    assert cfg.capability_allowed("teams") is False


def test_shared_denies_teams_until_granted(shipped_cfg: JarvisConfig):
    raw = _shared(shipped_cfg)
    raw["teams"] = {"enabled": True}
    with pytest.raises(ConfigError, match="denies teams by default"):
        JarvisConfig.from_dict(raw)

    raw["security"]["capabilities"] = {"allow": ["teams"]}
    cfg = JarvisConfig.from_dict(raw)
    assert cfg.teams_cfg()["enabled"] is True
    assert cfg.capability_allowed("teams") is True
    assert cfg.capability_allowed("channels") is False


def test_shared_keeps_the_phone_dashboard_off_the_lan(shipped_cfg: JarvisConfig):
    raw = _shared(shipped_cfg)
    raw["phone"]["allow_lan"] = True
    raw["phone"]["advertise_host"] = "192.168.1.20"
    with pytest.raises(ConfigError, match="off the LAN"):
        JarvisConfig.from_dict(raw)


@pytest.mark.parametrize(
    "key,value",
    [
        ("bind_host", "0.0.0.0"),
        ("bind_host", "::"),
        ("bind_host", "[::]"),
        ("bind_host", "0"),
        ("advertise_host", "0.0.0.0"),
        ("advertise_host", "*"),
    ],
)
def test_shared_never_accepts_a_wildcard_bind(shipped_cfg, key, value):
    raw = _shared(shipped_cfg)
    raw["phone"][key] = value
    with pytest.raises(ConfigError, match="wildcard"):
        JarvisConfig.from_dict(raw)


def test_shared_allows_an_explicit_loopback_bind(shipped_cfg: JarvisConfig):
    raw = _shared(shipped_cfg)
    raw["phone"]["bind_host"] = "127.0.0.1"
    cfg = JarvisConfig.from_dict(raw)
    assert cfg.raw["phone"]["bind_host"] == "127.0.0.1"


def test_shared_checks_can_be_explicitly_turned_off(shipped_cfg: JarvisConfig):
    """An explicit opt-out is honored; the shipped presets still deny by default."""
    raw = _shared(shipped_cfg)
    raw["security"]["capabilities"] = {"enabled": False, "default_deny": False}
    raw["channels"]["telegram"]["enabled"] = True
    raw["channels"]["telegram"]["allowed_chat_ids"] = ["42"]
    raw["teams"] = {"enabled": True}
    cfg = JarvisConfig.from_dict(raw)
    assert cfg.security_cfg()["capabilities"]["enabled"] is False
    assert cfg.capability_allowed("channels") is True
    assert cfg.capability_allowed("teams") is True


def test_security_rejects_unknown_profile_and_capability(shipped_cfg: JarvisConfig):
    raw = _raw(shipped_cfg)
    raw["security"] = {"profile": "server"}
    with pytest.raises(ConfigError, match="security.profile"):
        JarvisConfig.from_dict(raw)

    raw = _raw(shipped_cfg)
    raw["security"] = {"profile": "shared", "capabilities": {"allow": ["channels", "root"]}}
    with pytest.raises(ConfigError, match="unknown"):
        JarvisConfig.from_dict(raw)


@pytest.mark.parametrize(
    "security",
    [
        {"profile": "personal", "capabilities": {"enabled": "yes"}},
        {"profile": "personal", "capabilities": {"default_deny": 1}},
        {"profile": "personal", "capabilities": {"allow": "channels"}},
        {"profile": "personal", "capabilities": []},
    ],
)
def test_security_section_shape_is_validated(shipped_cfg: JarvisConfig, security):
    raw = _raw(shipped_cfg)
    raw["security"] = security
    with pytest.raises(ConfigError):
        JarvisConfig.from_dict(raw)


def test_teams_switch_must_be_boolean(shipped_cfg: JarvisConfig):
    raw = _raw(shipped_cfg)
    raw["teams"] = {"enabled": "yes"}
    with pytest.raises(ConfigError, match="teams.enabled"):
        JarvisConfig.from_dict(raw)
