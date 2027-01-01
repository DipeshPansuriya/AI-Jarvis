"""Row 2385 W2: the shipped `killswitch:` and `egress:` sections and their validation."""

import copy

import pytest

from jarvis.config import ConfigError, JarvisConfig


def test_shipped_defaults(shipped_cfg):
    ks = shipped_cfg.raw["killswitch"]
    assert ks["enabled"] is True and ks["window_s"] == 1.5
    assert ks["acting_wait_s"] >= 0 and ks["acting_max_hold_s"] > 0
    eg = shipped_cfg.raw["egress"]
    assert eg["enabled"] is True and eg["persist"] is False and eg["allow_private_hosts"] == []
    assert 10 <= eg["cap"] <= 5000


@pytest.mark.parametrize("section,key,value", [
    ("killswitch", "enabled", "yes"), ("killswitch", "window_s", "fast"), ("killswitch", "window_s", 0),
    ("killswitch", "window_s", 99), ("killswitch", "acting_wait_s", -1), ("killswitch", "acting_max_hold_s", 0),
    ("egress", "enabled", 1), ("egress", "persist", "no"), ("egress", "cap", 3), ("egress", "cap", "x"),
    ("egress", "allow_private_hosts", "nas.lan"), ("egress", "allow_private_hosts", [1]),
    ("egress", "persist_path", ""),
])
def test_bad_values_are_refused(shipped_cfg, section, key, value):
    raw = copy.deepcopy(shipped_cfg.raw)
    raw[section][key] = value
    with pytest.raises(ConfigError):
        JarvisConfig.from_dict(raw, shipped_cfg.path)


def test_sections_must_be_mappings(shipped_cfg):
    for name in ("killswitch", "egress"):
        raw = copy.deepcopy(shipped_cfg.raw)
        raw[name] = ["nope"]
        with pytest.raises(ConfigError):
            JarvisConfig.from_dict(raw, shipped_cfg.path)


def test_load_applies_the_settings_to_the_running_kill_switch_and_egress(tmp_path, shipped_cfg, monkeypatch):
    import yaml

    from jarvis import egress, killswitch
    from jarvis.config import JarvisConfig as Cfg

    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "none.yaml"))
    raw = copy.deepcopy(shipped_cfg.raw)
    raw["killswitch"]["window_s"] = 0.9
    raw["egress"]["allow_private_hosts"] = ["nas.lan"]
    path = tmp_path / "jarvis.yaml"
    path.write_text(yaml.safe_dump(raw))
    try:
        Cfg.load(path, user_config=False)
        assert killswitch.get_killswitch().window_s == 0.9
        assert egress.allowed_private_hosts() == ("nas.lan",)
    finally:
        killswitch.get_killswitch().configure({})
        egress.configure({})
