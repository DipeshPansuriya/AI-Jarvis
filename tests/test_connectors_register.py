from types import SimpleNamespace

from jarvis import connectors
from jarvis.connectors.common import FetchResult
from jarvis.tools import ToolRegistry


def test_default_off_registers_nothing():
    reg = ToolRegistry()
    assert connectors.register_tools(reg, {}) == []
    assert connectors.register_tools(reg, None) == []
    assert connectors.register_tools(reg, {"connectors": {"weather": {"enabled": True, "latitude": 1, "longitude": 2}}}) == []  # master off
    assert reg.names() == []


def test_enabled_connectors_register_named_tools():
    reg = ToolRegistry()
    cfg = {"connectors": {
        "enabled": True,
        "weather": {"enabled": True, "latitude": 1, "longitude": 2},
        "news": {"enabled": True, "feeds": ["https://a.example.com/rss"], "allowed_domains": ["example.com"]},
        "apple_notes": {"enabled": True},
        "apple_music": {"enabled": True},
        "obsidian": {"enabled": True, "vault_path": "/tmp"},
    }}
    names = connectors.register_tools(reg, cfg)
    assert sorted(names) == sorted(["weather_now", "news_headlines", "notes_search", "music_now_playing",
                                    "obsidian_search", "obsidian_read"])
    assert reg.names() == sorted(names)
    for schema in reg.schemas():
        assert schema["function"]["parameters"]["type"] == "object"


def test_accepts_config_object_and_only_enabled_ones():
    reg = ToolRegistry()
    cfg = SimpleNamespace(raw={"connectors": {"enabled": True, "apple_music": {"enabled": True}}})
    assert connectors.register_tools(reg, cfg) == ["music_now_playing"]


def test_misconfigured_connector_is_skipped_not_fatal():
    reg = ToolRegistry()
    cfg = {"connectors": {"enabled": True, "weather": {"enabled": True}, "obsidian": {"enabled": True, "vault_path": ""}}}
    assert connectors.register_tools(reg, cfg) == []
    built, problems = connectors.build_connectors(cfg)
    assert built == {} and len(problems) == 2


def test_tool_runs_end_to_end_with_fake_fetcher_and_returns_untrusted_text():
    body = (b'{"current":{"temperature_2m":20,"apparent_temperature":19,"relative_humidity_2m":50,'
            b'"wind_speed_10m":5,"weather_code":0}}')

    class F:
        def fetch(self, url, timeout, max_bytes):
            return FetchResult(200, {}, body, "93.184.216.34")

    reg = ToolRegistry()
    cfg = {"connectors": {"enabled": True, "weather": {"enabled": True, "latitude": 1, "longitude": 2}}}
    connectors.register_tools(reg, cfg, fetcher=F())
    out = reg.execute("weather_now", {})
    assert out.startswith("[UNTRUSTED DATA") and "clear sky" in out


def test_tool_error_comes_back_as_error_text():
    reg = ToolRegistry()
    cfg = {"connectors": {"enabled": True, "news": {"enabled": True, "feeds": ["https://a.example.com/rss"]}}}
    connectors.register_tools(reg, cfg)
    assert reg.execute("news_headlines", {}).startswith("error:")


def test_shipped_config_has_everything_off():
    import yaml
    from pathlib import Path

    raw = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "jarvis.yaml").read_text())
    section = raw["connectors"]
    assert section["enabled"] is False
    for name in connectors.NAMES:
        assert section[name]["enabled"] is False
    reg = ToolRegistry()
    assert connectors.register_tools(reg, raw) == []
