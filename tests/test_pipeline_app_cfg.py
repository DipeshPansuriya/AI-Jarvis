"""Lane V: the voice pipeline hands the user's raw config to the tool registry (row 2366)."""

from jarvis import tools as tools_mod
from jarvis.pipeline import VoicePipeline


def test_from_config_passes_app_cfg_to_build_tool_registry(make_cfg, monkeypatch):
    cfg = make_cfg(llm={"active_profile": "splash"})
    seen = {}
    real = tools_mod.build_tool_registry

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(tools_mod, "build_tool_registry", spy)
    pipe = VoicePipeline.from_config(cfg)
    try:
        assert pipe.tool_registry is not None
        assert seen["app_cfg"] is cfg.raw
        assert pipe.tool_registry.app_cfg is cfg.raw
    finally:
        pipe.close()
