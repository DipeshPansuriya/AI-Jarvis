"""N-3: the configured assistant name (Settings > General, app.name) is what the
system prompt says; a user override file merges in and wins over the default."""

from pathlib import Path

from jarvis.config import JarvisConfig

SHIPPED = Path(__file__).resolve().parent.parent / "config" / "jarvis.yaml"


def test_default_prompt_says_jarvis(monkeypatch, tmp_path):
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "none.yaml"))
    cfg = JarvisConfig.load(SHIPPED)
    assert cfg.raw["llm"]["system_prompt"].startswith("You are Jarvis,")


def test_user_override_name_reaches_profile_prompt(monkeypatch, tmp_path):
    override = tmp_path / "config.yaml"
    override.write_text("app:\n  name: Mira\n")
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(override))
    cfg = JarvisConfig.load(SHIPPED)
    prompt = cfg.llm_profile(cfg.raw["llm"]["active_profile"])["system_prompt"]
    assert prompt.startswith("You are Mira,") and "Jarvis" not in prompt
