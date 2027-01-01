"""Row 2598: the Whisper initial_prompt knows the assistant, the team roster
and the project names, and is appended to (never replacing) a configured
prompt. Fakes only: no model load, no audio."""

from __future__ import annotations

import os

import pytest

from jarvis.config import JarvisConfig
from jarvis.stages import _stt_name_list, _stt_prompt_section, build_stt


class _Cfg:
    def __init__(self, raw, name="Jarvis"):
        self.raw = raw
        self._name = name

    def assistant_name(self):
        return self._name


def _cfg(tmp_path, name="Jarvis", **llm):
    return _Cfg({"llm": {"active_profile": "ollama", "profiles": {"ollama": {"model": "m"}}}, **llm}, name=name)


def test_name_list_includes_app_projects_and_roster(monkeypatch, tmp_path):
    import jarvis.stages as stages

    monkeypatch.setattr(
        "jarvis.team_bridge.default_roster",
        lambda: ["Ada", "Grace"],
        raising=False,
    )
    monkeypatch.setenv("JARVIS_TEAM_ROSTER", "Alan, Katherine")
    cfg = _cfg(
        tmp_path,
        app={"name": "Jarvis", "projects": ["Jarvis", "AI-Jarvis-voice3"]},
        projects=["Atlas", {"name": "Beacon"}],
    )

    prompt = _stt_name_list(cfg)

    assert "Jarvis" in prompt
    assert "Atlas" in prompt and "Beacon" in prompt
    assert "Ada" in prompt and "Grace" in prompt
    assert "alan" in prompt and "katherine" in prompt  # team_bridge lowercases env rosters


def test_name_list_ignores_a_broken_team_bridge(monkeypatch, tmp_path):
    def boom():
        raise RuntimeError("no roster")

    monkeypatch.setattr("jarvis.team_bridge.default_roster", boom, raising=False)
    monkeypatch.delenv("JARVIS_TEAM_ROSTER", raising=False)
    cfg = _cfg(tmp_path, app={"name": "Jarvis"})

    prompt = _stt_name_list(cfg)

    assert prompt == "Jarvis"


def test_prompt_is_appended_and_capped(tmp_path):
    cfg = _cfg(tmp_path, app={"name": "Jarvis"}, projects=["p" * 300])
    section = {"initial_prompt": "custom hint"}

    out = _stt_prompt_section(cfg, section)

    assert out["initial_prompt"].startswith("custom hint")
    assert "Jarvis" in out["initial_prompt"]
    assert len(out["initial_prompt"]) <= 400


def test_no_names_leaves_the_section_untouched(tmp_path):
    cfg = _cfg(tmp_path, name="")  # no assistant name, no projects, no roster
    section = {"initial_prompt": "only mine"}

    assert _stt_prompt_section(cfg, section) == section


def test_build_stt_wires_the_prompt_into_the_whisper_section(monkeypatch, tmp_path):
    captured: dict = {}

    def fake_build(cfg, name, section=None):
        captured.update(section or {})
        return object()

    monkeypatch.setattr("jarvis.stages._build_stt_named", fake_build, raising=False)
    monkeypatch.setattr(
        "jarvis.team_bridge.default_roster", lambda: [], raising=False
    )
    monkeypatch.delenv("JARVIS_TEAM_ROSTER", raising=False)
    cfg = _cfg(tmp_path, app={"name": "Jarvis"}, projects=["Atlas"])
    cfg.raw["pipeline"] = {"stages": {"stt": "faster_whisper"}}
    cfg.raw["stt"] = {"faster_whisper": {"initial_prompt": "spell out names"}}

    build_stt(cfg)

    assert captured.get("initial_prompt", "").startswith("spell out names")
    assert "Jarvis" in captured["initial_prompt"]
    assert "Atlas" in captured["initial_prompt"]