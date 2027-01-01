"""Row 2362 lane G: system prompt carries the date + the action-honesty line (N-1/N-2)."""

import datetime as dt

from jarvis import pipeline as pipeline_mod
from jarvis.pipeline import with_turn_context
from tests.test_pipeline_laneE import _clip, _pipe, _StreamLlm


def test_with_turn_context_adds_date_and_honesty(monkeypatch):
    monkeypatch.setattr(pipeline_mod, "_local_now", lambda: dt.datetime(2026, 12, 16, 9, 0, tzinfo=dt.timezone.utc))
    with_tools = with_turn_context("be brief", True)
    assert with_tools.startswith("be brief") and "2026-12-16" in with_tools and "add_reminder" in with_tools
    no_tools = with_turn_context("", False)
    assert "2026-12-16" in no_tools and "cannot set reminders" in no_tools


def test_voice_turn_prompt_has_honesty_line(tmp_path):
    llm = _StreamLlm(["Fine, thanks."])
    _pipe(llm)._run(_clip(), tmp_path / "o.wav")
    assert "cannot set reminders" in llm.messages[0].content  # no tools registered


def test_api_chat_has_date_and_honesty_and_blocks_unbacked_claim(monkeypatch):
    """N-2 + N-1 on the web chat path (webui.py -> dashboard_data.chat): same date
    helper as the voice turn, and a claimed reminder is refused (no tools there)."""
    import jarvis.stages as stages
    from jarvis import dashboard_data
    from jarvis.stages.base import LlmReply
    from jarvis.tools import UNBACKED_CLAIM_FALLBACK

    monkeypatch.setattr(pipeline_mod, "_local_now", lambda: dt.datetime(2026, 12, 16, 9, 0, tzinfo=dt.timezone.utc))
    seen = []

    class Llm:
        def complete(self, messages, tools=None):
            seen.extend(messages)
            return LlmReply(text="Kal subah 9 baje meeting set kar deti hoon.", model="stub")

    monkeypatch.setattr(stages, "build_llm", lambda profile: Llm())
    from jarvis.config import JarvisConfig
    cfg = JarvisConfig.load("config/jarvis.yaml", user_config=False)
    app = dashboard_data.DashboardData.__new__(dashboard_data.DashboardData)
    assert app is not None
    app.cfg = lambda: cfg
    out = app.chat("kal meeting set karo")
    system = seen[0]
    assert system.role == "system" and "2026-12-16" in system.content
    assert "cannot set reminders" in system.content
    assert out["data"]["reply"] == UNBACKED_CLAIM_FALLBACK


def test_with_turn_context_carries_freshness_rule(monkeypatch):
    """Row 2405: the stale-data rule rides in every prompt next to the date line (K4 wiring)."""
    from jarvis import freshness

    monkeypatch.setattr(pipeline_mod, "_local_now", lambda: dt.datetime(2026, 12, 16, 9, 0, tzinfo=dt.timezone.utc))
    text = with_turn_context("be brief", True)
    assert freshness.rule_line() in text
    assert text.index("2026-12-16") < text.index(freshness.rule_line())
    assert freshness.rule_line() in with_turn_context("", False)
