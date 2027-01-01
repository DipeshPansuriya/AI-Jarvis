"""Voice Showcore: fixed sample, preview routing, cost gates and usage.

No model loads and no network is touched: the synthesizer is injected, and the
ledger uses a tmp log. Sarvam previews in CI are never sent (confirmation is
false or the plan is blocked), so this proves routing/gating without a live
paid call.

Covered:
  * the fixed Hinglish sample is what gets synthesized for every preview;
  * Kokoro is local/free and does not consume Sarvam budget;
  * Sarvam needs its key, an enabled provider, confirmation and budget/cap;
  * usage is counted and logged (with cost when priced), failures logged too;
  * the ledger survives restarts and ignores torn lines;
  * no API key value is ever written to the log or returned.
"""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from jarvis.settings import SettingsStore, field_groups  # noqa: E402
from jarvis.stages.base import AudioClip  # noqa: E402
from jarvis.voice_showcase import (
    DEFAULT_BUDGET_USD,
    DEFAULT_MAX_PREVIEWS,
    SHOWCASE_SAMPLE,
    SAMPLE_CHARS,
    PreviewBudgetExceeded,
    PreviewConfirmationRequired,
    PreviewTarget,
    PreviewUnavailable,
    ShowcaseLedger,
    default_synthesizer,
    ledger_for_config,
    plan_preview,
    showcase_catalog,
    showcase_config,
    synthesize_preview,
    target_for_model,
)

BASE_PATH = Path(__file__).resolve().parents[1] / "config" / "jarvis.yaml"
BASE = yaml.safe_load(BASE_PATH.read_text(encoding="utf-8"))


@pytest.fixture()
def merged():
    return copy.deepcopy(BASE)


def _merged(merged, *, price=None, sarvam_enabled=True, provider="kokoro",
            showcase=None):
    raw = copy.deepcopy(merged)
    raw["voice_selection"]["provider"] = provider
    raw["voice_selection"]["sarvam"]["enabled"] = sarvam_enabled
    if price is not None:
        raw["voice_selection"]["sarvam"]["pricing"]["usd_per_million_chars"] = price
    if showcase:
        raw.setdefault("voice", {}).setdefault("showcase", {}).update(showcase)
    return raw


class Recorder:
    def __init__(self, seconds=0.5):
        self.calls = []
        self.seconds = seconds

    def __call__(self, merged, target, text):
        self.calls.append((target, text))
        return AudioClip(
            samples=np.zeros(int(24000 * self.seconds), dtype=np.float32),
            sample_rate=24000,
            source="fake",
        )


def _ledger(tmp_path, **kwargs):
    kwargs.setdefault("budget_usd", DEFAULT_BUDGET_USD)
    kwargs.setdefault("max_previews", DEFAULT_MAX_PREVIEWS)
    return ShowcaseLedger(log_path=tmp_path / "showcase_usage.jsonl", **kwargs)


def _sarvam_target(model="bulbul:v3", persona="ritu"):
    return PreviewTarget(id=model, provider="sarvam", model=model, voice=persona)


# --- fixed sample ----------------------------------------------------------


def test_sample_is_fixed_hinglish_and_short_enough():
    assert SAMPLE_CHARS == len(SHOWCASE_SAMPLE)
    assert 40 <= SAMPLE_CHARS <= 120
    assert "Namaste" in SHOWCASE_SAMPLE
    assert "Jarvis" in SHOWCASE_SAMPLE
    assert "?" in SHOWCASE_SAMPLE


def test_every_preview_uses_the_fixed_sample(merged, tmp_path):
    recorder = Recorder()
    ledger = _ledger(tmp_path)
    clip, info = synthesize_preview(
        merged,
        PreviewTarget("af_bella", "kokoro", "hexgrad/Kokoro-82M", "af_bella"),
        synthesizer=recorder,
        ledger=ledger,
    )
    assert recorder.calls == [
        (PreviewTarget("af_bella", "kokoro", "hexgrad/Kokoro-82M", "af_bella"), SHOWCASE_SAMPLE)
    ]
    assert info["chars"] == SAMPLE_CHARS
    assert clip.duration_s == pytest.approx(0.5)


# --- catalog ---------------------------------------------------------------


def test_catalog_has_36_kokoro_and_a_disabled_sarvam_without_the_key(
    merged, monkeypatch, fake_keychain
):
    """Keyless by intent: the fake (empty) Keychain keeps this independent of
    the developer's real keychain, which may hold a Sarvam key."""
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
# The developer Keychain may hold a real Sarvam key; the "without the
    # key" case must not be satisfied by it.
    monkeypatch.setattr(
        "jarvis.settings.keychain.key_available",
        lambda env_name, backend=None: False,
    )
    entries = showcase_catalog(merged)
    kokoro = [e for e in entries if e.target.provider == "kokoro"]
    sarvam = [e for e in entries if e.target.provider == "sarvam"]
    assert len(kokoro) == 36
    assert all(e.available for e in kokoro)
    assert [e.target.id for e in kokoro[:3]] == ["af_heart", "af_alloy", "af_aoede"]
    assert len(sarvam) == 1
    assert sarvam[0].available is False
    assert "SARVAM_API_KEY" in sarvam[0].reason
    assert len(entries) == 37


def test_catalog_includes_sarvam_with_the_key(merged, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    entries = showcase_catalog(merged)
    sarvam = [e for e in entries if e.target.provider == "sarvam"]
    assert len(sarvam) == 1
    assert sarvam[0].available is True
    assert sarvam[0].target.model == "bulbul:v3"
    assert sarvam[0].target.voice == "ritu"


def test_target_for_model_follows_the_provider(merged):
    kokoro = target_for_model(merged, "af_bella", "kokoro")
    assert kokoro.provider == "kokoro"
    assert kokoro.voice == "af_bella"
    assert kokoro.model == "hexgrad/Kokoro-82M"

    sarvam_merged = _merged(merged, provider="sarvam")
    sarvam = target_for_model(sarvam_merged, "bulbul:v2", "sarvam")
    assert sarvam.provider == "sarvam"
    assert sarvam.model == "bulbul:v2"
    assert sarvam.voice == "ritu"


# --- plans ------------------------------------------------------------------


def test_kokoro_plan_is_free_and_needs_no_confirmation(merged, tmp_path):
    plan = plan_preview(merged, PreviewTarget("af_heart", "kokoro", "hexgrad/Kokoro-82M", "af_heart"))
    assert plan.available is True
    assert plan.paid is False
    assert plan.requires_confirmation is False
    assert plan.estimated_cost_usd == 0.0
    assert plan.priced is True


def test_kokoro_plan_rejects_an_unknown_voice(merged):
    plan = plan_preview(merged, PreviewTarget("nope", "kokoro", "hexgrad/Kokoro-82M", "nope"))
    assert plan.available is False
    assert "36 Kokoro voices" in plan.reason


def test_sarvam_plan_needs_the_key(merged, monkeypatch, fake_keychain):
    """Keyless by intent: empty fake Keychain, never the developer's real one."""
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    plan = plan_preview(merged, _sarvam_target())
    assert plan.available is False
    assert plan.paid is True
    assert "SARVAM_API_KEY" in plan.reason


def test_sarvam_plan_is_paid_confirmed_and_priced(merged, monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = _merged(merged, price=0.5)
    plan = plan_preview(raw, _sarvam_target(), ledger=_ledger(tmp_path))
    assert plan.available is True
    assert plan.paid is True
    assert plan.requires_confirmation is True
    assert plan.priced is True
    assert plan.estimated_cost_usd == pytest.approx(SAMPLE_CHARS / 1_000_000 * 0.5)


def test_sarvam_unpriced_still_requires_confirmation(merged, monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = _merged(merged, price=0.0, showcase={"require_confirmation": False})
    plan = plan_preview(raw, _sarvam_target(), ledger=_ledger(tmp_path))
    assert plan.available is True
    assert plan.priced is False
    assert plan.requires_confirmation is True, "unpriced previews cannot be USD-capped"
    assert plan.estimated_cost_usd == 0.0


def test_sarvam_plan_respects_the_disabled_flag(merged, monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = _merged(merged, price=0.5, sarvam_enabled=False)
    plan = plan_preview(raw, _sarvam_target(), ledger=_ledger(tmp_path))
    assert plan.available is False
    assert "enabled is false" in plan.reason


def test_sarvam_plan_blocks_when_the_budget_is_exhausted(merged, monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = _merged(merged, price=0.5)
    ledger = _ledger(tmp_path, budget_usd=0.00001)
    plan = plan_preview(raw, _sarvam_target(), ledger=ledger)
    assert plan.available is False
    assert "budget" in (plan.budget_reason + plan.reason).lower()


def test_sarvam_plan_blocks_at_the_preview_cap(merged, monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = _merged(merged, price=0.5)
    ledger = _ledger(tmp_path, max_previews=1)
    ledger.record(
        target=_sarvam_target(),
        chars=10,
        seconds=1.0,
        cost_usd=0.000001,
        confirmed=True,
        priced=True,
    )
    plan = plan_preview(raw, _sarvam_target(), ledger=ledger)
    assert plan.available is False
    assert "cap" in plan.budget_reason.lower()


# --- previews ----------------------------------------------------------------


def test_kokoro_preview_is_free_and_not_logged_as_paid(merged, tmp_path):
    recorder = Recorder()
    ledger = _ledger(tmp_path)
    synthesize_preview(
        merged,
        PreviewTarget("af_bella", "kokoro", "hexgrad/Kokoro-82M", "af_bella"),
        synthesizer=recorder,
        ledger=ledger,
    )
    summary = ledger.summary()
    assert summary["previews"] == 0
    assert summary["used_usd"] == 0.0
    assert not ledger.log_path.exists(), "local previews must not write paid usage"


def test_sarvam_preview_requires_confirmation_before_sending(merged, monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = _merged(merged, price=0.5)
    recorder = Recorder()
    ledger = _ledger(tmp_path)
    with pytest.raises(PreviewConfirmationRequired):
        synthesize_preview(
            raw, _sarvam_target(), synthesizer=recorder, ledger=ledger
        )
    assert recorder.calls == []
    assert ledger.log_path.exists() is False
    assert ledger.summary()["previews"] == 0


def test_sarvam_preview_with_confirmation_counts_usage(merged, monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = _merged(merged, price=0.5)
    recorder = Recorder(seconds=2.0)
    ledger = _ledger(tmp_path)
    clip, info = synthesize_preview(
        raw,
        _sarvam_target(),
        confirmed=True,
        synthesizer=recorder,
        ledger=ledger,
    )
    assert len(recorder.calls) == 1
    target, text = recorder.calls[0]
    assert (target.provider, target.model, target.voice) == ("sarvam", "bulbul:v3", "ritu")
    assert text == SHOWCASE_SAMPLE
    assert clip.duration_s == pytest.approx(2.0)
    assert info["cost_usd"] == pytest.approx(SAMPLE_CHARS / 1_000_000 * 0.5)

    summary = ledger.summary()
    assert summary["previews"] == 1
    assert summary["used_usd"] == pytest.approx(SAMPLE_CHARS / 1_000_000 * 0.5)
    entry = json.loads(ledger.log_path.read_text().splitlines()[-1])
    assert entry["provider"] == "sarvam"
    assert entry["ok"] is True
    assert entry["confirmed"] is True
    assert entry["priced"] is True
    assert entry["chars"] == SAMPLE_CHARS
    assert "dummy" not in ledger.log_path.read_text()


def test_sarvam_preview_blocks_before_the_cap_is_exceeded(merged, monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = _merged(merged, price=0.5)
    ledger = _ledger(tmp_path, budget_usd=0.00001)
    recorder = Recorder()
    with pytest.raises(PreviewBudgetExceeded):
        synthesize_preview(
            raw, _sarvam_target(), confirmed=True, synthesizer=recorder, ledger=ledger
        )
    assert recorder.calls == []
    assert ledger.summary()["previews"] == 0


def test_sarvam_preview_blocks_at_the_cap(merged, monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = _merged(merged, price=0.5)
    ledger = _ledger(tmp_path, max_previews=1)
    ledger.record(
        target=_sarvam_target(),
        chars=10,
        seconds=1.0,
        cost_usd=0.000001,
        confirmed=True,
        priced=True,
    )
    recorder = Recorder()
    with pytest.raises(PreviewBudgetExceeded):
        synthesize_preview(
            raw, _sarvam_target(), confirmed=True, synthesizer=recorder, ledger=ledger
        )
    assert recorder.calls == []


def test_sarvam_preview_failure_is_logged_and_reraises(merged, monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = _merged(merged, price=0.5)

    def boom(merged_, target, text):
        raise RuntimeError("Sarvam 503")

    ledger = _ledger(tmp_path)
    with pytest.raises(RuntimeError, match="503"):
        synthesize_preview(
            raw, _sarvam_target(), confirmed=True, synthesizer=boom, ledger=ledger
        )
    summary = ledger.summary()
    assert summary["previews"] == 0
    assert summary["failed"] == 1
    entry = json.loads(ledger.log_path.read_text().splitlines()[-1])
    assert entry["ok"] is False
    assert "503" in entry["error"]


def test_sarvam_unpriced_preview_counts_but_costs_zero(merged, monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = _merged(merged, price=0.0)
    ledger = _ledger(tmp_path)
    _, info = synthesize_preview(
        raw,
        _sarvam_target(),
        confirmed=True,
        synthesizer=Recorder(),
        ledger=ledger,
    )
    assert info["cost_usd"] == 0.0
    summary = ledger.summary()
    assert summary["previews"] == 1
    assert summary["used_usd"] == 0.0


def test_showcase_disabled_blocks_every_provider(merged, tmp_path):
    raw = _merged(merged, showcase={"enabled": False})
    recorder = Recorder()
    with pytest.raises(PreviewUnavailable):
        synthesize_preview(
            raw,
            PreviewTarget("af_heart", "kokoro", "hexgrad/Kokoro-82M", "af_heart"),
            synthesizer=recorder,
            ledger=_ledger(tmp_path),
        )
    assert recorder.calls == []


def test_ledger_defaults_come_from_config(merged):
    cfg = showcase_config(merged)
    assert cfg["budget_usd"] == DEFAULT_BUDGET_USD
    assert cfg["max_previews"] == DEFAULT_MAX_PREVIEWS
    assert cfg["require_confirmation"] is True
    assert "showcase_usage.jsonl" in cfg["usage_log"]

    raw = copy.deepcopy(merged)
    raw["voice"]["showcase"] = {
        "enabled": False,
        "require_confirmation": False,
        "budget_usd": 0.25,
        "max_previews": 3,
        "usage_log": "/tmp/x.jsonl",
    }
    cfg = showcase_config(raw)
    assert cfg["enabled"] is False
    assert cfg["require_confirmation"] is False
    assert cfg["budget_usd"] == 0.25
    assert cfg["max_previews"] == 3
    assert cfg["usage_log"] == "/tmp/x.jsonl"


def test_ledger_survives_a_restart_and_ignores_torn_lines(tmp_path):
    path = tmp_path / "usage.jsonl"
    ledger = ShowcaseLedger(log_path=path, budget_usd=1.0, max_previews=10)
    ledger.record(
        target=_sarvam_target(),
        chars=100,
        seconds=1.0,
        cost_usd=0.00005,
        confirmed=True,
        priced=True,
    )
    path.write_text(path.read_text() + '{"broken": ')  # torn last line
    reloaded = ShowcaseLedger(log_path=path, budget_usd=1.0, max_previews=10)
    assert reloaded.summary()["previews"] == 1
    assert reloaded.summary()["used_usd"] == pytest.approx(0.00005)


def test_sarvam_preview_uses_the_target_model_and_persona(merged, monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = _merged(merged, price=0.5)
    recorder = Recorder()
    ledger = _ledger(tmp_path)
    synthesize_preview(
        raw,
        PreviewTarget("bulbul:v2", "sarvam", "bulbul:v2", "sweta"),
        confirmed=True,
        synthesizer=recorder,
        ledger=ledger,
    )
    target, _ = recorder.calls[0]
    assert (target.model, target.voice) == ("bulbul:v2", "sweta")


def test_kokoro_stage_cache_reuses_the_loaded_pipeline(merged, monkeypatch):
    """A second voice must not re-load the Kokoro pipeline (latency)."""
    from jarvis import voice_showcase as vs

    class FakeKokoroTts:
        made: list["FakeKokoroTts"] = []

        def __init__(self, cfg):
            self.cfg = cfg
            self.voice = cfg.get("voice")
            self._pipeline = None
            FakeKokoroTts.made.append(self)

        def _load(self):
            self._pipeline = object()

        def synthesize(self, text):
            self._load()
            assert text == SHOWCASE_SAMPLE
            return AudioClip(
                samples=np.zeros(2400, dtype=np.float32), sample_rate=24000, source="fake"
            )

    monkeypatch.setattr(vs, "KokoroTts", FakeKokoroTts)
    FakeKokoroTts.made.clear()
    vs._KOKORO_STAGES.clear()
    try:
        first = default_synthesizer(
            merged, PreviewTarget("af_heart", "kokoro", "hexgrad/Kokoro-82M", "af_heart"),
            SHOWCASE_SAMPLE,
        )
        second = default_synthesizer(
            merged, PreviewTarget("af_bella", "kokoro", "hexgrad/Kokoro-82M", "af_bella"),
            SHOWCASE_SAMPLE,
        )
    finally:
        vs._KOKORO_STAGES.clear()
    assert len(FakeKokoroTts.made) == 1
    assert FakeKokoroTts.made[0].voice == "af_bella"  # reused, voice swapped
    assert first.duration_s > 0 and second.duration_s > 0


def test_ledger_configure_lowers_the_budget_without_forgetting_usage(tmp_path):
    ledger = _ledger(tmp_path, budget_usd=1.0)
    ledger.record(
        target=_sarvam_target(),
        chars=100,
        seconds=1.0,
        cost_usd=0.6,
        confirmed=True,
        priced=True,
    )
    ledger.configure(budget_usd=0.5, max_previews=10)
    assert ledger.summary()["used_usd"] == pytest.approx(0.6)
    ok, reason = ledger.can_afford(0.01)
    assert ok is False
    assert "budget" in reason.lower()


def test_ledger_config_from_merged_uses_the_showcase_section(merged):
    raw = _merged(merged, showcase={"budget_usd": 0.5, "max_previews": 4,
                                   "usage_log": "/tmp/y.jsonl"})
    ledger = ledger_for_config(raw)
    assert ledger.budget_usd == 0.5
    assert ledger.max_previews == 4
    assert str(ledger.log_path) == "/tmp/y.jsonl"


def test_no_secret_is_stored_in_the_ledger(merged, monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", "sk-sentinel-abcdef123456")
    raw = _merged(merged, price=0.5)
    ledger = _ledger(tmp_path)
    synthesize_preview(
        raw,
        _sarvam_target(),
        confirmed=True,
        synthesizer=Recorder(),
        ledger=ledger,
    )
    text = ledger.log_path.read_text()
    assert "sk-sentinel-abcdef123456" not in text
    assert "API_KEY" not in text

def test_settings_schema_exposes_showcase_controls(tmp_path):
    override = tmp_path / "config.yaml"
    store = SettingsStore(BASE_PATH, user_config=override)
    groups = {group.title: group for group in field_groups(store.merged())}
    voice = {field.key: field for field in groups["Voice"].fields}
    assert {
        "voice.showcase.enabled",
        "voice.showcase.require_confirmation",
        "voice.showcase.budget_usd",
        "voice.showcase.max_previews",
    } <= set(voice)
    assert voice["voice.showcase.budget_usd"].kind == "float"
    assert voice["voice.showcase.max_previews"].kind == "int"
    assert voice["voice.showcase.enabled"].kind == "bool"
