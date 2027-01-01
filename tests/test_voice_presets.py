"""Lane V: character voice presets (DSP on TTS output). Numbers/filters only, no audio played."""

import time

import numpy as np
import pytest

from jarvis.stages.base import AudioClip
from jarvis.voice_presets import (
    PRESET_NAMES,
    PresetError,
    PresetProcessor,
    PresetTts,
    wrap_tts_with_preset,
)

SR = 24000


def speechlike(seconds=2.0, seed=0):
    """Band-limited noise with a syllable-rate envelope: speech-ish spectrum and dynamics."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    env = 0.5 * (1 + np.sin(2 * np.pi * 4 * t)) * 0.3 + 0.02
    return (noise * env * 0.5).astype(np.float32)


def band_energy(x, lo, hi):
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    return float(spec[(freqs >= lo) & (freqs < hi)].sum())


def frac(x, lo, hi):
    """Share of the signal's energy in a band (independent of overall gain / compression)."""
    return band_energy(x, lo, hi) / band_energy(x, 0, SR)


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)


def test_names():
    assert PRESET_NAMES == ("none", "calm", "crisp", "deep", "jarvis")


def test_none_is_identity_and_unknown_raises():
    x = speechlike(0.5)
    p = PresetProcessor("none", SR)
    assert p.process(x) is x
    with pytest.raises(PresetError, match="unknown"):
        PresetProcessor("robot9000", SR)


@pytest.mark.parametrize("name", [n for n in PRESET_NAMES if n != "none"])
def test_shape_dtype_finite_peak_and_level(name):
    x = speechlike()
    y = PresetProcessor(name, SR).process(x)
    assert y.shape == x.shape and y.dtype == np.float32
    assert np.isfinite(y).all() and np.abs(y).max() <= 1.0
    assert abs(rms_db(y) - rms_db(x)) < 6.0, "preset must not change loudness by more than 6 dB"


@pytest.mark.parametrize("name", [n for n in PRESET_NAMES if n != "none"])
def test_chunked_output_equals_whole_so_chunk_joins_cannot_click(name):
    x = speechlike(3.0, seed=3)
    whole = PresetProcessor(name, SR).process(x)
    p = PresetProcessor(name, SR)
    rng = np.random.default_rng(7)
    pieces, i = [], 0
    while i < len(x):
        step = int(rng.integers(1, 9000))
        pieces.append(p.process(x[i:i + step]))
        i += step
    chunked = np.concatenate(pieces)
    assert np.allclose(chunked, whole, atol=1e-5)


def test_empty_chunk_is_fine():
    p = PresetProcessor("calm", SR)
    assert p.process(np.zeros(0, dtype=np.float32)).shape == (0,)


def test_highpass_removes_rumble_and_crisp_lifts_presence():
    t = np.arange(SR) / SR
    rumble = (0.5 * np.sin(2 * np.pi * 20 * t)).astype(np.float32)
    assert band_energy(PresetProcessor("calm", SR).process(rumble), 10, 40) < 0.1 * band_energy(rumble, 10, 40)
    x = speechlike(3.0)
    y = PresetProcessor("crisp", SR).process(x)
    assert frac(y, 2500, 4500) / frac(x, 2500, 4500) > 1.2


def test_deep_adds_low_end_and_trims_highs():
    x = speechlike(3.0)
    y = PresetProcessor("deep", SR).process(x)
    assert frac(y, 120, 260) / frac(x, 120, 260) > 1.4
    assert frac(y, 6000, 11000) / frac(x, 6000, 11000) < 0.9


def test_jarvis_ring_mod_creates_sidebands():
    t = np.arange(2 * SR) / SR
    tone = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    p = PresetProcessor("jarvis", SR)
    y = p.process(tone)
    fc = p.spec["ring_hz"]
    side = band_energy(y, 1000 + fc - 5, 1000 + fc + 5) + band_energy(y, 1000 - fc - 5, 1000 - fc + 5)
    plain = band_energy(PresetProcessor("crisp", SR).process(tone), 1000 + fc - 5, 1000 + fc + 5)
    assert side > 10 * plain


def test_speed_budget_is_far_below_realtime():
    x = speechlike(10.0)
    for name in PRESET_NAMES[1:]:
        p = PresetProcessor(name, SR)
        t0 = time.perf_counter()
        p.process(x)
        ms_per_audio_s = (time.perf_counter() - t0) * 1000 / 10.0
        assert ms_per_audio_s < 100, (name, ms_per_audio_s)


class _FakeTts:
    name = "fake"
    sample_rate = SR

    def __init__(self):
        self.is_loaded = True
        self.texts = []

    def synthesize(self, text):
        self.texts.append(text)
        return AudioClip(samples=speechlike(0.5), sample_rate=SR, source="kokoro")

    def warmup(self):
        self.warmed = True


def test_preset_tts_processes_and_delegates():
    inner = _FakeTts()
    tts = PresetTts(inner, PresetProcessor("crisp", SR), english_only=False)
    clip = tts.synthesize("hello")
    base = inner.synthesize("x")
    assert clip.sample_rate == SR and not np.allclose(clip.samples, base.samples)
    assert clip.source == "kokoro+crisp"
    tts.warmup()
    assert inner.warmed and tts.is_loaded is True and tts.name == "fake"


def test_english_only_preset_skips_hindi_sentences():
    inner = _FakeTts()
    tts = PresetTts(inner, PresetProcessor("jarvis", SR), english_only=True)
    plain = inner.synthesize("x").samples
    assert np.array_equal(tts.synthesize("नमस्ते दोस्त").samples, plain)
    assert np.array_equal(tts.synthesize("Aaj mausam bahut accha hai").samples, plain)
    assert not np.allclose(tts.synthesize("Good morning").samples, plain)


def test_wrap_helper_reads_config():
    inner = _FakeTts()
    assert wrap_tts_with_preset(inner, {}) is inner
    assert wrap_tts_with_preset(inner, {"voice": {"preset": "none"}}) is inner
    wrapped = wrap_tts_with_preset(
        inner, {"voice": {"preset": "deep", "preset_english_only": ["deep"]}}
    )
    assert isinstance(wrapped, PresetTts) and wrapped.english_only is True
    with pytest.raises(PresetError):
        wrap_tts_with_preset(inner, {"voice": {"preset": "nope"}})


def test_build_tts_wraps_when_preset_is_set(cfg):
    import copy

    from jarvis.config import ConfigError, JarvisConfig
    from jarvis.stages import build_tts

    raw = copy.deepcopy(cfg.raw)
    assert not isinstance(build_tts(cfg), PresetTts)  # default: none
    raw.setdefault("voice", {})["preset"] = "calm"
    tts = build_tts(JarvisConfig.from_dict(raw))
    assert isinstance(tts, PresetTts) and tts.processor.name == "calm"
    raw["voice"]["preset"] = "bogus"
    with pytest.raises(ConfigError, match="voice.preset"):
        build_tts(JarvisConfig.from_dict(raw))
