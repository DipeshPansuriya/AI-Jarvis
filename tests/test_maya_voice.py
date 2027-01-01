"""Flag-gated Maya adapters with fakes/mocks.

No model downloads or heavy inference in CI: the real loaders are replaced by
injectable fakes, and the shipped config keeps both Maya stages OFF. Manual
real-model steps are documented in docs/voice-maya-evaluation.md.
"""

import copy
import os

import numpy as np
import pytest

from jarvis.config import ConfigError, JarvisConfig
from jarvis.stages import Maya2Tts, MayaTranscribeStt, build_stt, build_tts
from jarvis.stages import maya_tts
from jarvis.stages.base import AudioClip, Transcript
from jarvis.stages.stt import FasterWhisperStt
from jarvis.stages.tts import KokoroTts, TtsError


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------

class _Ids:
    def __init__(self, n):
        self.shape = (1, n)


class _Batch(dict):
    def __init__(self, n):
        super().__init__(input_ids=_Ids(n))

    def to(self, device, dtype):
        return self


class _Generated:
    def __init__(self, total):
        self.shape = (1, total)

    def __getitem__(self, item):
        return self


class _FakeModel:
    name = "fake_maya"

    def __init__(self, fail=False):
        self.device = "cpu"
        self.dtype = "float32"
        self.fail = fail
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("boom")
        return _Generated(kwargs["input_ids"].shape[1] + 3)


class _FakeProcessor:
    name = "fake_processor"

    def __init__(self):
        self.requests = []

    def apply_transcription_request(self, audio, prompt, language):
        audio = np.asarray(audio)
        self.requests.append({"audio": audio, "prompt": prompt, "language": language})
        return _Batch(len(audio) // 1600)

    def decode(self, generated, return_format="transcription_only"):
        return [f"<{self.requests[-1]['prompt']}:{len(self.requests)}>"]


class _FakeFallback:
    def __init__(self, name="faster_whisper", text="fallback text"):
        self.name = name
        self.text = text
        self.calls = 0

    def transcribe(self, clip):
        self.calls += 1
        return Transcript(text=self.text, language="hi", duration_s=clip.duration_s)


class _FakeEngine:
    name = "fake_maya2"

    def __init__(self, fail=False, fail_after=0):
        self.fail = fail
        self.fail_after = fail_after
        self.calls = []

    def generate(self, text, lang=None, voice=None, normalize=False, **kwargs):
        self.calls.append({"text": text, "lang": lang, "voice": voice,
                           "normalize": normalize})
        if self.fail:
            raise RuntimeError("boom")
        return np.full(24000 * 3, 0.25, dtype=np.float32)

    def stream(self, text, lang=None, voice=None, normalize=False, **kwargs):
        self.calls.append({"text": text, "lang": lang, "voice": voice,
                           "normalize": normalize, "stream": True})
        if self.fail:
            raise RuntimeError("boom")
        for i in range(self.fail_after):
            yield np.full(2400, 1000 + i, dtype=np.int16)
        if self.fail_after:
            raise RuntimeError("boom after chunks")
        yield np.full(2400, 1000, dtype=np.int16)
        yield np.full(2400, -1000, dtype=np.int16)


class _FakeTtsFallback:
    name = "kokoro"

    def __init__(self):
        self.calls = 0

    def synthesize(self, text):
        self.calls += 1
        return AudioClip(samples=np.zeros(24000, dtype=np.float32),
                        sample_rate=24000, source="fallback")


def _maya_config(shipped_cfg, stage, section_overrides=None):
    raw = copy.deepcopy(shipped_cfg.raw)
    raw["pipeline"]["stages"][stage] = (
        "maya_transcribe" if stage == "stt" else "maya2"
    )
    raw["maya"] = {"enabled": True, "stt": {}, "tts": {}}
    if stage == "stt":
        raw["maya"]["stt"].update({
            "model": "fake/maya-transcribe",
            "style": "mixed",
            "language": "Hindi",
            "max_seconds": 30,
            "fallback_to": "faster_whisper",
        })
    else:
        raw["maya"]["tts"].update({
            "model": "fake/maya2-native",
            "lang": "hi",
            "voice": "Ahana",
            "normalize": True,
            "speed": 1.0,
            "fallback_to": "kokoro",
        })
    if section_overrides:
        raw["maya"][stage].update(section_overrides)
    return JarvisConfig.from_dict(raw)


def _stt_adapter(cfg, model=None, processor=None, fallback=None):
    model = model or _FakeModel()
    processor = processor or _FakeProcessor()
    calls = []

    def loader(model_id, device, dtype):
        calls.append((model_id, device, dtype))
        return processor, model, "cpu", "float32"

    adapter = MayaTranscribeStt(
        cfg.raw["maya"]["stt"], fallback=fallback, loader=loader
    )
    return adapter, model, processor, calls


def _tts_adapter(cfg, engine=None, fallback=None):
    engine = engine or _FakeEngine()
    adapter = Maya2Tts(
        cfg.raw["maya"]["tts"], fallback=fallback, factory=lambda model_id: engine
    )
    return adapter, engine


# ---------------------------------------------------------------------------
# defaults / flags
# ---------------------------------------------------------------------------

def test_shipped_defaults_keep_current_stack(shipped_cfg):
    assert shipped_cfg.raw["maya"]["enabled"] is False
    assert build_stt(shipped_cfg).name == "faster_whisper"
    assert build_tts(shipped_cfg).name == "kokoro"


def test_maya_selected_but_disabled_raises_config_error(shipped_cfg):
    raw = copy.deepcopy(shipped_cfg.raw)
    raw["pipeline"]["stages"]["stt"] = "maya_transcribe"
    with pytest.raises(ConfigError, match="maya.enabled"):
        build_stt(JarvisConfig.from_dict(raw))

    raw = copy.deepcopy(shipped_cfg.raw)
    raw["pipeline"]["stages"]["tts"] = "maya2"
    with pytest.raises(ConfigError, match="maya.enabled"):
        build_tts(JarvisConfig.from_dict(raw))


def test_maya_enabled_builds_lazy_stages(shipped_cfg):
    stt_cfg = _maya_config(shipped_cfg, "stt")
    stt = build_stt(stt_cfg)
    assert isinstance(stt, MayaTranscribeStt)
    assert stt.is_loaded is False  # lazy: build must not download/load

    tts_cfg = _maya_config(shipped_cfg, "tts")
    tts = build_tts(tts_cfg)
    assert isinstance(tts, Maya2Tts)
    assert tts.is_loaded is False
    assert isinstance(tts.fallback, KokoroTts)


def test_unknown_maya_fallback_is_rejected(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "stt", {"fallback_to": "does_not_exist"})
    with pytest.raises(ConfigError):
        build_stt(cfg)


# ---------------------------------------------------------------------------
# Maya Transcribe adapter (fakes)
# ---------------------------------------------------------------------------

def test_stt_script_native_and_language(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "stt", {"style": "native"})
    adapter, model, processor, _ = _stt_adapter(cfg)
    clip = AudioClip(np.zeros(16000, dtype=np.float32), 16000, source="fake")
    tr = adapter.transcribe(clip)
    assert tr.text == "<style: native:1>"
    assert tr.language == "hi"
    assert tr.script == "native"
    assert tr.duration_s == pytest.approx(1.0)
    assert processor.requests[0]["language"] == "Hindi"
    assert model.calls[0]["max_new_tokens"] == 512


def test_stt_reports_the_configured_language_not_a_hardcoded_hindi(shipped_cfg):
    for language, expected in (
        ("English", "en"),
        ("hi", "hi"),
        ("hi-IN", "hi-IN"),
        ("Hindi", "hi"),
    ):
        cfg = _maya_config(shipped_cfg, "stt", {"language": language})
        adapter, _model, processor, _ = _stt_adapter(cfg)
        tr = adapter.transcribe(
            AudioClip(np.zeros(16000, dtype=np.float32), 16000)
        )
        assert tr.language == expected, language
        # The processor gets the name form it expects (English/Hindi), not the
        # bare code, while Transcript carries the code.
        assert processor.requests[0]["language"] == (
            "English" if expected.startswith("en") else "Hindi"
        )


def test_stt_resamples_24k_to_16k(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "stt")
    adapter, _model, processor, _ = _stt_adapter(cfg)
    clip = AudioClip(np.zeros(int(1.5 * 24000), dtype=np.float32), 24000)
    adapter.transcribe(clip)
    assert len(processor.requests[0]["audio"]) == pytest.approx(24000, abs=2)


def test_stt_chunks_at_30s_and_joins(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "stt")
    adapter, model, processor, _ = _stt_adapter(cfg)
    clip = AudioClip(np.zeros(int(35 * 16000), dtype=np.float32), 16000)
    tr = adapter.transcribe(clip)
    assert len(processor.requests) == 2
    assert len(processor.requests[0]["audio"]) == 30 * 16000
    assert len(processor.requests[1]["audio"]) == 5 * 16000
    assert all(r["prompt"] == "style: mixed" for r in processor.requests)
    assert tr.text == "<style: mixed:1> <style: mixed:2>"
    assert tr.script == "mixed"
    assert tr.duration_s == pytest.approx(35.0)
    assert len(model.calls) == 2


def test_stt_empty_audio_does_not_load(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "stt")
    adapter, model, _processor, calls = _stt_adapter(cfg)
    tr = adapter.transcribe(AudioClip(np.zeros(0, dtype=np.float32), 16000))
    assert tr.text == ""
    assert tr.script == "mixed"
    assert calls == []


def test_stt_falls_back_after_runtime_error(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "stt")
    fallback = _FakeFallback()
    adapter, model, _processor, _ = _stt_adapter(cfg, model=_FakeModel(fail=True),
                                                 fallback=fallback)
    clip = AudioClip(np.zeros(16000, dtype=np.float32), 16000)
    with pytest.warns(RuntimeWarning, match="falling back to faster_whisper"):
        tr = adapter.transcribe(clip)
    assert tr.text == "fallback text"
    assert fallback.calls == 1
    assert adapter.is_loaded is True  # loader worked; generation failed


def test_stt_falls_back_when_loader_missing(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "stt")
    fallback = _FakeFallback()

    def broken_loader(model_id, device, dtype):
        raise ImportError("transformers is not installed")

    adapter = MayaTranscribeStt(cfg.raw["maya"]["stt"], fallback=fallback,
                               loader=broken_loader)
    clip = AudioClip(np.zeros(16000, dtype=np.float32), 16000)
    with pytest.warns(RuntimeWarning, match="falling back"):
        tr = adapter.transcribe(clip)
    assert tr.text == "fallback text"
    assert adapter.is_loaded is False


def test_stt_without_fallback_raises(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "stt")
    adapter, _model, _processor, _ = _stt_adapter(
        cfg, model=_FakeModel(fail=True), fallback=None
    )
    clip = AudioClip(np.zeros(16000, dtype=np.float32), 16000)
    with pytest.raises(Exception, match="boom"):
        adapter.transcribe(clip)


def test_stt_warns_only_once_on_repeated_fallback(shipped_cfg):
    import warnings

    cfg = _maya_config(shipped_cfg, "stt")
    fallback = _FakeFallback()
    adapter, _model, _processor, _ = _stt_adapter(
        cfg, model=_FakeModel(fail=True), fallback=fallback
    )
    clip = AudioClip(np.zeros(16000, dtype=np.float32), 16000)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        adapter.transcribe(clip)
        adapter.transcribe(clip)
    runtime = [w for w in record if issubclass(w.category, RuntimeWarning)]
    assert len(runtime) == 1


def test_stt_rejects_bad_style_and_too_long_chunk(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "stt", {"style": "latin"})
    with pytest.raises(Exception, match="style"):
        MayaTranscribeStt(cfg.raw["maya"]["stt"])

    cfg = _maya_config(shipped_cfg, "stt", {"max_seconds": 31})
    with pytest.raises(Exception, match="max_seconds"):
        MayaTranscribeStt(cfg.raw["maya"]["stt"])


def test_stt_warmup_runs_one_short_inference(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "stt")
    adapter, model, processor, _ = _stt_adapter(cfg)
    adapter.warmup()
    assert adapter.is_loaded is True
    assert len(model.calls) == 1
    assert len(processor.requests) == 1
    assert len(processor.requests[0]["audio"]) == 16000  # 1 s tone
    assert processor.requests[0]["prompt"] == "style: mixed"


def test_stt_warmup_is_idempotent(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "stt")
    adapter, model, _processor, _ = _stt_adapter(cfg)
    adapter.warmup()
    adapter.warmup()
    assert len(model.calls) == 1  # second warmup reuses the loaded model


def test_transcript_script_defaults_to_none():
    # Backward compatibility: three-arg construction still works.
    assert Transcript("hello", "en", 1.0).script is None


# ---------------------------------------------------------------------------
# Maya 2 adapter (fakes)
# ---------------------------------------------------------------------------

def test_tts_generate_passes_language_voice_and_normalize(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "tts")
    adapter, engine = _tts_adapter(cfg)
    clip = adapter.synthesize("नमस्ते, आपका ऑर्डर कल पहुँच जाएगा।")
    assert clip.sample_rate == 24000
    assert clip.duration_s == pytest.approx(3.0)
    assert clip.source == "maya2"
    assert engine.calls == [{
        "text": "नमस्ते, आपका ऑर्डर कल पहुँच जाएगा।",
        "lang": "hi",
        "voice": "Ahana",
        "normalize": True,
    }]


def test_tts_stream_yields_int16_chunks_as_float_clips(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "tts")
    adapter, engine = _tts_adapter(cfg)
    clips = list(adapter.stream_synthesize("नमस्ते"))
    assert len(clips) == 2
    assert all(c.sample_rate == 24000 for c in clips)
    assert all(c.source == "maya2-stream" for c in clips)
    assert clips[0].samples[0] == pytest.approx(1000 / 32768.0)
    assert clips[-1].samples[0] == pytest.approx(-1000 / 32768.0)
    assert sum(c.duration_s for c in clips) == pytest.approx(0.2)
    assert engine.calls[0]["stream"] is True


def test_tts_falls_back_when_engine_missing(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "tts")
    fallback = _FakeTtsFallback()

    def broken_factory(model_id):
        raise ImportError("maya3 is not installed")

    adapter = Maya2Tts(cfg.raw["maya"]["tts"], fallback=fallback,
                       factory=broken_factory)
    clip = adapter.synthesize("hello")
    assert clip.source == "fallback"
    assert fallback.calls == 1
    assert adapter.is_loaded is False


def test_tts_stream_falls_back_before_first_chunk(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "tts")
    fallback = _FakeTtsFallback()

    def broken_factory(model_id):
        raise RuntimeError("no cuda")

    adapter = Maya2Tts(cfg.raw["maya"]["tts"], fallback=fallback,
                       factory=broken_factory)
    clips = list(adapter.stream_synthesize("hello"))
    assert len(clips) == 1
    assert clips[0].source == "fallback"


def test_tts_stream_mid_stream_failure_raises(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "tts")
    adapter, _engine = _tts_adapter(cfg, engine=_FakeEngine(fail_after=1))
    with pytest.raises(Exception, match="after 1 chunks"):
        list(adapter.stream_synthesize("hello"))


def test_tts_default_factory_passes_device_and_max_seats(monkeypatch, shipped_cfg):
    cfg = _maya_config(shipped_cfg, "tts", {"max_seats": 2, "device": "cpu"})
    calls = {}

    def fake_factory(model_id, *, max_seats, device):
        calls.update(model_id=model_id, max_seats=max_seats, device=device)
        return _FakeEngine()

    monkeypatch.setattr(maya_tts, "_default_factory", fake_factory)
    adapter = Maya2Tts(cfg.raw["maya"]["tts"])
    clip = adapter.synthesize("नमस्ते")
    assert clip.duration_s == pytest.approx(3.0)
    assert calls == {
        "model_id": "fake/maya2-native",
        "max_seats": 2,
        "device": "cpu",
    }


def test_tts_rejects_speed_and_sample_rate(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "tts", {"speed": 1.1})
    with pytest.raises(TtsError, match="speed"):
        Maya2Tts(cfg.raw["maya"]["tts"])

    cfg = _maya_config(shipped_cfg, "tts", {"sample_rate": 16000})
    with pytest.raises(TtsError, match="24 kHz"):
        Maya2Tts(cfg.raw["maya"]["tts"])


def test_tts_empty_text_raises_before_loading(shipped_cfg):
    cfg = _maya_config(shipped_cfg, "tts")
    adapter, engine = _tts_adapter(cfg)
    with pytest.raises(TtsError, match="empty"):
        adapter.synthesize("   ")
    assert engine.calls == []

# ---------------------------------------------------------------------------
# opt-in real-model check (never in default CI: downloads ~1.6 GB + loads MPS)
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_maya_transcribe_real_model_mixed_opt_in(tmp_path):
    if os.environ.get("JARVIS_MAYA_INTEGRATION") != "1":
        pytest.skip("set JARVIS_MAYA_INTEGRATION=1 to run the real 1.56 GB model")
    from huggingface_hub import hf_hub_download

    from jarvis.io import read_wav

    wav = hf_hub_download(
        "maya-research/maya2-native",
        "samples/hi_ritvik.wav",
        local_dir=str(tmp_path),
    )
    adapter = MayaTranscribeStt({
        "model": "maya-research/maya-transcribe",
        "style": "mixed",
        "language": "Hindi",
        "max_seconds": 30,
        "device": "auto",
        "dtype": "auto",
    })
    adapter.warmup()  # absorb the one-time MPS compile (~20 s on this M6)
    tr = adapter.transcribe(read_wav(wav))
    assert tr.language == "hi"
    assert tr.script == "mixed"
    assert "पैंतालीस" in tr.text
    assert "मुंबई" in tr.text
