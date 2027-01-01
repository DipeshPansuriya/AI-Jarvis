"""Sarvam adapter tests: mocks only, never a live paid call.

Every test injects a FakeTransport (or blocks urllib entirely), so no test in
this suite can reach api.sarvam.ai. The transport is the only network edge;
the adapter's logic (auth, chunking, caps, usage log, audio decoding) is what
these tests exercise.
"""

import base64
import io
import json
import sys
import wave

import numpy as np
import pytest

from jarvis.stages import sarvam as sarvam_mod
from jarvis.stages.base import AudioClip
from jarvis.stages.sarvam import (
    SarvamError,
    SarvamFundingError,
    SarvamStt,
    SarvamTts,
    _chunk_text,
    _decode_pcm,
    _extract_tts_audio,
)


def _pcm_bytes(seconds: float, rate: int, freq: float = 440.0) -> bytes:
    count = int(rate * seconds)
    t = np.arange(count, dtype=np.float32) / rate
    samples = (0.2 * np.sin(2 * np.pi * freq * t)).astype("<i2")
    return samples.tobytes()


def _wav_bytes(samples: np.ndarray, rate: int, channels: int = 1) -> bytes:
    pcm = np.clip(samples, -1, 1)
    if pcm.ndim == 2:
        channels = pcm.shape[1]
    elif channels > 1:
        pcm = np.repeat(pcm.reshape(-1, 1), channels, axis=1)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes((pcm * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


class FakeTransport:
    """Stands in for HttpTransport; records every call, never touches network."""

    def __init__(self, audio: bytes | None = None, response: dict | None = None):
        self.calls: list[dict] = []
        self.audio = audio if audio is not None else _pcm_bytes(0.25, 22050)
        self.response = response

    def post_json(self, url: str, payload: dict, headers: dict) -> dict:
        self.calls.append({"url": url, "payload": payload, "headers": headers})
        if self.response is not None:
            return self.response
        return {"audios": [base64.b64encode(self.audio).decode("ascii")]}

    def post_multipart(
        self,
        url: str,
        fields: dict,
        files: dict,
        headers: dict,
    ) -> dict:
        self.calls.append(
            {"url": url, "fields": fields, "files": files, "headers": headers}
        )
        if self.response is not None:
            return self.response
        return {"transcript": "hello there", "language_code": "en-IN"}


class _NoKey:
    """Keychain backend with nothing stored (keeps tests off the real Keychain)."""

    def get(self, service: str, account: str) -> str | None:
        return None

    def add(self, service: str, account: str, password: str) -> None:
        raise AssertionError("test must not write the Keychain")

    def delete(self, service: str, account: str) -> bool:
        return False

    def contains(self, service: str, account: str) -> bool:
        return False


def _tts_cfg(**overrides) -> dict:
    cfg = {
        "model": "bulbul:v3",
        "persona": "ritu",
        "api_key_env": "SARVAM_API_KEY",
        "language": "en",
        "sample_rate": 22050,
        "max_text_chars": 2500,
        "price_usd_per_million_chars": 0.0,
        "caps": {"enabled": True, "per_request_usd": 0.05, "monthly_usd": 5.0,
                 "alert_fraction": 0.8},
        "usage_log": None,
        "enabled": True,
    }
    cfg.update(overrides)
    return cfg


def _stt_cfg(**overrides) -> dict:
    cfg = {
        "model": "saaras:v4",
        "language": "en",
        "api_key_env": "SARVAM_API_KEY",
        "sample_rate": 16000,
        "price_usd_per_million_chars": 0.0,
        "caps": {"enabled": True, "per_request_usd": 0.05, "monthly_usd": 5.0,
                 "alert_fraction": 0.8},
        "usage_log": None,
        "enabled": True,
    }
    cfg.update(overrides)
    return cfg


@pytest.fixture()
def key(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "sk-test-not-a-real-key")
    return "sk-test-not-a-real-key"


@pytest.fixture()
def no_stored_key(monkeypatch):
    """Pretend the Keychain has no Sarvam key either.

    The operator machine may legitimately have a real key stored; the
    'missing key' tests must exercise the missing-key path, not the
    Keychain fallback that would otherwise satisfy the request.
    """
    monkeypatch.setattr(
        sarvam_mod.keychain_mod, "api_key", lambda env_name, backend=None: None
    )


# --- wiring / no network at construction --------------------------------


def test_construction_makes_no_network_call(key, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("construction must not make a network call")

    monkeypatch.setattr(sarvam_mod.urllib.request, "urlopen", boom)
    tts = SarvamTts(_tts_cfg(), transport=FakeTransport())
    assert tts.model == "bulbul:v3" and tts.persona == "ritu"


def test_missing_model_falls_back_to_the_valid_default(key):
    tts = SarvamTts(_tts_cfg(model=""), transport=FakeTransport())
    assert tts.model == "bulbul:v3" and tts.persona == "ritu"


def test_missing_persona_is_a_config_error(key):
    with pytest.raises(SarvamError, match="persona is required"):
        SarvamTts(_tts_cfg(persona=""), transport=FakeTransport())


def test_rejects_model_ids_the_api_would_reject(key):
    # bulbul:v1/v2 are not in the Bulbul model enum; sarvam-medium is not a
    # Saaras model id. Both used to be the shipped defaults.
    with pytest.raises(SarvamError, match="not a valid Bulbul model"):
        SarvamTts(_tts_cfg(model="bulbul:v1"), transport=FakeTransport())
    with pytest.raises(SarvamError, match="not a valid Bulbul model"):
        SarvamTts(_tts_cfg(model="bulbul:v2"), transport=FakeTransport())
    with pytest.raises(SarvamError, match="not a valid Saaras model"):
        SarvamStt(_stt_cfg(model="sarvam-medium"), transport=FakeTransport())


def test_rejects_a_speaker_that_does_not_belong_to_the_model(key):
    # anushka is a bulbul:v2 speaker; bulbul:v3 rejects it with a 400.
    with pytest.raises(SarvamError, match="not a speaker for bulbul:v3"):
        SarvamTts(_tts_cfg(model="bulbul:v3", persona="anushka"), transport=FakeTransport())
    # bulbul:v3 accepts a real named speaker.
    tts = SarvamTts(_tts_cfg(persona="shubh"), transport=FakeTransport())
    assert tts.persona == "shubh"


def test_rejects_a_text_limit_above_the_api_cap(key):
    with pytest.raises(SarvamError, match="at most 2500"):
        SarvamTts(_tts_cfg(max_text_chars=3000), transport=FakeTransport())


def test_missing_key_is_a_clear_funding_error(key, monkeypatch, no_stored_key):
    monkeypatch.delenv("SARVAM_API_KEY")
    transport = FakeTransport()
    tts = SarvamTts(_tts_cfg(), transport=transport, keychain=_NoKey())
    with pytest.raises(SarvamFundingError) as exc:
        tts.synthesize("hello")
    message = str(exc.value)
    assert "SARVAM_API_KEY" in message
    assert "environment" in message
    assert "kokoro" in message  # tells the user how to stay local
    assert transport.calls == []


def test_disabled_provider_is_refused_before_the_key(key, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY")
    transport = FakeTransport()
    tts = SarvamTts(_tts_cfg(enabled=False), transport=transport)
    with pytest.raises(SarvamFundingError, match="voice.sarvam.enabled is false"):
        tts.synthesize("hello")
    assert transport.calls == []


# --- synthesis -----------------------------------------------------------


def test_synthesize_sends_the_documented_bulbul_fields(key):
    transport = FakeTransport()
    tts = SarvamTts(_tts_cfg(), transport=transport)
    clip = tts.synthesize("hello there")
    assert len(transport.calls) == 1
    call = transport.calls[0]
    assert call["url"] == sarvam_mod.TTS_ENDPOINT
    assert call["payload"] == {
        "model": "bulbul:v3",
        "text": "hello there",
        "language_code": "en-IN",
        "speaker": "ritu",
        "speech_sample_rate": 22050,
    }
    # The old contract used "voice"/"sample_rate" and a top-level "audio"
    # response; none of those may appear any more.
    assert "voice" not in call["payload"]
    assert "sample_rate" not in call["payload"]
    assert call["headers"]["API-Subscription-Key"] == key
    assert clip.sample_rate == 22050
    assert clip.source == "sarvam"
    assert abs(clip.duration_s - 0.25) < 0.01


def test_synthesize_maps_hindi_to_bcp47_and_keeps_the_sample_rate(key):
    transport = FakeTransport()
    tts = SarvamTts(_tts_cfg(language="hi", sample_rate=16000), transport=transport)
    tts.synthesize("नमस्ते")
    assert transport.calls[0]["payload"]["language_code"] == "hi-IN"
    assert transport.calls[0]["payload"]["speech_sample_rate"] == 16000


def test_synthesize_chunks_at_the_2500_character_limit(key):
    transport = FakeTransport()
    tts = SarvamTts(_tts_cfg(max_text_chars=2500), transport=transport)
    tts.synthesize("word " * 1400)  # ~7000 chars -> four requests
    assert len(transport.calls) >= 3
    assert all(len(call["payload"]["text"]) <= 2500 for call in transport.calls)
    rebuilt = "".join(call["payload"]["text"] for call in transport.calls)
    assert rebuilt.replace(" ", "") == ("word " * 1400).replace(" ", "")


def test_long_text_is_chunked_without_lost_characters(key):
    transport = FakeTransport()
    tts = SarvamTts(_tts_cfg(max_text_chars=20), transport=transport)
    text = "one two three four five six seven eight"
    tts.synthesize(text)
    assert len(transport.calls) > 1
    rebuilt = "".join(call["payload"]["text"] for call in transport.calls)
    assert rebuilt.replace(" ", "") == text.replace(" ", "")
    assert all(len(call["payload"]["text"]) <= 20 for call in transport.calls)


def test_chunk_text_prefers_sentence_boundaries():
    text = "One. Two! Three? Four five six seven"
    chunks = _chunk_text(text, 12)
    assert "".join(chunks).split() == text.split()
    assert all(len(chunk) <= 12 for chunk in chunks)
    assert chunks[0].strip().endswith("!")  # broke at a sentence boundary
    assert "".join(chunks) == text  # lossless re-join


def test_wav_payload_is_decoded_and_multi_channel_downmixed(key):
    samples = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    stereo = np.stack([samples, samples * 0.5], axis=1)
    transport = FakeTransport(audio=_wav_bytes(stereo, 16000, channels=2))
    tts = SarvamTts(_tts_cfg(sample_rate=16000), transport=transport)
    clip = tts.synthesize("hi")
    assert clip.sample_rate == 16000
    # downmixed mean of (1.0, 0.5) at the end
    assert abs(clip.samples[-1] - (0.5 + 0.25) / 2) < 0.02


def test_raw_pcm_payload_is_accepted(key):
    transport = FakeTransport(audio=_pcm_bytes(0.5, 8000))
    tts = SarvamTts(_tts_cfg(sample_rate=8000), transport=transport)
    clip = tts.synthesize("hi")
    assert clip.sample_rate == 8000
    assert len(clip.samples) == 4000


def test_synthesize_accepts_the_bulbul_v3_audios_envelope(key):
    """Bulbul v3 answers with top-level "audios": [base64 WAV], not "audio"."""
    samples = np.linspace(-0.4, 0.4, 3200, dtype=np.float32)
    wav = _wav_bytes(samples, 16000)
    transport = FakeTransport(
        response={"audios": [base64.b64encode(wav).decode("ascii")]}
    )
    tts = SarvamTts(_tts_cfg(sample_rate=16000), transport=transport)
    clip = tts.synthesize("hi")
    assert clip.sample_rate == 16000
    assert len(clip.samples) == 3200
    assert abs(float(clip.samples[-1]) - float(samples[-1])) < 1e-4


def test_extract_tts_audio_accepts_audios_list_and_takes_the_first_entry(key):
    first = _wav_bytes(np.linspace(-0.5, 0.0, 800, dtype=np.float32), 16000)
    second = _wav_bytes(np.linspace(0.5, 1.0, 800, dtype=np.float32), 16000)
    audio = _extract_tts_audio(
        {"audios": [base64.b64encode(first).decode("ascii"),
                    base64.b64encode(second).decode("ascii")]},
        16000,
    )
    assert len(audio) == 1600  # all entries concatenated
    assert audio[0] == pytest.approx(-0.5, abs=1e-3)
    assert audio[-1] == pytest.approx(1.0, abs=1e-3)


def test_extract_tts_audio_accepts_an_audio_string(key):
    wav = _wav_bytes(np.linspace(-0.25, 0.25, 400, dtype=np.float32), 8000)
    audio = _extract_tts_audio(
        {"audio": base64.b64encode(wav).decode("ascii")}, 8000
    )
    assert len(audio) == 400
    assert audio[0] == pytest.approx(-0.25, abs=1e-3)
    assert audio[-1] == pytest.approx(0.25, abs=1e-3)


def test_extract_tts_audio_accepts_a_dict_envelope(key):
    wav = _wav_bytes(np.linspace(-0.75, 0.75, 600, dtype=np.float32), 22050)
    audio = _extract_tts_audio(
        {"audio": {"audio_base64": base64.b64encode(wav).decode("ascii")}}, 22050
    )
    assert len(audio) == 600
    assert audio[0] == pytest.approx(-0.75, abs=1e-3)


def test_extract_tts_audio_rejects_an_audio_url(key):
    with pytest.raises(SarvamError, match="audio URL"):
        _extract_tts_audio({"audio": "https://example.com/a.wav"}, 22050)
    with pytest.raises(SarvamError, match="audio URL"):
        _extract_tts_audio(
            {"audios": ["https://example.com/a.wav"]}, 22050
        )


def test_extract_tts_audio_rejects_empty_audios_and_missing_fields(key):
    with pytest.raises(SarvamError, match="empty 'audios' list"):
        _extract_tts_audio({"audios": []}, 22050)
    with pytest.raises(SarvamError, match="no 'audio' or 'audios' field"):
        _extract_tts_audio({"nope": 1}, 22050)


def test_unexpected_audio_shape_is_a_clear_error(key):
    transport = FakeTransport(response={"audios": ["https://example.com/a.wav"]})
    tts = SarvamTts(_tts_cfg(), transport=transport)
    with pytest.raises(SarvamError, match="audio URL"):
        tts.synthesize("hi")
    for response in ({"nope": 1}, {"audios": []}, {"audios": "not-a-list"}):
        transport2 = FakeTransport(response=response)
        tts2 = SarvamTts(_tts_cfg(), transport=transport2)
        with pytest.raises(SarvamError, match="audios"):
            tts2.synthesize("hi")


def test_tts_concatenates_multiple_audio_items(key):
    wav = _wav_bytes(np.linspace(-0.3, 0.3, 1600, dtype=np.float32), 16000)
    transport = FakeTransport(
        response={"audios": [
            base64.b64encode(wav).decode("ascii"),
            base64.b64encode(wav).decode("ascii"),
        ]}
    )
    tts = SarvamTts(_tts_cfg(sample_rate=16000), transport=transport)
    clip = tts.synthesize("hi")
    assert clip.sample_rate == 16000
    assert len(clip.samples) == 3200


def test_multipart_encoder_sets_boundary_and_file_part():
    body, content_type = sarvam_mod._encode_multipart(
        {"model": "saaras:v4", "mode": "transcribe"},
        {"file": ("audio.wav", b"RIFFxxxxWAVE", "audio/wav")},
    )
    assert content_type.startswith("multipart/form-data; boundary=")
    boundary = content_type.split("boundary=")[1].encode()
    assert body.startswith(b"--" + boundary)
    assert b'name="model"' in body and b"saaras:v4" in body
    assert b'filename="audio.wav"' in body
    assert b"Content-Type: audio/wav" in body
    assert body.endswith(b"--" + boundary + b"--\r\n")


def test_empty_text_is_rejected_without_a_call(key):
    transport = FakeTransport()
    tts = SarvamTts(_tts_cfg(), transport=transport)
    with pytest.raises(SarvamError, match="empty text"):
        tts.synthesize("   ")
    assert transport.calls == []


# --- cost ceiling / usage log ---------------------------------------------


def test_per_request_cap_blocks_before_the_request(key):
    transport = FakeTransport()
    tts = SarvamTts(
        _tts_cfg(
            price_usd_per_million_chars=1_000_000.0,  # $1 per char - absurd on purpose
            caps={"enabled": True, "per_request_usd": 0.001,
                  "monthly_usd": 100.0, "alert_fraction": 0.8},
        ),
        transport=transport,
    )
    with pytest.raises(SarvamFundingError, match="per-request cap"):
        tts.synthesize("x" * 10)  # $10 projected
    assert transport.calls == []


def test_monthly_cap_blocks_after_usage(key, tmp_path):
    transport = FakeTransport()
    log = tmp_path / "usage.jsonl"
    tts = SarvamTts(
        _tts_cfg(
            price_usd_per_million_chars=1000.0,  # $0.001 per char
            caps={"enabled": True, "per_request_usd": 100.0,
                  "monthly_usd": 0.003, "alert_fraction": 0.8},
            usage_log=str(log),
        ),
        transport=transport,
    )
    tts.synthesize("x")  # $0.001, under the ceiling
    assert len(transport.calls) == 1
    with pytest.raises(SarvamFundingError, match="monthly ceiling"):
        tts.synthesize("x" * 10)  # would project past $0.003
    assert len(transport.calls) == 1  # the blocking request never went out
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(lines) == 1 and lines[-1]["chars"] == 1


def test_caps_can_be_disabled_without_code(key, tmp_path, capsys):
    transport = FakeTransport()
    log = tmp_path / "usage.jsonl"
    tts = SarvamTts(
        _tts_cfg(
            price_usd_per_million_chars=1_000_000.0,
            caps={"enabled": False, "per_request_usd": 0.001,
                  "monthly_usd": 0.0001, "alert_fraction": 0.8},
            usage_log=str(log),
        ),
        transport=transport,
    )
    clip = tts.synthesize("hello")  # would be $5 per char under the old cap
    assert clip.duration_s > 0
    assert "ceiling is disabled" in capsys.readouterr().err
    summary = tts.budget.summary()
    assert summary["cap_enabled"] is False
    assert summary["requests"] == 1
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(lines) == 1 and lines[0]["this_chars"] == 5


def test_unpriced_usage_is_tracked_but_not_priced(key, tmp_path, capsys):
    transport = FakeTransport()
    log = tmp_path / "usage.jsonl"
    tts = SarvamTts(
        _tts_cfg(price_usd_per_million_chars=0.0, usage_log=str(log)),
        transport=transport,
    )
    tts.synthesize("hello")
    assert "unpriced" in capsys.readouterr().err
    summary = tts.budget.summary()
    assert summary["cost_usd"] == 0.0
    assert summary["chars"] == 5
    entry = json.loads(log.read_text().splitlines()[-1])
    assert entry["chars"] == 5 and entry["cost_usd"] == 0.0


def test_usage_log_accumulates_and_never_contains_the_key(key, tmp_path):
    transport = FakeTransport()
    log = tmp_path / "usage.jsonl"
    tts = SarvamTts(_tts_cfg(usage_log=str(log)), transport=transport)
    tts.synthesize("hello")
    tts.synthesize("world")
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert [line["requests"] for line in lines] == [1, 2]
    assert lines[-1]["chars"] == 10
    assert key not in log.read_text()
    assert "sk-test" not in log.read_text()


def test_usage_log_write_failure_does_not_break_the_turn(key, tmp_path):
    transport = FakeTransport()
    tts = SarvamTts(
        _tts_cfg(usage_log="/nonexistent-root-dir/usage.jsonl"), transport=transport
    )
    clip = tts.synthesize("hello")  # must still succeed
    assert clip.duration_s > 0


# --- STT ------------------------------------------------------------------


def test_stt_posts_multipart_with_the_documented_fields(key):
    transport = FakeTransport(response={"transcript": "hello there",
                                        "language_code": "en-IN"})
    stt = SarvamStt(_stt_cfg(), transport=transport)
    clip = AudioClip(
        samples=np.zeros(1600, dtype=np.float32), sample_rate=16000, source="test"
    )
    transcript = stt.transcribe(clip)
    assert transcript.text == "hello there"
    assert transcript.language == "en-IN"
    assert len(transport.calls) == 1
    call = transport.calls[0]
    assert call["url"] == sarvam_mod.STT_ENDPOINT
    assert call["fields"] == {
        "model": "saaras:v4",
        "mode": "transcribe",
        "language_code": "en-IN",
    }
    filename, wav, content_type = call["files"]["file"]
    assert filename == "audio.wav"
    assert content_type == "audio/wav"
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
    with wave.open(io.BytesIO(wav), "rb") as buf:
        assert buf.getframerate() == 16000
        assert buf.getnchannels() == 1
        assert buf.getsampwidth() == 2
        assert buf.getnframes() == 1600


def test_stt_reads_transcript_and_language_code_not_the_old_fields(key):
    transport = FakeTransport(response={"text": "hello there", "language": "en"})
    stt = SarvamStt(_stt_cfg(), transport=transport)
    with pytest.raises(SarvamError, match="no 'transcript' field"):
        stt.transcribe(
            AudioClip(samples=np.zeros(100, dtype=np.float32), sample_rate=16000)
        )


def test_stt_empty_transcript_is_allowed_and_not_a_contract_error(key):
    transport = FakeTransport(response={"transcript": "  ", "language_code": "en-IN"})
    stt = SarvamStt(_stt_cfg(), transport=transport)
    transcript = stt.transcribe(
        AudioClip(samples=np.zeros(100, dtype=np.float32), sample_rate=16000)
    )
    assert transcript.text == ""  # silence; the pipeline decides it is a no-match


def test_stt_splits_a_long_clip_at_the_30_second_api_limit(key):
    transport = FakeTransport(response={"transcript": "x", "language_code": "en-IN"})
    stt = SarvamStt(_stt_cfg(), transport=transport)
    clip = AudioClip(
        samples=np.zeros(int(65 * 16000), dtype=np.float32), sample_rate=16000
    )
    transcript = stt.transcribe(clip)
    assert transcript.text == "x x x"
    assert len(transport.calls) == 3
    durations = []
    for call in transport.calls:
        wav = call["files"]["file"][1]
        with wave.open(io.BytesIO(wav), "rb") as buf:
            durations.append(buf.getnframes() / buf.getframerate())
    assert durations[0] == pytest.approx(30.0)
    assert durations[1] == pytest.approx(30.0)
    assert durations[2] == pytest.approx(5.0)
    assert all(duration <= 30.0 for duration in durations)


def test_stt_maps_hindi_to_bcp47(key):
    transport = FakeTransport(response={"transcript": "नमस्ते",
                                        "language_code": "hi-IN"})
    stt = SarvamStt(_stt_cfg(language="hi"), transport=transport)
    transcript = stt.transcribe(
        AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000)
    )
    assert transport.calls[0]["fields"]["language_code"] == "hi-IN"
    assert transcript.language == "hi-IN"


def test_stt_resamples_an_8k_clip_to_16k_before_uploading(key):
    transport = FakeTransport(response={"transcript": "hi", "language_code": "en-IN"})
    stt = SarvamStt(_stt_cfg(), transport=transport)
    stt.transcribe(
        AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=8000)
    )
    wav = transport.calls[0]["files"]["file"][1]
    with wave.open(io.BytesIO(wav), "rb") as buf:
        assert buf.getframerate() == 16000
        assert buf.getnframes() == 3200  # 0.2 s at the target rate


def test_stt_requires_a_key(key, monkeypatch, no_stored_key):
    monkeypatch.delenv("SARVAM_API_KEY")
    stt = SarvamStt(_stt_cfg(), transport=FakeTransport(), keychain=_NoKey())
    with pytest.raises(SarvamFundingError, match="SARVAM_API_KEY"):
        stt.transcribe(
            AudioClip(samples=np.zeros(100, dtype=np.float32), sample_rate=16000)
        )


def test_stt_disabled_is_refused(key, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY")
    stt = SarvamStt(_stt_cfg(enabled=False), transport=FakeTransport(),
                    keychain=_NoKey())
    with pytest.raises(SarvamFundingError, match="enabled is false"):
        stt.transcribe(
            AudioClip(samples=np.zeros(100, dtype=np.float32), sample_rate=16000)
        )


def test_stt_empty_clip_is_rejected(key):
    stt = SarvamStt(_stt_cfg(), transport=FakeTransport())
    with pytest.raises(SarvamError, match="empty clip"):
        stt.transcribe(AudioClip(samples=np.zeros(0, dtype=np.float32),
                                            sample_rate=16000))


# --- decoding helpers -----------------------------------------------------


def test_decode_pcm_resamples_a_wav_to_the_target_rate():
    samples = np.linspace(-0.2, 0.2, 800, dtype=np.float32)  # 0.1 s at 8 kHz
    decoded = _decode_pcm(_wav_bytes(samples, 8000), 16000)
    assert len(decoded) == 1600
    assert decoded.dtype == np.float32


def test_decode_pcm_rejects_truncated_raw_pcm():
    with pytest.raises(SarvamError, match="not whole s16le frames"):
        _decode_pcm(b"abc", 16000)


def test_default_transport_blocks_network_in_the_suite(key, monkeypatch):
    """Guard: the real transport must not be able to sneak a paid call in."""
    def blocked(*args, **kwargs):
        raise OSError("network disabled in tests")

    monkeypatch.setattr(sarvam_mod.urllib.request, "urlopen", blocked)
    tts = SarvamTts(_tts_cfg())  # default HttpTransport
    with pytest.raises(sarvam_mod.TransportError):
        tts.synthesize("hello")