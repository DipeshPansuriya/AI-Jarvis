"""Protocol framing, audio codec and error codes (no model, no socket)."""

import numpy as np
import pytest

from jarvis.haru.protocol import (
    FRAME_SAMPLES,
    PROTOCOL,
    SAMPLE_RATE,
    ProtocolError,
    audio_to_b64,
    b64_to_audio,
    decode_line,
    encode_message,
    frame_header,
    parse_frame,
    unpack_audio,
)


def test_roundtrip_f32_mono():
    samples = np.linspace(-1, 1, FRAME_SAMPLES, dtype=np.float32)
    raw = b64_to_audio(audio_to_b64(samples), expected_samples=FRAME_SAMPLES)
    assert len(raw) == FRAME_SAMPLES * 4
    back = unpack_audio(raw)
    assert back.shape == (FRAME_SAMPLES,)
    assert np.array_equal(back, samples)


def test_encode_decode_line_and_protocol_version():
    message = {"type": "hello", "protocol": PROTOCOL, "n": 1}
    line = encode_message(message)
    assert line.endswith(b"\n")
    assert decode_line(line) == message
    bad = dict(message, protocol=999)
    with pytest.raises(ProtocolError, match="unsupported protocol"):
        decode_line(encode_message(bad))


def test_decode_rejects_non_json_and_non_objects():
    with pytest.raises(ProtocolError):
        decode_line(b"not json\n")
    with pytest.raises(ProtocolError):
        decode_line(b"[1,2,3]\n")
    with pytest.raises(ProtocolError):
        decode_line(b'{"protocol":1}\n')


def test_audio_payload_length_is_validated():
    good = audio_to_b64(np.zeros(FRAME_SAMPLES, dtype=np.float32))
    assert b64_to_audio(good, expected_samples=FRAME_SAMPLES)
    with pytest.raises(ProtocolError, match="expected 1600"):
        b64_to_audio(good, expected_samples=1600)
    # 3-byte payload is not a float32 sample count.
    with pytest.raises(ProtocolError, match="multiple of 4"):
        b64_to_audio("AAAA")


def test_parse_frame_validates_and_decodes():
    good = audio_to_b64(np.zeros(FRAME_SAMPLES, dtype=np.float32))
    audio = np.ones(FRAME_SAMPLES, dtype=np.float32) * 0.5
    message = frame_header(
        seq=7, index=3, text="hello", rms=0.5, peak=0.5, step_ms=42.0, done=False
    )
    message["audio_b64"] = audio_to_b64(audio)
    parsed = parse_frame(message, frame_samples=FRAME_SAMPLES)
    assert parsed["seq"] == 7 and parsed["index"] == 3
    assert parsed["text"] == "hello" and parsed["step_ms"] == 42.0
    assert np.array_equal(unpack_audio(parsed["audio_raw"]), audio)
    with pytest.raises(ProtocolError, match="expected a frame"):
        parse_frame({"type": "status", "audio_b64": good}, frame_samples=FRAME_SAMPLES)
    with pytest.raises(ProtocolError, match="no audio_b64"):
        parse_frame({"type": "frame"}, frame_samples=FRAME_SAMPLES)


def test_frame_header_is_json_serializable_with_audio_separate():
    # The header deliberately has no audio key: audio is a separate field so
    # the app can log a frame header without pulling 12.8 kB of PCM.
    header = frame_header(1, 0, "x", 0.0, 0.0, 1.0, False)
    assert "audio_b64" not in header
    assert encode_message(header).startswith(b'{"type":"frame"')