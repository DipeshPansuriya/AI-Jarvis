"""Wire contract between the Qt app and the ``harud`` helper.

Why JSON lines and not binary framing
-------------------------------------
The pilot needs a contract that is easy to inspect, test and debug from a
shell: one UTF-8 JSON object per line, newline terminated. Audio is
24 kHz mono float32, 3200 samples per 133 ms frame; base64 that is ~17 KB
per frame (~130 kB/s), trivial on loopback and small enough to log a frame
header without sending the payload. A binary length-prefixed frame would
save a few kilobytes and cost a whole class of framing bugs.

Why the helper is a separate process
-----------------------------------
MLX keeps GPU/Metal state per thread and an MLX crash (or an illegal memory
access in a Metal kernel) must not take down the Qt process. The helper owns
the model and the DuplexSession; the app owns capture/playback and the UI.
If the helper dies, the app sees a closed socket and falls back to the
current pipeline. Crash isolation was the reason for the split in the first
place, so the protocol has to make that failure obvious: every error carries
a machine-readable ``code``.

Wire format
-----------
App -> helper
    {"type":"hello","protocol":1,"app":"ai-os-qt"}
    {"type":"start","protocol":1,"card":"...","reference":"/path/voice.wav",
     "sample_rate":24000,"frame_samples":3200,"seed":0,"speak_first":false}
    {"type":"audio","protocol":1,"seq":12,"sample_rate":24000,
     "samples_b64":"..."}              # float32 LE mono, FRAME_SAMPLES
    {"type":"barge_in","protocol":1,"reason":"user tap"}
    {"type":"status","protocol":1}
    {"type":"stop","protocol":1}
    {"type":"shutdown","protocol":1}

Helper -> app
    {"type":"hello","protocol":1,"helper":"harud","model":"...","loader":"eightbit",
     "sample_rate":24000,"frame_samples":3200}
    {"type":"loading","protocol":1,"stage":"load"}
    {"type":"ready","protocol":1,"load_ms":2900,"peak_mb":7300,"rss_mb":6900,
     "first_text":"...","first_audio_b64":"...","first_rms":0.0}
    {"type":"frame","protocol":1,"seq":12,"index":3,"text":"...",
     "audio_b64":"...","rms":0.01,"peak":0.4,"step_ms":52.0,"done":false}
    {"type":"status","protocol":1,"state":"running","rss_mb":...,"peak_mb":...,
     "frames":...,"input_frames":...,"rt":0.44,"last_step_ms":51.0}
    {"type":"barge_in_ack","protocol":1}
    {"type":"stopped","protocol":1}
    {"type":"error","protocol":1,"code":"model_unavailable","message":"...",
     "retryable":true}

Audio payloads are little-endian float32 mono. ``frame.seq`` is the app's
input sequence number the frame was produced from; the helper echoes it so
the app can correlate input and output (and detect a lost/duplicate frame).
``done`` is true when the session reached its frame cap (the pilot leaves
the cap open; the app ends the session on Stop or an idle timeout).
"""

from __future__ import annotations

import base64
import json
import struct
from typing import Any, Iterable, Iterator

PROTOCOL = 1

SAMPLE_RATE = 24000
FRAME_SAMPLES = 3200
FRAME_RATE = SAMPLE_RATE / FRAME_SAMPLES  # 7.5 Hz, one frame per 133.3 ms

MAX_LINE_BYTES = 4 * 1024 * 1024  # a 3200-sample float32 frame base64 is ~17 KB

# Error codes the app branches on (fallback / resource guard / config).
ERROR_MODEL_UNLOADABLE = "model_unavailable"
ERROR_RESOURCE_GUARD = "resource_guard"
ERROR_PROTOCOL = "protocol_error"
ERROR_BUSY = "busy"
ERROR_INTERNAL = "internal_error"

AUDIO_DTYPE = "<f4"  # little-endian float32, PortAudio-compatible
AUDIO_ITEMSIZE = 4


class ProtocolError(ValueError):
    """The peer sent something that is not a valid protocol message."""


def audio_to_b64(samples: "object") -> str:
    """Encode mono float32 samples (or raw little-endian bytes) for the wire."""
    if isinstance(samples, (bytes, bytearray, memoryview)):
        raw = bytes(samples)
    else:
        import numpy as np

        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        raw = arr.astype("<f4", copy=False).tobytes()
    return base64.b64encode(raw).decode("ascii")


def b64_to_audio(payload: str, *, expected_samples: int | None = None) -> bytes:
    """Decode a base64 audio payload, validating length when asked."""
    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as exc:  # noqa: BLE001 - surfaced as a protocol error
        raise ProtocolError(f"audio is not valid base64: {exc}") from exc
    if len(raw) % AUDIO_ITEMSIZE != 0:
        raise ProtocolError(f"audio payload is {len(raw)} bytes, not a multiple of 4")
    if expected_samples is not None and len(raw) // AUDIO_ITEMSIZE != expected_samples:
        raise ProtocolError(
            f"audio payload has {len(raw) // AUDIO_ITEMSIZE} samples, "
            f"expected {expected_samples}"
        )
    return raw


def audio_bytes_to_array(raw: bytes):
    """Decode raw little-endian float32 bytes to a 1-D float32 numpy array."""
    import numpy as np

    return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=False)


def encode_message(message: dict[str, Any]) -> bytes:
    """Serialize one protocol message as a single newline-terminated line."""
    body = json.dumps(message, separators=(",", ":"), ensure_ascii=False)
    if len(body) > MAX_LINE_BYTES:
        raise ProtocolError(f"protocol line is {len(body)} bytes (limit {MAX_LINE_BYTES})")
    return (body + "\n").encode("utf-8")


def decode_line(line: bytes | str) -> dict[str, Any]:
    """Parse one line; raises ProtocolError with the offending line quoted."""
    if isinstance(line, bytes):
        try:
            text = line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProtocolError(f"line is not UTF-8: {exc}") from exc
    else:
        text = line
    if not text.strip():
        raise ProtocolError("empty line")
    try:
        message = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"invalid JSON: {exc}: {text[:200]!r}") from exc
    if not isinstance(message, dict):
        raise ProtocolError(f"message must be a JSON object, got {type(message).__name__}")
    if "type" not in message:
        raise ProtocolError("message has no 'type'")
    if "protocol" in message and int(message["protocol"]) != PROTOCOL:
        raise ProtocolError(f"unsupported protocol {message['protocol']}")
    return message


def iter_lines(lines: Iterable[bytes]) -> Iterator[dict[str, Any]]:
    """Decode an iterable of lines, skipping nothing but raising on bad input."""
    for line in lines:
        if not line.strip():
            continue
        yield decode_line(line)


def pack_audio(samples: "object") -> bytes:
    """numpy array / iterable -> raw little-endian float32 bytes."""
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    return arr.astype("<f4", copy=False).tobytes()


def unpack_audio(raw: bytes) -> "object":
    """raw little-endian float32 bytes -> 1-D float32 numpy array."""
    import numpy as np

    return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=False)


def frame_header(seq: int, index: int, text: str, rms: float, peak: float,
                 step_ms: float, done: bool) -> dict[str, Any]:
    """Build the non-audio half of a ``frame`` message (tests can assert on it)."""
    return {
        "type": "frame",
        "protocol": PROTOCOL,
        "seq": int(seq),
        "index": int(index),
        "text": text,
        "rms": float(rms),
        "peak": float(peak),
        "step_ms": float(step_ms),
        "done": bool(done),
    }


def parse_frame(message: dict[str, Any], *, frame_samples: int = FRAME_SAMPLES) -> dict:
    """Validate a ``frame`` message and return its fields plus decoded audio bytes.

    Raises ProtocolError on a malformed frame so a corrupt frame never looks
    like a silent model turn.
    """
    if message.get("type") != "frame":
        raise ProtocolError(f"expected a frame, got {message.get('type')!r}")
    payload = message.get("audio_b64")
    if not isinstance(payload, str):
        raise ProtocolError("frame has no audio_b64 string")
    raw = b64_to_audio(payload, expected_samples=frame_samples)
    return {
        "seq": int(message.get("seq", -1)),
        "index": int(message.get("index", -1)),
        "text": str(message.get("text") or ""),
        "rms": float(message.get("rms", 0.0)),
        "peak": float(message.get("peak", 0.0)),
        "step_ms": float(message.get("step_ms", 0.0)),
        "done": bool(message.get("done", False)),
        "audio_raw": raw,
    }


def ack_error(message: dict[str, Any]) -> tuple[str, str]:
    """Return an error code/message pair from a helper ``error`` message."""
    code = str(message.get("code") or ERROR_INTERNAL)
    text = str(message.get("message") or code)
    return code, text