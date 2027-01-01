"""Typed stage contracts.

Every stage takes typed input and returns typed output; stages never
import each other's implementations. Model names, voices and endpoints
are constructor arguments (fed from config), never literals here.
"""

from dataclasses import dataclass, field

import numpy as np


class StageError(RuntimeError):
    """Base class for stage failures."""


class CaptureAborted(StageError):
    """A live capture was asked to stop (app quitting, loop stopped): not a failure.

    Raised by the mic readers when their ``stop_event`` is set, after the
    stream was aborted and closed on the capture thread itself (row 2598), so
    a wake thread can end inside its window instead of finishing a 5 s read.
    """


class ToolCallParseError(StageError):
    """The LLM asked for a tool but its arguments could not be parsed.

    Raised (never swallowed into ``{}``) when a tool_calls entry is malformed:
    running a write tool with no arguments is worse than one retried request.
    ``tools.run_tool_loop`` retries the call once before giving up.
    """


@dataclass
class AudioClip:
    """Mono float32 audio in [-1, 1] plus its sample rate."""

    samples: np.ndarray
    sample_rate: int
    source: str = "<memory>"

    def __post_init__(self):
        self.samples = np.asarray(self.samples, dtype=np.float32)

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate if self.sample_rate else 0.0


@dataclass
class SpeechSegment:
    """A contiguous run of speech detected inside an AudioClip."""

    samples: np.ndarray
    sample_rate: int
    start_s: float
    end_s: float


@dataclass
class Transcript:
    """STT output.

    script is set by adapters that let the caller choose the output script
    ("native" = Devanagari, "mixed" = Devanagari + Latin English). Adapters
    that do not expose that choice leave it None; it is never inferred.
    """

    text: str
    language: str | None
    duration_s: float
    script: str | None = None


@dataclass
class ToolCall:
    """One function call requested by the LLM.

    arguments is always a dict: the OpenAI-compatible clients send it as a
    JSON string and the Ollama native client as an object; both are parsed
    into a dict here so the tool loop never cares which shape arrived.
    """

    id: str
    name: str
    arguments: dict


@dataclass
class ChatMessage:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str
    # Tool-loop fields (phase 2). Plain chat messages leave them None.
    tool_call_id: str | None = None  # set on role="tool" result messages
    tool_calls: list[ToolCall] | None = None  # set on assistant messages


@dataclass
class LlmReply:
    """LLM output."""

    text: str
    model: str
    # Empty list for a plain text reply; non-empty when the model wants
    # tools run (phase 2 agent loop, ADR Decision 3).
    tool_calls: list[ToolCall] = field(default_factory=list)