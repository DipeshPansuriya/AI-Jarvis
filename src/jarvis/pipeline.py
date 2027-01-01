"""End-to-end voice pipeline: wake -> VAD -> STT -> LLM -> TTS.

Every stage is built by name from config (see stages/__init__.py).
The LLM stage is chosen by profile (ollama | splash | ...).

QA GAP-1: on the tool-free path the LLM token stream is consumed and TTS
is synthesized sentence-by-sentence as chunks complete (first audio ASAP);
file mode concatenates the clips into the one wav it writes. The tool-loop
path keeps the buffered complete() call (tool calls need the full reply).

Turn budget (2026-12-15): a turn is capped at TURN_DEADLINE_S and every stage
is timed to the log. Without that, a stalled LLM stream ran to the 60s UI
watchdog, which cancelled the turn while the worker was still alive - the
late result was dropped and the user saw a cancelled turn with no stage
evidence. The HTTP client's socket timeout is clamped under the budget so a
silent stream fails inside the turn instead of racing the watchdog.

The first turn also prefetches the TTS model in a daemon thread during the
LLM stage: the one-time Kokoro load (~6.5 s typical, 21 s on a loaded
machine) would otherwise be added to the first TTS stage, and the load is
idempotent/lock-guarded.

Row 2510 adds flag-gated barge-in (`app.barge_in`, default true): while the
player speaks, a VAD-only capture runs; sustained speech over the measured
echo stops playback and cancels the turn, and the captured utterance opens
the next turn. Off = the exact one-by-one loop.
"""

import contextlib
import inspect
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import heard
from .basics import strict_bool
from .config import JarvisConfig, assistant_name
from .io import write_wav
from .sentence_segmenter import SentenceSegmenter, split_sentences
from .stages import build_llm, build_stt, build_tts, build_vad, build_wake
from .stages.base import AudioClip, ChatMessage, StageError
from .stages.llm_router import LlmRouter, build_router_from_config
from .stages.tts import trim_clip_edges
from .stages.reasoning import (
    ReasoningFilter,
    public_reply_text,
    strip_reasoning_preamble,
)

# Per-turn cap for the whole pipeline (55s, under the desktop's 60s UI
# watchdog so the pipeline fails first and names the stage). The UI watchdog
# stays as a backstop for blocking local calls.
TURN_DEADLINE_S = 55.0


def _is_reasoning_preamble(chunk: str) -> bool:
    """True when the whole chunk is reasoning prose, not an answer."""
    return bool(chunk) and strip_reasoning_preamble(chunk) == ""


class _StreamRepeatGuard:
    """Drop a stream chunk the server delivers a second time (C-FF-14).

    A transport hiccup can replay the delta the pipeline already consumed;
    fed twice it would land in the reply text and be synthesized/sounded
    twice. An exact repeat of the previous accepted delta inside one turn is
    treated as a re-delivery and skipped. Only the immediate neighbour is
    compared, so a word or sentence the model genuinely repeats later in the
    reply is still delivered.
    """

    __slots__ = ("_last", "dropped")

    def __init__(self) -> None:
        self._last: str | None = None
        self.dropped = 0

    def accept(self, delta: str) -> bool:
        """True = deliver this delta; False = it re-delivers the previous one."""
        if delta and delta == self._last:
            self.dropped += 1
            return False
        self._last = delta
        return True


class _CancelAwareRegistry:
    """The tool registry, polled for cancellation before every tool call (kill switch, stop word)."""

    def __init__(self, inner, check):
        self._inner = inner
        self._check = check

    def execute(self, name, args):
        self._check(f"tool {name}")
        return self._inner.execute(name, args)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class PipelineError(StageError):
    pass


class EchoDetected(PipelineError):
    """The transcript is (mostly) our own last reply picked up by the mic."""


class StopRequested(EchoDetected):
    """A voice stop word ("stop", "ruko", "रुको", "bas", "cancel") was the whole utterance.

    Playback was stopped and the in-flight turn cancelled; there is no reply. A subclass of
    EchoDetected so a UI that drops echo turns silently drops this one silently too.
    """


class TurnCancelled(EchoDetected):
    """The turn was cancelled (`cancel_turn`, or a stop word on a newer turn) before it finished."""


# A failed warmup is retried with a growing delay and given up after this many
# attempts (R33): the old code spawned a new thread on every single turn.
WARMUP_MAX_ATTEMPTS = 3
WARMUP_BACKOFF_S = 30.0


@dataclass
class RunResult:
    transcript_text: str
    reply_text: str
    llm_profile: str
    output_path: Path
    transcript_language: str | None = None
    tool_iterations: int = 0  # agent-loop iterations used (phase 2)
    # QA GAP-1: seconds from LLM stream start to first synthesized audio
    # chunk (streaming path only; None on the buffered tool/complete paths)
    first_audio_s: float | None = None

    # Row 2598: True when the turn had nothing usable (silence, empty or
    # too-short transcript): the caller shows nothing and treats it as quiet.
    quiet: bool = False
    reason: str = ""


def _trim_ms(section) -> int | None:
    """`voice.trim_silence` -> ms of quiet kept per clip edge, or None when off."""
    if not isinstance(section, dict) or not section.get("enabled", False):
        return None
    try:
        return max(0, int(section.get("keep_ms", 40)))
    except (TypeError, ValueError):
        return 40


def _mic_barge_blocks(sample_rate: int = 16000):
    """Row 2510: VAD-only capture for barge-in — blocks from the default input.

    Opens its own short-lived stream (the desktop recorder is closed while the
    reply plays), and the generator closes it on exit. Imported lazily so a
    headless/test run never touches sounddevice.
    """
    from . import mic

    return mic._live_blocks(mic.normalize_device(None), int(sample_rate))


def _local_now() -> datetime:
    return datetime.now().astimezone()


def _datetime_line(now: datetime) -> str:
    return (
        f"Current local date and time: {now.strftime('%A %Y-%m-%d %H:%M')} {now.tzname() or ''}. "
        "Use it for today, tomorrow, the weekday and when setting reminders."
    ).replace("  ", " ")


def with_turn_context(system_prompt: str, has_tools: bool) -> str:
    """Base prompt + today's local date/time + the data-freshness rule + the action-honesty line (N-1, N-2).

    Shared by the voice turn and the web /api/chat so both say the same things.
    """
    from . import freshness
    from .tools import action_honesty_line

    extra = f"{_datetime_line(_local_now())}\n{freshness.rule_line()}\n\n{action_honesty_line(has_tools)}"
    return f"{system_prompt}\n\n{extra}" if system_prompt else extra


class VoicePipeline:
    def __init__(
        self,
        wake,
        vad,
        stt,
        llm,
        tts,
        system_prompt: str,
        llm_profile_name: str,
        memory=None,
        tool_registry=None,
        max_tool_iterations: int = 5,
        turn_deadline_s: float = TURN_DEADLINE_S,
        logger=None,
        chunk_sink=None,
        text_sink=None,
        pronunciation=None,
        echo_guard=None,
        stream_playback: bool = True,
        segmenter_cfg: dict | None = None,
        reminder_poller=None,
        warmup_clock=time.monotonic,
        trim_silence_ms: int | None = None,
        fast_path=None,
        acks=None,
        app_notes=None,
        barge_in: bool = False,
        barge_in_clock=time.monotonic,
        barge_in_cfg: dict | None = None,
        barge_in_vad: bool = False,
        llm_router: LlmRouter | None = None,
    ):
        # chunk_sink(clip) -> bool|None: gets each synthesized sentence as soon as
        # it exists (the AudioPlayer.enqueue of the UI). Returning False means
        # "stopped": the rest of the reply is not synthesized. text_sink(sentence)
        # gets the sentence text. Without a sink nothing changes: one wav.
        self.chunk_sink = chunk_sink
        self.text_sink = text_sink
        self.pronunciation = pronunciation  # PronunciationTable | None (TTS text only)
        self.echo_guard = echo_guard  # EchoGuard | None
        # Row 2510: barge-in (talk over the reply). Off = the old one-by-one loop.
        self.barge_in = bool(barge_in)
        self._barge_cfg = dict(barge_in_cfg or {})
        self._barge_clock = barge_in_clock
        self._barge_vad = bool(barge_in_vad)
        self.barge_in_source = None   # () -> iterable of float blocks (VAD-only capture)
        self.barge_monitor = None     # echo_guard.BargeInMonitor | None
        self.on_barge_in = None       # (AudioClip) -> None: start the next turn
        self.barge_in_auto_turn = False
        self._barge_player = None
        self._barge_thread = None
        self._barge_stop = threading.Event()
        self._barge_failed = False
        self._barge_vad_ready = False
        self._barge_stats = {"turns": 0, "triggers": 0, "stopped": 0, "utterances": 0}
        self._last_turn = None        # (output_wav, chunk_sink, text_sink) for an auto turn
        self.stream_playback = bool(stream_playback)
        self.segmenter_cfg = dict(segmenter_cfg or {})
        # Row 2384: quiet kept at each end of a synthesized clip (ms); None = clips untouched.
        self.trim_silence_ms = None if trim_silence_ms is None else max(0, int(trim_silence_ms))
        # Row 2384: FastPath | None. Stop words and instant commands are answered here, before the LLM.
        self.fast_path = fast_path
        if fast_path is not None and getattr(fast_path, "logger", None) is None:
            with contextlib.suppress(Exception):
                fast_path.logger = self._log  # FastPath.handle logs by exception type
        # Row 2384: AckCache | None. On tool turns a short cached "Okay" plays if the LLM is slow.
        self.acks = acks
        self._tts_lock = threading.Lock()  # one synthesis at a time (turn vs background ack render)
        # Called when a stop word was heard, to silence playback (the UI sets it to its Stop handler;
        # without it the pipeline stops the player that owns `chunk_sink`, when there is one).
        self.stop_hook = None
        # Row 2395: () -> bool, "audio is playing now" (bind_player sets it from the player). Stop words are
        # honoured only while a turn or playback is active.
        self.playback_probe = None
        # Cancel bookkeeping (rows 6, 23): every utterance gets a sequence number when it STARTS
        # (capture / first stage), and a cancel means "turns numbered below N". A stop word heard in
        # utterance S cancels only turns older than S, so a command spoken right after "stop" (started
        # while S was still in STT) is never cancelled by it. The global `cancel_turn()` cancels all started.
        self._turn_seq = 0
        self._cancel_before = 0
        self._active: set[int] = set()
        self._cancel_lock = threading.Lock()
        # Row 2395: one STT at a time on the shared model. `mic.EarlyStt` takes this lock (it reads it from
        # `transcribe_clip.__self__`) around its snapshots, and the normal STT below holds it too.
        self.stt_lock = threading.RLock()
        self._tl = threading.local()  # per turn thread: the `cancelled()` check of the running turn
        self.reminder_poller = reminder_poller
        self.fact_extractor = None  # FactExtractor | None (set by from_config)
        self.heard = None  # heard.HeardStore | None: "What I heard" (row 2426, set by from_config)
        self._last_stt = None  # the last Transcript from the STT stage, for its language and confidence
        self._warm: dict[str, dict] = {}
        self._warm_clock = warmup_clock
        self.wake = wake
        self.vad = vad
        self.stt = stt
        self.llm = llm
        # Row 2598: the fallback router (None when the pipeline was built with a
        # plain LLM object, e.g. a test or a per-run profile override).
        self.llm_router = llm_router
        self.tts = tts
        self.system_prompt = system_prompt
        self.llm_profile_name = llm_profile_name
        self.memory = memory  # MemoryService | None (phase 2 injection)
        self.tool_registry = tool_registry  # ToolRegistry | None (phase 2 loop)
        # P3-08: AppNotes | None. A note rides in the prompt only when its app or
        # connector is the target; `target_app` is an optional caller hint (the app
        # in front of the user) and never grants anything, it only adds text.
        self.app_notes = app_notes
        self.target_app: str | None = None
        self.max_tool_iterations = int(max_tool_iterations)
        self.turn_deadline_s = float(turn_deadline_s)
        self.logger = logger

        # The HTTP client's socket timeout must sit under the turn budget, or a
        # silent stream blocks the worker past the desktop watchdog and its
        # late result is dropped. Clamp once at construction (config may ask
        # for 120s; the voice turn cannot afford that).
        client_timeout = getattr(self.llm, "timeout_s", None)
        if client_timeout is not None:
            limit = max(1.0, self.turn_deadline_s - 5.0)
            if float(client_timeout) > limit:
                self._log(
                    f"llm socket timeout {float(client_timeout):.0f}s -> {limit:.0f}s "
                    f"(turn budget {self.turn_deadline_s:.0f}s)"
                )
                self.llm.timeout_s = limit

    def _turn_llm(self) -> tuple[object, str]:
        """The LLM to use for this turn, with the offline fallback applied (row 2598).

        Switches ``self.llm``/``self.llm_profile_name`` for the turn so every
        stage (streaming, tool loop, complete) uses the same profile.
        """
        router = getattr(self, "llm_router", None)
        if router is None:
            return self.llm, self.llm_profile_name
        llm, name = router.turn()
        if name != self.llm_profile_name:
            self._log(f"llm: profile {self.llm_profile_name} -> {name} for this turn")
        self.llm = llm
        self.llm_profile_name = name
        return llm, name

    def _quiet_result(self, reason: str, clip, output_wav, transcript_text: str = "",
                     transcript_language: str | None = None) -> RunResult:
        """A turn that had nothing usable: a quiet outcome, not an error (row 2598).

        The window logs at most one debug line, appends no bubble and re-arms
        (or backs off). The caller must still close the player's turn.
        """
        self._log(f"voice: quiet turn ({reason}); no answer, no bubble")
        return RunResult(
            transcript_text=transcript_text or "",
            reply_text="",
            llm_profile=self.llm_profile_name,
            output_path=Path(output_wav),
            transcript_language=transcript_language,
            quiet=True,
            reason=reason,
        )

    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger(f"pipeline: {message}")

    def _app_note_block(self, text: str) -> str:
        """P3-08: the per-app note block for this turn, or "" (never fails the turn)."""
        notes = self.app_notes
        if notes is None:
            return ""
        try:
            return notes.block_for(text, target=self.target_app)
        except Exception as exc:  # noqa: BLE001 - a note must never break a turn
            self._log(f"app notes skipped: {type(exc).__name__}")
            return ""

    def close(self) -> None:
        """Release background resources (R14: the reminder polling thread)."""
        self._barge_stop.set()
        thread, self._barge_thread = self._barge_thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)
        poller, self.reminder_poller = self.reminder_poller, None
        if poller is not None:
            with contextlib.suppress(Exception):
                poller.stop()

    # -- cancel / stop ----------------------------------------------------

    def cancel_turn(self) -> None:
        """Cancel every turn that is running now (they raise TurnCancelled at their next check).

        A turn that starts after this call is not affected. Safe from any thread.
        """
        with self._cancel_lock:
            self._cancel_before = self._turn_seq + 1

    def _cancel_older_than(self, seq: int) -> None:
        """Cancel the turns that started before utterance `seq` (what a spoken stop word does)."""
        with self._cancel_lock:
            self._cancel_before = max(self._cancel_before, seq)

    def _begin_utterance(self) -> int:
        """Number this thread's utterance once, at its start (idempotent until `_end_utterance`)."""
        seq = getattr(self._tl, "seq", None)
        if seq is None:
            with self._cancel_lock:
                self._turn_seq += 1
                seq = self._turn_seq
                self._active.add(seq)
            self._tl.seq = seq
        return seq

    def _end_utterance(self) -> None:
        seq = getattr(self._tl, "seq", None)
        if seq is not None:
            self._tl.seq = None
            with self._cancel_lock:
                self._active.discard(seq)

    def _older_turn_running(self, seq: int) -> bool:
        with self._cancel_lock:
            return any(other < seq for other in self._active)

    def _playback_active(self, sink) -> bool:
        """True while audio is playing: the probe (`bind_player`), the sink's player, or the echo guard."""
        probe = self.playback_probe
        try:
            if callable(probe):
                return bool(probe())
            owner = getattr(sink, "__self__", None)  # bound AudioPlayer.enqueue
            playing = getattr(owner, "is_playing", None)
            if playing is not None:
                return bool(playing() if callable(playing) else playing)
            guard = self.echo_guard
            return bool(guard is not None and getattr(guard, "active", False))
        except Exception as exc:  # noqa: BLE001 - an unreadable probe means "nothing playing"
            self._log(f"playback probe failed: {type(exc).__name__}")
            return False

    def _killswitch(self):
        try:
            from .killswitch import get_killswitch

            return get_killswitch()
        except Exception:  # noqa: BLE001 - no kill switch is not a pipeline failure
            return None

    def _raise_if_cancelled(self, stage: str) -> None:
        """Called at every step of a turn (stage start, per sentence, per tool call)."""
        fn = getattr(self._tl, "cancelled", None)
        if fn is not None and fn():
            raise TurnCancelled(f"turn cancelled in stage {stage}")

    def bind_player(self, player) -> None:
        """Wire an AudioPlayer: a stop word stops it, and so does the kill switch (Esc twice).

        The UI calls this once where it builds the player. `pipe.cancel_turn` is registered with the
        kill switch in `from_config`; this adds `stop_playback`.
        """
        self.stop_hook = player.stop
        self.playback_probe = lambda: bool(getattr(player, "is_playing", False))
        # Row 2510: remember the player so a barge-in can stop it, and start the
        # VAD-only capture thread when a source is configured (from_config sets one).
        if self.barge_in:
            self._barge_player = player
            if self.barge_monitor is None:
                self.barge_monitor = self._make_barge_monitor()
            if self.barge_in_source is not None:
                self._start_barge_thread()
        ks = self._killswitch()
        if ks is not None:
            ks.register_action("stop_playback", player.stop)

    def _stop_playback(self, sink) -> None:
        hook = self.stop_hook
        if hook is None:
            owner = getattr(sink, "__self__", None)  # bound AudioPlayer.enqueue
            hook = getattr(owner, "stop", None)
        if callable(hook):
            try:
                hook()
            except Exception as exc:  # noqa: BLE001 - stopping must not raise into the turn
                self._log(f"stop hook failed: {type(exc).__name__}: {exc}")

    # -- barge-in (row 2510) ----------------------------------------------

    def _barge_playing(self) -> bool:
        player = self._barge_player
        try:
            if player is not None and bool(getattr(player, "is_playing", False)):
                return True
        except Exception:  # noqa: BLE001 - an unreadable probe means "not playing"
            pass
        guard = self.echo_guard
        return bool(guard is not None and guard.speaking)

    def _make_barge_monitor(self):
        """Build the monitor from `_barge_cfg` (every timing overridable for tests)."""
        from .echo_guard import BargeInMonitor

        allowed = (
            "min_speech_s", "debounce_s", "arm_after_s", "max_per_turn", "silence_s",
            "max_utterance_s", "echo_ratio", "echo_floor", "min_prob", "tail_keep_s",
            "frame_samples", "sample_rate", "threshold_floor",
        )
        kwargs = {k: v for k, v in self._barge_cfg.items() if k in allowed}
        return BargeInMonitor(guard=self.echo_guard, clock=self._barge_clock,
                              playing=self._barge_playing, **kwargs)

    def attach_barge_in(self, source=None, handler=None, auto_turn: bool | None = None,
                        monitor=None) -> None:
        """Arm barge-in: `source()` yields VAD-only blocks, `handler(clip)` starts the next turn.

        With no handler and ``auto_turn`` on, the pipeline runs the fresh
        utterance through the last turn's output path itself. The capture
        thread opens only once a player is bound (``bind_player``), so a
        headless/test pipeline never touches a device.
        """
        if source is not None:
            self.barge_in_source = source
        if handler is not None:
            self.on_barge_in = handler
        if auto_turn is not None:
            self.barge_in_auto_turn = bool(auto_turn)
        if monitor is not None:
            self.barge_monitor = monitor
        elif self.barge_in and self.barge_monitor is None:
            self.barge_monitor = self._make_barge_monitor()
        if self.barge_in and self._barge_player is not None and self.barge_in_source is not None:
            self._start_barge_thread()

    def feed_barge_in(self, samples, now: float | None = None) -> str:
        """Feed one mic block to the monitor: "ignore" | "trigger" | "utterance_ready" | "off"."""
        if not self.barge_in or self.barge_monitor is None:
            return "off"
        monitor = self.barge_monitor
        event = monitor.feed(samples, now=now)
        if event == "trigger":
            self._on_barge_trigger(monitor)
        elif event == "utterance_ready":
            clip = monitor.take()
            if clip is not None:
                self._on_barge_utterance(clip)
        return event

    def _on_barge_trigger(self, monitor) -> None:
        """Speech over us: stop playback immediately, then cancel the in-flight TTS."""
        self._barge_stats["triggers"] += 1
        player = self._barge_player
        try:
            if player is not None:
                player.stop()
            else:
                self._stop_playback(self.chunk_sink)
            self._barge_stats["stopped"] += 1
        except Exception as exc:  # noqa: BLE001 - a broken player must not kill the capture
            self._log(f"barge-in stop failed: {type(exc).__name__}: {exc}")
        self.cancel_turn()
        self._log(
            f"barge-in: speech over playback stopped it "
            f"(echo_ref {monitor.echo_ref:.2f}, gate {monitor.threshold:.2f})"
        )

    def _on_barge_utterance(self, clip) -> None:
        """The user finished the sentence that interrupted us: open the next turn."""
        self._barge_stats["utterances"] += 1
        self._log(f"barge-in: captured {clip.duration_s:.2f}s for the next turn")
        handler = self.on_barge_in
        if callable(handler):
            try:
                handler(clip)
                return
            except Exception as exc:  # noqa: BLE001 - the clip is still kept in the monitor
                self._log(f"barge-in handler failed: {type(exc).__name__}: {exc}")
        if not self.barge_in_auto_turn or self._last_turn is None:
            return
        output_wav, sink, text_sink = self._last_turn
        # The old sink carries the stopped turn's generation; the player's own
        # enqueue is the right sink for a new turn.
        sink = getattr(self._barge_player, "enqueue", None) or sink
        threading.Thread(
            target=self._barge_turn, args=(clip, output_wav, sink, text_sink),
            name="barge-in-turn", daemon=True,
        ).start()

    def _barge_turn(self, clip, output_wav, sink, text_sink) -> None:
        try:
            self.run_clip(clip, output_wav, chunk_sink=sink, text_sink=text_sink)
        except Exception as exc:  # noqa: BLE001 - the next turn's error stays in the log
            self._log(f"barge-in turn failed: {type(exc).__name__}: {exc}")

    def _install_barge_vad(self) -> None:
        monitor = self.barge_monitor
        if not self._barge_vad or monitor is None or self._barge_vad_ready:
            return
        self._barge_vad_ready = True  # one model per pipeline, never per reply
        try:
            from . import mic

            monitor.set_prob_fn(mic.default_frame_vad(16000, logger=self.logger))
        except Exception as exc:  # noqa: BLE001 - the peak gate still works without a VAD
            self._log(f"barge-in VAD unavailable ({type(exc).__name__}); using the peak gate")

    def _start_barge_thread(self) -> None:
        if not self.barge_in or self.barge_in_source is None or self._barge_failed:
            return
        thread = self._barge_thread
        if thread is not None and thread.is_alive():
            return
        if self.barge_monitor is None:
            self.barge_monitor = self._make_barge_monitor()
        self._barge_stop.clear()
        self._barge_thread = threading.Thread(
            target=self._barge_loop, name="barge-in", daemon=True
        )
        self._barge_thread.start()

    def _barge_loop(self) -> None:
        """Capture-only loop: runs while the player speaks, stops on trigger, yields the utterance."""
        monitor = self.barge_monitor
        source = self.barge_in_source
        if monitor is None or source is None:
            return
        while not self._barge_stop.is_set():
            try:
                if not self._barge_playing():
                    self._barge_stop.wait(0.02)
                    continue
                monitor.begin_turn()
                self._barge_stats["turns"] += 1
                self._install_barge_vad()  # lazy: no model load until a reply plays
                iterator = iter(source())
                try:
                    for block in iterator:
                        if self._barge_stop.is_set():
                            break
                        self.feed_barge_in(block)
                        if not self._barge_playing() and not monitor.capturing:
                            break
                finally:
                    close = getattr(iterator, "close", None)
                    if callable(close):
                        with contextlib.suppress(Exception):
                            close()
            except Exception as exc:  # noqa: BLE001 - no device / dead stream: barge-in off
                self._barge_failed = True
                self._log(
                    f"barge-in capture unavailable ({type(exc).__name__}: {exc}); "
                    "barge-in disabled for this run"
                )
                return

    # -- speech helpers ----------------------------------------------------

    def _spoken(self, text: str) -> str:
        """The text the synthesizer reads (pronunciation overrides applied)."""
        return self.pronunciation.apply(text) if self.pronunciation else text

    def _spoken_form(self, text: str) -> str | None:
        """What the voices read (Kokoro routing: numbers, transliteration), for the echo text check."""
        fn = getattr(self.tts, "spoken_text", None)
        if not callable(fn):
            return None
        try:
            out = fn(self._spoken(text))
        except Exception:  # noqa: BLE001 - the echo check is best effort, never fails a turn
            return None
        return out if isinstance(out, str) else None

    def _synth(self, text: str) -> AudioClip:
        """Synthesize one piece of text (pronunciation applied, edge silence trimmed when on)."""
        with self._tts_lock:
            clip = self.tts.synthesize(self._spoken(text))
        if self.trim_silence_ms is not None:
            clip = trim_clip_edges(clip, self.trim_silence_ms)
        return clip

    def _segmenter(self) -> SentenceSegmenter:
        cfg = self.segmenter_cfg
        return SentenceSegmenter(
            min_chars=int(cfg.get("min_chars", 12)),
            max_chars=int(cfg.get("max_chars", 220)),
        )

    def _emit(self, text: str, clip, sink, text_sink) -> bool:
        """Hand one finished sentence to the UI. False = the user stopped playback."""
        if text_sink is not None:
            try:
                text_sink(text)
            except Exception as exc:  # noqa: BLE001 - a UI bug must not fail the turn
                self._log(f"text_sink failed: {type(exc).__name__}: {exc}")
        if sink is None:
            return True
        try:
            return sink(clip) is not False
        except Exception as exc:  # noqa: BLE001
            self._log(f"chunk_sink failed: {type(exc).__name__}: {exc}")
            return True

    def _ensure_warm(self, label: str, stage) -> None:
        """Load a stage's model off the critical path, with a bounded retry (R33)."""
        if getattr(stage, "is_loaded", False):
            return
        warmer = getattr(stage, "warmup", None)
        if warmer is None:
            return
        state = self._warm.setdefault(label, {"thread": None, "fails": 0, "next": 0.0})
        thread = state["thread"]
        if thread is not None and thread.is_alive():
            return
        if state["fails"] >= WARMUP_MAX_ATTEMPTS or self._warm_clock() < state["next"]:
            return

        def _warm() -> None:
            # A warmup failure must not mask the real error from the stage
            # itself; it is retried later with a growing delay.
            try:
                warmer()
                state["fails"] = 0
            except Exception as exc:  # noqa: BLE001
                state["fails"] += 1
                state["next"] = self._warm_clock() + min(
                    300.0, WARMUP_BACKOFF_S * 2 ** (state["fails"] - 1)
                )
                self._log(
                    f"{label} warmup failed ({type(exc).__name__}); attempt "
                    f"{state['fails']}/{WARMUP_MAX_ATTEMPTS}"
                )

        state["thread"] = threading.Thread(target=_warm, name=f"{label}-warmup", daemon=True)
        state["thread"].start()

    def _speak_text(self, text: str, sink, text_sink, deadline: float, started: float):
        """Synthesize FINAL text. Returns (AudioClip, seconds-to-first-chunk | None).

        With a sink (and stream_playback on) the text is split into sentences and
        each one is handed over the moment it is synthesized, so the player
        starts on sentence 1 while the rest is still being made. Otherwise one
        synthesize() call, exactly as before.
        """
        self._raise_if_cancelled("tts")
        if sink is None or not self.stream_playback:
            return self._synth(text), None
        cfg = self.segmenter_cfg
        sentences = split_sentences(
            text, min_chars=int(cfg.get("min_chars", 12)), max_chars=int(cfg.get("max_chars", 220))
        )
        clips: list[AudioClip] = []
        first_s: float | None = None
        for sentence in sentences:
            self._raise_if_cancelled("tts")
            if time.perf_counter() >= deadline:
                raise PipelineError(
                    f"turn exceeded {self.turn_deadline_s:.0f}s in stage tts"
                )
            clip = self._synth(sentence)
            clips.append(clip)
            if first_s is None:
                first_s = time.perf_counter() - started
            if not self._emit(sentence, clip, sink, text_sink):
                break  # stopped by the user
        if not clips:
            raise PipelineError("LLM produced an empty reply")
        samples = np.concatenate([c.samples for c in clips])
        return AudioClip(samples=samples, sample_rate=clips[0].sample_rate,
                         source="stream"), first_s

    @classmethod
    def from_config(
        cls,
        cfg: JarvisConfig,
        llm_profile: str | None = None,
        logger=None,
        turn_deadline_s: float = TURN_DEADLINE_S,
        llm_notice=None,
    ) -> "VoicePipeline":
        from .images import build_image_backend
        from .memory import build_memory_service
        from functools import partial

        from .reminders import ReminderPoller, ReminderStore, notify_fired
        from .desktop_control import DesktopController
        from .tools import build_tool_registry

        profile = cfg.llm_profile(llm_profile)
        memory = build_memory_service(cfg.memory_cfg())
        # P3-08: one AppNotes for both the prompt block and the lookup tool.
        from .app_notes import AppNotes

        app_notes = AppNotes.from_config(cfg.raw)

        tool_registry = None
        reminder_poller = None
        controller = None
        tools_cfg = cfg.tools_cfg()
        skills_catalog = None
        skills_cfg = cfg.raw.get("skills") or {}
        if skills_cfg.get("enabled", True):
            from .skills import SkillCatalog

            skills_catalog = SkillCatalog.from_config(cfg.raw)
        if tools_cfg.get("enabled", False):
            from .browser_guard import build_browser_session
            from .calendar import build_calendar_backend
            from .mail import build_email_backend
            from .media import build_media_backend

            controller = DesktopController()
            reminders = ReminderStore(tools_cfg["reminders_db"])
            images = build_image_backend(cfg.images_cfg())
            calendar = build_calendar_backend(cfg.calendar_cfg())
            media = build_media_backend(cfg.media_cfg())
            email = build_email_backend(cfg.email_cfg())
            browser = build_browser_session(cfg.browser_cfg())
            gap = cfg.raw.get("gap_features") or {}
            research_cfg = gap.get("research") or cfg.raw.get("research") or {}
            file_cfg = gap.get("file_intelligence") or cfg.raw.get("file_intelligence") or {}
            tool_registry = build_tool_registry(
                tools_cfg,
                memory=memory,
                reminders=reminders,
                images=images,
                calendar=calendar,
                media=media,
                email=email,
                browser=browser,
                research_local_roots=research_cfg.get("local_roots", []),
                file_root=file_cfg.get("root"),
                controller=controller,
                control_mutations=False,
                skills=skills_catalog,
                app_cfg=cfg.raw,
                app_notes=app_notes,
            )
            poll_interval = float(tools_cfg.get("reminder_poll_interval_s", 5.0))
            if poll_interval > 0:
                reminder_poller = ReminderPoller(reminders, poll_interval_s=poll_interval)
                reminder_poller.on_fire = partial(notify_fired, name=assistant_name(cfg.raw))
                reminder_poller.start()

        from .echo_guard import EchoGuard
        from .fact_extractor import build_fact_extractor
        from .fast_path import FastPath
        from .pronunciation import PronunciationTable

        llm = build_llm(profile)
        # Row 2598: offline fallback to llm.fallback_profile (default ollama).
        # The router probes /models (1.5 s, cached 30 s) before each turn and
        # swaps the profile for that turn; the window gets the notices through
        # `llm_notice` (guarded dock hook) and the dashboard chat shares the
        # same router via the pipeline's `llm_router`.
        router = None
        try:
            router = build_router_from_config(
                cfg,
                logger=logger,
                notice=llm_notice,
                primary=profile["_name"],
            )
        except Exception as exc:  # noqa: BLE001 - a router problem must not block the pipeline
            if logger is not None:
                logger(f"llm router unavailable: {type(exc).__name__}: {exc}")
        voice_cfg = cfg.raw.get("voice") or {}
        stream_cfg = voice_cfg.get("stream_playback") or {}
        if not isinstance(stream_cfg, dict):
            stream_cfg = {}
        # Row 2510: app.barge_in (default true). Off = the exact old one-by-one loop.
        app_cfg = cfg.raw.get("app") or {}
        barge_on = strict_bool(app_cfg.get("barge_in"), default=True) if isinstance(app_cfg, dict) else True
        pipe = cls(
            wake=build_wake(cfg),
            vad=build_vad(cfg),
            stt=build_stt(cfg),
            llm=llm,
            llm_router=router,
            tts=build_tts(cfg, logger=logger),
            system_prompt=profile.get("system_prompt", ""),
            llm_profile_name=profile["_name"],
            memory=memory,
            tool_registry=tool_registry,
            max_tool_iterations=tools_cfg.get("max_iterations", 5),
            turn_deadline_s=turn_deadline_s,
            logger=logger,
            pronunciation=PronunciationTable.from_config(cfg.raw),
            echo_guard=EchoGuard.from_config(cfg.raw),
            stream_playback=bool(stream_cfg.get("enabled", True)),
            segmenter_cfg=stream_cfg,
            reminder_poller=reminder_poller,
            trim_silence_ms=_trim_ms(voice_cfg.get("trim_silence")),
            fast_path=FastPath.from_config(
                cfg.raw, controller=controller if controller is not None else DesktopController()
            ),
            app_notes=app_notes,
            barge_in=barge_on,
            barge_in_vad=True,
        )
        from .ack_cache import build_ack_cache, live_key_parts

        # the key reads the running TTS stage each time: a voice changed at runtime never plays the old ack
        pipe.acks = build_ack_cache(cfg.raw, pipe._synth, key_parts=lambda: live_key_parts(cfg.raw, pipe.tts))
        ks = pipe._killswitch()
        if ks is not None:  # Esc twice / the Stop button cancel the running turn
            ks.register_action("cancel_turn", pipe.cancel_turn)
        # Lane C2: automatic fact extraction. A no-op unless memory.auto_facts is true.
        pipe.fact_extractor = build_fact_extractor(cfg.raw, memory, llm, profile)
        if memory is not None:  # typed turns (memory.remember_turn) learn under the same rules (M4)
            memory.fact_extractor = pipe.fact_extractor
        heard_cfg = heard.settings_from(cfg.raw)
        pipe.heard = heard.HeardStore(max_entries=heard_cfg.max_entries, enabled=heard_cfg.history)
        # Row 2510: arm barge-in. The capture thread starts only when the UI binds
        # its player (bind_player), so from_config stays device-free in tests/CLI.
        if pipe.barge_in:
            pipe.attach_barge_in(source=_mic_barge_blocks, auto_turn=True)
        return pipe

    def run_file(self, input_wav: str | Path, output_wav: str | Path) -> RunResult:
        """File-input mode: fixed wav in, spoken reply wav out. Fully testable."""
        self._begin_utterance()  # numbered at the start of the utterance, before capture and STT
        try:
            clip = self.wake.capture_utterance(source=str(input_wav), mode="file")
            return self._run(clip, output_wav)
        finally:
            self._end_utterance()

    def run_mic(self, output_wav: str | Path) -> RunResult:
        """Mic mode: record N seconds from the mic, then STT -> LLM -> TTS.

        Capture is injectable: build the wake stage with a `capture_fn`
        (see stages/wake.py) to avoid live hardware in tests.
        """
        self._begin_utterance()
        try:
            clip = self.wake.capture_utterance(mode="mic")
            return self.run_clip(clip, output_wav)
        finally:
            self._end_utterance()

    def run_clip(
        self,
        clip,
        output_wav: str | Path,
        *,
        require_wake: bool = False,
        transcript: str | None = None,
        chunk_sink=None,
        text_sink=None,
        quiet: bool = False,
    ) -> RunResult:
        """Run an already-captured clip through VAD -> STT -> LLM -> TTS.

        require_wake: push-to-talk-gated name mode. Transcribes once (or uses
        `transcript`) and requires the name/alternate phrase before any LLM
        call; a miss raises WakeGateError with a plain-language hint.
        transcript: skip the STT pass when the caller already has it (the
        gated path does one transcription, not two).
        quiet: row 2598 - a capture with no speech, an empty or too-short
        transcript returns a quiet RunResult instead of raising, so an
        automated (hands-free/wake) turn is not an error.
        """
        self._begin_utterance()
        try:
            if transcript:  # the caller's STT pass (early or gated): _run_turn will not see one
                self._remember_heard(transcript, clip)
            if require_wake:
                check = getattr(self.wake, "check_transcript", None)
                if check is None:
                    raise PipelineError(
                        "require_wake=True but this wake stage has no name check"
                    )
                text = transcript
                if text is None:
                    try:
                        text = self._transcribe_clip(clip)
                    except PipelineError:  # no speech at all
                        if not quiet:
                            raise
                        return self._quiet_result("no_speech", clip, output_wav)
                    self._remember_heard(text, clip)  # before the name check: a misheard name shows here
                if quiet and len(text.strip()) < 2:
                    return self._quiet_result("empty_transcript", clip, output_wav, text)
                check(text)
                return self._run(clip, output_wav, transcript_text=text,
                                 chunk_sink=chunk_sink, text_sink=text_sink,
                                 quiet=quiet)
            return self._run(clip, output_wav, transcript_text=transcript or None,
                             chunk_sink=chunk_sink, text_sink=text_sink, quiet=quiet)
        finally:
            self._end_utterance()

    def transcribe_clip(self, clip) -> str:
        """VAD + STT of one clip, text only (what `mic.EarlyStt` runs inside the end-of-speech pause)."""
        return self._transcribe_clip(clip)

    #: how long the normal STT waits for a running early snapshot before it goes on without the lock
    STT_LOCK_WAIT_S = 30.0

    @contextlib.contextmanager
    def _stt_guard(self):
        """Hold `stt_lock` around one STT call (re-entrant). A lock that never frees is not waited on forever."""
        got = self.stt_lock.acquire(timeout=max(0.0, float(self.STT_LOCK_WAIT_S)))
        if not got:
            self._log("stt lock still busy; transcribing without it")
        try:
            yield
        finally:
            if got:
                self.stt_lock.release()

    def _stt_transcribe(self, speech_clip):
        with self._stt_guard():
            self._last_stt = self.stt.transcribe(speech_clip)
            return self._last_stt

    def _remember_heard(self, text: str, clip) -> None:
        """Keep the raw transcript for "What I heard". Never breaks a turn."""
        if self.heard is None:
            return
        last = self._last_stt
        same = last is not None and last.text == text
        try:
            self.heard.record(
                text,
                language=getattr(last, "language", None) if same else None,
                confidence=getattr(last, "confidence", None) if same else None,
                engine=getattr(self.stt, "name", ""),
                duration_s=getattr(clip, "duration_s", None),
            )
        except Exception as exc:  # noqa: BLE001 - a log is never worth a turn
            self._log(f"heard: not recorded ({type(exc).__name__}: {exc})")

    def _transcribe_clip(self, clip) -> str:
        """VAD + STT one clip and return the text (no LLM/TTS side effects)."""
        segments = self.vad.detect(clip)
        if not segments:
            raise PipelineError("VAD found no speech in the capture")
        speech = np.concatenate([s.samples for s in segments])
        from .stages.base import AudioClip

        speech_clip = AudioClip(samples=speech, sample_rate=clip.sample_rate, source="vad")
        return self._stt_transcribe(speech_clip).text

    def _run(
        self,
        clip,
        output_wav: str | Path,
        transcript_text: str | None = None,
        chunk_sink=None,
        text_sink=None,
        quiet: bool = False,
    ) -> RunResult:
        seq = self._begin_utterance()  # a no-op when run_file/run_mic/run_clip already numbered it
        # Row 2510: an auto barge-in turn reuses this turn's output path and sinks.
        self._last_turn = (Path(output_wav), chunk_sink or self.chunk_sink,
                           text_sink or self.text_sink)
        try:
            return self._run_turn(clip, output_wav, transcript_text, chunk_sink, text_sink,
                                 seq, quiet=quiet)
        finally:
            self._tl.cancelled = None
            self._end_utterance()
            # An errored or stopped turn must still close the player's turn, or it stays
            # "playing" and the echo guard keeps the mic muted.
            self._end_player_turn(chunk_sink or self.chunk_sink)

    def _end_player_turn(self, sink) -> None:
        hook = getattr(self, "turn_end", None)
        if hook is None:
            owner = getattr(sink, "__self__", None)  # bound AudioPlayer.enqueue and friends
            hook = getattr(owner, "end_turn", None)
        if callable(hook):
            try:
                hook()
            except Exception as exc:  # noqa: BLE001 - never mask the turn's own result or error
                self._log(f"end_turn failed: {type(exc).__name__}: {exc}")

    def _run_turn(
        self,
        clip,
        output_wav: str | Path,
        transcript_text: str | None = None,
        chunk_sink=None,
        text_sink=None,
        seq: int | None = None,
        quiet: bool = False,
    ) -> RunResult:
        from .tools import run_tool_loop

        # Row 2598: probe the active LLM (cheap, cached) and fall back for this
        # turn when the primary is offline.
        self._turn_llm()

        sink = chunk_sink or self.chunk_sink
        text_sink = text_sink or self.text_sink
        started = time.perf_counter()
        deadline = started + self.turn_deadline_s
        timings: dict[str, float] = {}

        my_seq = seq if seq is not None else self._begin_utterance()
        ks = self._killswitch()
        kill_gen = ks.generation if ks is not None else 0

        def cancelled() -> bool:
            return self._cancel_before > my_seq or (ks is not None and ks.cancelled_since(kill_gen))

        self._tl.cancelled = cancelled

        def guard(stage: str) -> None:
            self._raise_if_cancelled(stage)
            elapsed = time.perf_counter() - started
            if elapsed >= self.turn_deadline_s:
                raise PipelineError(
                    f"turn exceeded {self.turn_deadline_s:.0f}s in stage {stage} "
                    f"({elapsed:.1f}s elapsed)"
                )

        def timed(stage: str, fn):
            """Run one stage, time it, and log it (voice.log + app.log)."""
            guard(stage)
            t0 = time.perf_counter()
            result = fn()
            timings[stage] = time.perf_counter() - t0
            self._log(
                f"stage {stage} {timings[stage]:.2f}s "
                f"(turn {time.perf_counter() - started:.2f}s)"
            )
            return result

        segments = timed("vad", lambda: self.vad.detect(clip))
        if not segments:
            if quiet:
                # Silence is not an error (row 2598): an automated turn that
                # heard nothing stays quiet, one debug line, no bubble.
                return self._quiet_result("no_speech", clip, output_wav, transcript_text or "")
            raise PipelineError("VAD found no speech in the capture")
        speech = np.concatenate([s.samples for s in segments])
        from .stages.base import AudioClip

        speech_clip = AudioClip(samples=speech, sample_rate=clip.sample_rate, source="vad")

        if transcript_text is None:
            transcript = timed("stt", lambda: self._stt_transcribe(speech_clip))
            self._remember_heard(transcript.text, speech_clip)
        else:
            # Gated path: the caller already transcribed (once) and the wake
            # check passed; reuse that text instead of transcribing again.
            from .stages.base import Transcript

            transcript = Transcript(
                text=transcript_text, language=None, duration_s=speech_clip.duration_s
            )
        if not transcript.text.strip():
            if quiet:
                return self._quiet_result("empty_transcript", clip, output_wav,
                                         transcript.text, transcript.language)
            raise PipelineError("STT produced an empty transcript")
        # Near-silence can transcribe into one or two characters of garbage
        # (measured: 5 s of quiet audio -> "यह लो"). Asking the model about that
        # wastes a turn and can break the next stage, so stop here.
        if len(transcript.text.strip()) < 2:
            if quiet:
                return self._quiet_result("too_short", clip, output_wav,
                                         transcript.text, transcript.language)
            raise PipelineError("transcript too short; nothing audible")

        # Hands-free echo guard: a transcript that is our own last reply (the mic
        # heard the speakers) is not a question. Refuse it before the LLM.
        if self.echo_guard is not None and self.echo_guard.is_echo_text(transcript.text):
            raise EchoDetected("heard our own reply; ignored")

        # Row 2384: voice stop word and instant commands, answered without the LLM.
        fast = self.fast_path
        if fast is not None:
            # J-32: a known misheard stop word ("Bus." for "bas") counts only while
            # something is playing or a turn is running, and the same flag decides
            # whether a recognised stop word cancels anything.
            stoppable = self._older_turn_running(my_seq) or self._playback_active(sink)
            if self._fast_is_stop(fast, transcript.text, active=stoppable):
                if stoppable:
                    # only turns that started BEFORE this utterance are cancelled (row 23)
                    self._cancel_older_than(my_seq)
                    self._stop_playback(sink)
                    self._log("stop word heard; playback stopped")
                    raise StopRequested("stop word heard; nothing to say")
                # nothing is running or playing: a stray "quiet" / "chup" is not a command (row 6)
                self._log("stop word ignored; nothing is playing or running")
                raise StopRequested("stop word heard; nothing to stop")
            hit = timed("fast_path", lambda: self._fast_handle(fast, transcript, cancelled))
            if hit is not None:
                return self._fast_result(hit, transcript, output_wav, sink, text_sink, deadline, started)

        # Session-start memory injection (phase 2, criterion 1): the memory
        # files ride in the system prompt, right after the base prompt.
        system_prompt = self.system_prompt
        # The model never calls current_datetime on its own ("I have no access to time"),
        # so today's local date and time ride in the prompt on every turn.
        system_prompt = with_turn_context(system_prompt, self.tool_registry is not None)
        if self.memory is not None:
            block = self.memory.prompt_block()
            if block:
                system_prompt = f"{system_prompt}\n\n{block}" if system_prompt else block
        # P3-08: a per-app/per-connector note rides here only when this turn
        # targets that app or connector. It is data: no confirmation changes.
        note_block = self._app_note_block(transcript.text)
        if note_block:
            system_prompt = f"{system_prompt}\n\n{note_block}" if system_prompt else note_block

        messages = []
        if system_prompt:
            messages.append(ChatMessage(role="system", content=system_prompt))
        messages.append(ChatMessage(role="user", content=transcript.text))

        # Prefetch the TTS and STT models while the LLM thinks. The one-time
        # Kokoro load (~6.5 s typical, 21 s loaded) and Maya's first-generation
        # compile (~20 s on MPS) overlap with inference instead of adding to
        # the stage. Idempotent and lock-guarded; failures back off (R33).
        self._ensure_warm("tts", self.tts)
        self._ensure_warm("stt", self.stt)

        # Tool loop (phase 2, criterion 4): LLM -> tool_calls -> execute ->
        # append results -> LLM again, capped at max_tool_iterations. With
        # no registry the loop is a single plain call (phase 1 behavior).
        # QA GAP-1: on the tool-free path we stream the LLM tokens and
        # synthesize TTS sentence-by-sentence so the first audio starts
        # before the full reply exists; the wav concatenates all chunks.
        # The tool-loop path keeps the buffered complete() call: tool
        # calls need the full structured reply, so streaming can't start.
        tool_iterations = 0
        first_audio_s: float | None = None
        reply_text = ""
        if self.tool_registry is not None:
            registry = _CancelAwareRegistry(self.tool_registry, self._raise_if_cancelled)

            loop_kwargs = {}
            if "deadline" in inspect.signature(run_tool_loop).parameters:
                # run_tool_loop's deadline is an absolute time.monotonic() instant.
                loop_kwargs["deadline"] = time.monotonic() + max(
                    0.0, deadline - time.perf_counter()
                )

            def tool_llm():
                nonlocal tool_iterations
                reply, tool_iterations = run_tool_loop(
                    self.llm,
                    registry,
                    messages,
                    max_iterations=self.max_tool_iterations,
                    **loop_kwargs,
                )
                return reply

            stop_ack = self._arm_ack(transcript.text, sink, cancelled)
            try:
                reply = timed("llm", tool_llm)
            finally:
                if stop_ack is not None:
                    stop_ack()
            reply_text = public_reply_text(reply.text)
            if not reply_text.strip():
                raise PipelineError("LLM produced an empty reply")
            # TTS is synthesized only on the FINAL text (ADR Decision 3).
            audio, first_chunk_s = timed(
                "tts",
                lambda: self._speak_text(reply_text, sink, text_sink, deadline, started),
            )
            if first_chunk_s is not None:
                first_audio_s = first_chunk_s
        elif hasattr(self.llm, "stream"):
            reply_text, audio, first_audio_s = timed(
                "llm+tts",
                lambda: self._stream_answer(
                    self.llm.stream, messages, deadline, sink, text_sink
                ),
            )
        else:
            def complete_answer():
                reply = self.llm.complete(messages)
                text = public_reply_text(reply.text)
                if not text.strip():
                    raise PipelineError("LLM produced an empty reply")
                # TTS is synthesized only on the FINAL text (ADR Decision 3).
                clip_out, first_chunk = self._speak_text(
                    text, sink, text_sink, deadline, started
                )
                return text, clip_out, first_chunk

            reply_text, audio, first_chunk_s = timed("llm+tts", complete_answer)
            if first_chunk_s is not None:
                first_audio_s = first_chunk_s

        if first_audio_s is None:
            # Buffered path (tool loop or a client without stream()): the
            # audio only exists after the whole reply has been synthesized,
            # so first audio == total. Measure and log it anyway so the
            # TTFA/TTFT gap is visible in the log instead of being None.
            first_audio_s = time.perf_counter() - started
            self._log(
                f"first_audio {first_audio_s:.2f}s "
                "(buffered: full reply synthesized before playback)"
            )
        out = write_wav(output_wav, audio)
        if self.echo_guard is not None:
            self.echo_guard.note_reply(reply_text, spoken=self._spoken_form(reply_text))
        link = getattr(getattr(self, "memory", None), "link_source", None)
        if link is not None:  # a fact saved in this turn came from this sentence
            with contextlib.suppress(Exception):
                link(transcript.text)
        extractor = self.fact_extractor
        if extractor is not None:
            # Lane C2: background, never blocks or fails the turn; no-op when off.
            with contextlib.suppress(Exception):
                extractor.extract_async(transcript.text, reply_text)
        self._log(
            f"total {time.perf_counter() - started:.2f}s "
            f"({', '.join(f'{name} {seconds:.2f}s' for name, seconds in timings.items())})"
        )
        return RunResult(
            transcript_text=transcript.text,
            reply_text=reply_text,
            llm_profile=self.llm_profile_name,
            output_path=out,
            transcript_language=transcript.language,
            tool_iterations=tool_iterations,
            first_audio_s=first_audio_s,
        )

    def _fast_is_stop(self, fast, text: str, active: bool = False) -> bool:
        try:
            return bool(fast.is_stop(text, active=active))
        except Exception as exc:  # noqa: BLE001 - a broken phrase table means "not a stop word"
            self._log(f"fast_path is_stop failed: {type(exc).__name__}; treated as not a stop word")
            return False

    def _fast_handle(self, fast, transcript, cancelled):
        """`fast.handle` that can never fail the turn: any error means "not handled" and the LLM answers."""
        from .fast_path import FastCancelled

        try:
            return fast.handle(
                transcript.text,
                duration_s=getattr(transcript, "duration_s", None),
                confidence=getattr(transcript, "confidence", None),
                cancelled=cancelled,
            )
        except FastCancelled as exc:  # Esc twice / Stop while the confirm dialog was open
            raise TurnCancelled(str(exc)) from None
        except Exception as exc:  # noqa: BLE001
            self._log(f"fast_path failed: {type(exc).__name__}; falling back to the LLM")
            return None

    def _arm_ack(self, text: str, sink, cancelled):
        """Start the "heard you" timer for a tool turn. Returns a `stop()` callable, or None (no ack)."""
        acks = self.acks
        if acks is None or sink is None or not self.stream_playback or not acks.enabled:
            return None
        from .lang_route import detect_script, is_romanized_hindi

        lang = "hi" if detect_script(text) in ("devanagari", "mixed") or is_romanized_hindi(text) else "en"
        acks.warm_async()  # lazy render in the background (a no-op once the clips exist)
        lock = threading.Lock()
        done = [False]

        def fire() -> None:
            with lock:  # the reply cannot start before this finishes: ack, then answer
                if done[0] or cancelled():
                    return
                guard = self.echo_guard
                if guard is not None and guard.active:
                    return
                clip = acks.get(lang)
                if clip is None:
                    return
                try:
                    sink(clip)  # same sink as the reply: the player, echo guard and Stop all apply
                except Exception as exc:  # noqa: BLE001 - an ack is never worth failing a turn
                    self._log(f"ack sink failed: {type(exc).__name__}: {exc}")

        timer = threading.Timer(acks.delay_s, fire)
        timer.daemon = True
        timer.start()

        def stop() -> None:
            with lock:
                done[0] = True
            timer.cancel()

        return stop

    def _fast_result(self, hit, transcript, output_wav, sink, text_sink, deadline, started) -> RunResult:
        """Speak a fast-path answer (no LLM): same sink, wav and echo-guard bookkeeping as a normal reply."""
        self._ensure_warm("tts", self.tts)
        audio, first_s = self._speak_text(hit.reply, sink, text_sink, deadline, started)
        first_audio_s = first_s if first_s is not None else time.perf_counter() - started
        out = write_wav(output_wav, audio)
        if self.echo_guard is not None:
            self.echo_guard.note_reply(hit.reply, spoken=self._spoken_form(hit.reply))
        self._log(f"fast_path {hit.intent} answered without the LLM (turn {time.perf_counter() - started:.2f}s)")
        return RunResult(
            transcript_text=transcript.text,
            reply_text=hit.reply,
            llm_profile="fast_path",
            output_path=out,
            transcript_language=transcript.language,
            tool_iterations=0,
            first_audio_s=first_audio_s,
        )

    def _stream_answer(
        self, stream_fn, messages: list[ChatMessage], deadline: float,
        sink=None, text_sink=None,
    ) -> tuple[str, AudioClip, float | None]:
        """QA GAP-1: consume the LLM token stream, split it into sentences
        (abbreviation-safe, a tail without final punctuation is still spoken),
        synthesize each one the moment it completes, hand it to the sink
        (player) and concatenate the clips into the single wav file mode
        writes. Returns (full text, audio, seconds to first synthesized
        chunk). Raises PipelineError on an empty/whitespace-only reply (same
        semantics as the buffered complete() path), or when the turn deadline
        passes (checked between tokens and after each TTS chunk; a silent
        stream is cut short by the clamped socket timeout)."""
        t0 = time.perf_counter()
        pieces: list[str] = []
        clips: list[AudioClip] = []
        first_audio_s: float | None = None
        tts_s = 0.0
        stopped = False
        use_sink = sink if self.stream_playback else None
        segmenter = self._segmenter()
        # Reasoning filter: reasoning fields are never streamed by the LLM
        # stage, and tagged/inline reasoning here is dropped before it can
        # reach the transcript or the synthesizer.
        filt = ReasoningFilter()

        def check(stage: str) -> None:
            self._raise_if_cancelled(stage)
            if time.perf_counter() >= deadline:
                raise PipelineError(
                    f"turn exceeded {self.turn_deadline_s:.0f}s in stage {stage}"
                )

        def speak(chunks: list[str]) -> None:
            nonlocal first_audio_s, tts_s, stopped
            for chunk in chunks:
                if stopped:
                    return
                chunk = chunk.strip()
                if not chunk or _is_reasoning_preamble(chunk):
                    continue  # leading reasoning chunk: never spoken
                check("llm+tts")
                t1 = time.perf_counter()
                clip = self._synth(chunk)
                tts_s += time.perf_counter() - t1
                clips.append(clip)
                if first_audio_s is None:
                    first_audio_s = time.perf_counter() - t0
                if not self._emit(chunk, clip, use_sink, text_sink):
                    stopped = True  # the user stopped playback: no more synthesis

        deltas = stream_fn(messages)
        repeat_guard = _StreamRepeatGuard()
        try:
            for delta in deltas:
                check("llm")
                if not repeat_guard.accept(delta):
                    # C-FF-14: the server re-delivered the previous chunk; it
                    # must not be appended again or enqueued a second time.
                    continue
                clean = filt.feed(delta)
                if not clean:
                    continue  # pure reasoning delta: never reaches text or TTS
                pieces.append(clean)
                speak(segmenter.feed(clean))
                if stopped:
                    break  # the user pressed Stop: do not keep pulling tokens nobody will hear
        finally:
            close = getattr(deltas, "close", None)
            if callable(close):
                with contextlib.suppress(Exception):
                    close()

        if repeat_guard.dropped:
            self._log(
                f"stream repeat guard dropped {repeat_guard.dropped} re-delivered chunk(s)"
            )

        tail = filt.finish()
        if tail:
            pieces.append(tail)
            speak(segmenter.feed(tail))
        speak(segmenter.flush())

        reply_text = public_reply_text("".join(pieces))
        if not reply_text.strip():
            raise PipelineError("LLM produced an empty reply")
        if reply_text != "".join(pieces):
            # A preamble arrived without a sentence boundary before the
            # answer (cannot be split reliably): drop it from the transcript.
            pieces = [reply_text]

        if not clips:
            raise PipelineError("LLM produced an empty reply")

        samples = np.concatenate([c.samples for c in clips])
        audio = AudioClip(
            samples=samples, sample_rate=clips[0].sample_rate, source="stream"
        )
        self._log(
            f"llm+tts {time.perf_counter() - t0:.2f}s "
            f"(ttft {first_audio_s:.2f}s, {len(clips)} tts chunks, {tts_s:.2f}s tts)"
        )
        return "".join(pieces), audio, first_audio_s
