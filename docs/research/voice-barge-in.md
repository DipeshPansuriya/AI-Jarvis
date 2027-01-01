# Voice barge-in for the local loop (row 2510)

- **Date:** 2026-12-19 (IST)
- **Author:** Arjun (AI Agent Team), for Dipesh
- **Status:** implemented behind `app.barge_in` (default `true`) on `chat/13`;
  tests only, not yet measured on device.
- **Question:** can the local Whisper + Kokoro loop be interrupted while Jarvis
  is speaking, and what would true simultaneous overlap take?

---

## 1. What was built (half-duplex barge-in)

The old loop is strictly one-by-one: the mic is closed while the reply plays,
so the user can only wait (or press the mic button). Row 2510 keeps a
**VAD-only capture** running while the player speaks and turns "user talks
over Jarvis" into: stop playback → cancel the turn → capture the fresh
utterance → start a new turn from it.

| Piece | Where | What it does |
| --- | --- | --- |
| `app.barge_in` | `config/jarvis.yaml` | `true` (default) arms it; `false` = the exact old one-by-one loop. Validated as a bool in `config._validate_app`. |
| `BargeInMonitor` | `src/jarvis/echo_guard.py` | Turn-level state machine on 32 ms VAD frames: `ignore` / `trigger` / `utterance_ready`. Injected clock, no device, no thread. |
| Capture thread | `VoicePipeline._barge_loop` | Starts when `bind_player` sees a player and `from_config` armed a source. Opens a short-lived input stream only while `player.is_playing`; closes it when the reply ends. Uses `mic.default_frame_vad` (Silero, energy-gate fallback) lazily. |
| Trigger | `VoicePipeline._on_barge_trigger` | `player.stop()` (next ~20 ms block is silence), then `cancel_turn()` so TTS/LLM checks raise `TurnCancelled`. Exactly once per reply. |
| Next turn | `VoicePipeline._on_barge_utterance` | Hands the captured clip to `on_barge_in(clip)` when set; otherwise `barge_in_auto_turn` runs it through the last turn's output path with the player's `enqueue` (not the stopped turn's generation-carrying sink). |
| Echo gate | `BargeInMonitor` + `EchoGuard.speaking_since` | The first 150 ms of each reply measures the peak our own output reaches at the mic (median = `echo_ref`). After that a frame must be `1.8 × echo_ref + 0.05` and at least `barge_in_peak` (0.3). Our own leak is never the trigger. |
| Player level | `AudioPlayer.output_level` | Peak of the most recent output block (0 when idle): the echo reference is inspectable in logs/tests. |

Bounds, all constructor-injectable (`barge_in_cfg` / `BargeInMonitor` args) and
fake-clock tested:

| Bound | Default | Effect |
| --- | --- | --- |
| arm window | 150 ms | nothing interrupts the first 150 ms of playback |
| minimum speech | 200 ms | shorter blips (cough, door) never trigger |
| debounce | 300 ms | two triggers closer than this are one event |
| max per turn | 1 | one interruption per reply |
| trailing silence | 600 ms | closes the fresh utterance (kept: 250 ms tail) |
| max utterance | 15 s | hard cap on the captured clip |

The old hands-free re-arm is untouched: `EchoGuard.end_speaking()` still opens
the 0.8 s tail, and `remaining_tail_s()` still makes the UI's countdown wait.
With `app.barge_in: false`, no monitor is created, no capture thread starts,
and `feed_barge_in` returns `"off"`.

### Test evidence

`pytest tests/test_pipeline*.py tests/test_echo_guard*.py tests/test_audio*.py -q`
— 179 passed. New files:

- `tests/test_echo_guard_barge_in.py` — trigger after 200 ms, blip ignored,
  no interrupt in the arm window, echo never triggers, one per turn, debounce,
  captured utterance, VAD-probability gate, guard disabled.
- `tests/test_pipeline_barge_in.py` — speech stops the fake player once and
  cancels the turn, handler receives the clip, blip/echo do nothing, flag off
  keeps the old 1-2-3 sentence order and the old `accept_frame` behaviour,
  hands-free tail intact, config default/validation/from_config.
- `tests/test_audio_barge_in.py` — `output_level`, instant stop silences the
  next block, monitor + real `AudioPlayer` (NullBackend) handoff.

No test opens a mic or speaker; no real audio is played.

---

## 2. Why this is half-duplex, at best

The local stack is turn-based by construction:

- **faster-whisper 1.2.1** transcribes a *complete* clip (`transcribe(clip)`).
  There is no wired streaming decoder, no partial hypotheses, no shared
  80 ms audio timeline with playback.
- **Kokoro 0.9.4** synthesizes whole sentences (`synthesize(text)` → 24 kHz
  clip). There is no incremental audio head and no model state that knows
  what the user is saying while it speaks.
- **sounddevice 0.5.6** is used as one input stream or one output stream;
  capture is closed while the reply plays. Barge-in opens its own short
  input stream, but it is still "listen while the other side is silent
  except for our own echo".
- **No acoustic echo cancellation (AEC)** is installed. The echo gate is a
  measured-level heuristic, not adaptive cancellation.

So the implementation can **stop and restart** a turn quickly, but the user
and Jarvis cannot be *heard at the same time*: there is no model consuming
mic audio and producing its own audio on the same frame clock. That is the
definition of full duplex, and it is a different architecture, not a flag.

Practical limits to expect:

- Detection latency is ~200 ms of sustained speech plus one 32 ms frame;
  silence follows within one audio block after `player.stop()`.
- Very loud speakers + a soft voice can make the echo gate refuse a barge-in
  (the reply is genuinely louder at the mic than the user). Headphones are
  the reliable configuration; the config comment says so.
- If the user starts talking inside the first 150 ms, their voice is part of
  the echo reference; the gate can then be too high. Starting after the reply
  begins (the normal case) avoids it.
- One interruption per reply is deliberate: it bounds the stop/cancel storm
  and keeps the hands-free state machine predictable.

---

## 3. What true overlap needs

A full-duplex model consumes user audio and emits model audio **every frame**
(e.g. 80–133 ms), with the user's audio and its own audio in the same model
state. Options:

### Local

| Option | What it is | Why it is not usable here today |
| --- | --- | --- |
| **Haru-4B** (higurashi.ai, Apache-2.0) | Local full-duplex speech-to-speech, 7.5 Hz frames, 24 kHz; measured 51–55 ms/frame 8-bit on this M6, 7.1–7.4 GB peak, Splash must be unloaded | Not installed in the app runtime: no `mlx`/`haru_mlx`, no weights (the HF cache entry is empty), the spike venv is gone. It is a **base conversational model**, not an assistant: no reliable facts, no tool calling, no instruction following. The pilot (`app.haru.enabled`, off by default) is a separate helper process. See `docs/research/haru-4b-spike.md`. |
| **Moshi** (Kyutai) | Local full-duplex speech-to-speech | Not installed, no weights, different runtime; same assistant-quality caveat. |
| **AEC + VAD + the current turns** | Cancel the speaker echo, then run the existing half-duplex loop with aggressive endpointing | Still not simultaneous model output; AEC is a new native dependency (e.g. WebRTC AEC) and tuning. Improves barge-in reliability, not duplex. |

### Cloud realtime

| Option | What it gives | What it costs |
| --- | --- | --- |
| **Gemini Live API** | Streaming audio in/out over a WebSocket session, server-side VAD and interruption events | API key, network egress, per-minute billing, audio leaves the machine; a new declared dependency/wiring; Dipesh's approval. |
| **OpenAI Realtime API** | Same shape (audio deltas, server VAD, `response.cancel`) | Same: key, egress, billing, approval. |

Neither is wired: there is no realtime session code, no key, no egress
allowlist, no cost cap. The SDKs happen to be present in this runtime
(`openai 3.69.1`, `google-genai 2.34.0`, `websockets 15.0.1`) but they are
**not declared dependencies** of this project and are not used by the voice
loop.

---

## 4. What is installed in this runtime

Measured in the app venv (`~/AI-OS/app/.venv`, Python 3.12), 2026-12-19:

| Package | Version | Used for | Full duplex? |
| --- | --- | --- | --- |
| `faster-whisper` | 1.2.1 | STT of a complete VAD clip | no (batch) |
| `kokoro` | 0.9.4 | TTS, 24 kHz sentences | no (batch per sentence) |
| `silero-vad` | 6.3 | 32 ms frame speech probability (barge-in + endpointing) | gate only |
| `sounddevice` | 0.5.6 | input/output streams | transport only |
| `torch` | 2.15.0 | Silero/Kokoro runtime | — |
| `numpy` / `scipy` | 2.5.5 / 1.18.1 | DSP, resampling | — |
| `openai` | 3.69.1 | present, unused by the loop | would need Realtime + key + egress |
| `google-genai` | 2.34.0 | present, unused by the loop | would need Live + key + egress |
| `websockets` | 15.0.1 | present, unused by the loop | transport only |
| `mlx` / `haru_mlx` | absent | local full-duplex runtime | would need install + weights |

Also absent: Haru-4B weights (`~/.cache/huggingface/hub/models--higurashi-ai--Haru-4B`
is an empty cache entry), the spike venv, and any AEC library.

---

## 5. Why the local path cannot do true duplex without a new dependency

True overlap needs a model whose forward pass consumes the user's frame and
emits Jarvis's frame on the same clock. Whisper and Kokoro expose no such
interface: they are separate batch components with different sample rates and
no shared state. Adding full duplex therefore means adding a **speech-to-speech
model runtime** (MLX + Haru or equivalent, or an AEC stack + a streaming
model), plus model weights (multi-GB) and a real-time budget. That is a new
dependency and a new architecture, not a change to this loop — per the project
rule ("no installs", OSS-only, Dipesh's approval), it stays out of this row.

**Recommendation:** keep this flag-gated half-duplex barge-in (it removes the
"can't interrupt at all" gap), use headphones for reliable interrupts, and
treat true duplex as a separate decision: either approve a local Haru/Moshi
pilot (weights + MLX in the app runtime) or approve a cloud realtime API
(key + egress + cost cap). The Haru spike says GO only as a controlled 8-bit
pilot with Splash unloaded, and NO-GO as the assistant brain.

---

## 6. Wiring notes / follow-ups

- The desktop voice loop already binds its `AudioPlayer` through
  `VoicePipeline.bind_player`, so `from_config` + `bind_player` is enough to
  start/stop the capture thread; no UI edit is required for the audio path.
- The UI state machine still owns the visual turn. If the UI wants to show the
  barge-in as a normal listening turn, set
  `pipe.on_barge_in = <start-a-turn-with-this-clip>`; otherwise the pipeline's
  `barge_in_auto_turn` path runs the utterance itself (same output wav, the
  player's `enqueue`, the ordinary echo-guard bookkeeping).
- Tuning lives in `VoicePipeline(barge_in_cfg={...})` / `BargeInMonitor` today;
  if Dipesh wants user-facing knobs, add a `voice.barge_in` block next and
  pass it through `from_config` (the constructor already accepts every value).
- On-device check: headphones on, say a sentence over a long reply; `voice.log`
  should show `barge-in: speech over playback stopped it (echo_ref ..., gate ...)`
  exactly once, followed by `barge-in: captured ...` and the new turn's stages.
