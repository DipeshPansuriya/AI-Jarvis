# Haru-4B 8-bit pilot plan — one character, voice only, Splash unloaded

- **Date:** 2026-12-15 (IST)
- **Author:** Arjun (AI Agent Team), for Dipesh
- **Status:** implementation on `feat/haru-pilot` (ledger row 2307). This document is the
  plan + runbook + acceptance contract. Ledger rows are **not** closed by this change
  (Mira owns them).
- **Reference:** `docs/research/haru-4b-spike.md` (2026-12-15, M6/32 GB). The spike's
  numbers below are the baseline this pilot must confirm or refute **live**, not in
  unit tests.

---

## 1. Decision in one paragraph

Build a controlled, opt-in **voice-only** pilot around the community **Haru-4B MLX 8-bit**
conversion (`nano16/Haru-4B-mlx-8bit`, 6.6 GB, Apache-2.0, upstream-equivalent to
`quantize(8)`), in a **separate `harud` helper process** (Python + MLX) that talks to the
Qt app over loopback JSON-lines. The app owns continuous **24 kHz mono capture and
continuous playback**; the helper owns the model and a `DuplexSession`. **Splash is
unloaded for the voice session** (the spike measured coexistence NO-GO) and restored on
every teardown path. The pilot is **off by default** (`app.haru.enabled: false`), has a
clear fallback to the existing pipeline when Haru is unavailable/fails, and explicitly
does **not** replace the assistant/tool layer: Haru-4B is a base model with no tool
calling. Default path: PTT mic tap; the always-on "hey jarvis" wake word can also start a
session (it feeds the wake clip as the first user audio).

Why this is the simplest reliable design:

1. **Separate process** — MLX keeps GPU/Metal state per thread and a Metal crash must not
   take down Qt; the helper also gives a clean "helper died" fallback.
2. **Loopback JSON-lines** — inspectable, testable, no binary framing; 24 kHz/133 ms audio
   is ~17 KB base64 per frame (~130 kB/s), trivial on loopback.
3. **App owns audio devices, helper owns the model** — the spike's live risk is the audio
   clock/device path, so keep the app's capture/playback and add a continuous stream rather
   than an offline wav-to-wav loop.
4. **One model, one session at a time** — MLX sessions are not shared; a second client gets
   `busy`.
5. **Fail closed and fall back** — every expected failure is a typed error with a code;
   the app restores Splash and runs the existing PTT pipeline with a clear message.

---

## 2. What Haru-4B is (and is not) — the constraint that shapes the pilot

From the spike: ~5.27B params (Qwen3.5-4B backbone + VibeVoice codec + MeanFlow audio head),
7.5 Hz duplex frames (3,200 samples @ 24 kHz = 133 ms), base/pretrained model
(not instruction-tuned), EN/ES/PT/FR/DE/ZH/JA/RU/KO, **no tool calling**, unreliable at
facts/instructions, 8-bit is the measured path on this M6 (51–55 ms median/p95 with Splash
off, 7.1–7.4 GB peak, RTF 0.38–0.80; bf16 loaded 11 GB but swapped/timed out; 4-bit
collapses). Formal `render_card` produced **silence**; a plain card produced greetings only.
First audio wall-clock 7–13 s cold (0.13–2.9 s after `start()`); with Splash off, no swap
growth.

Consequences for the pilot:

- Haru is a **character/voice layer**, not an assistant brain. The pilot must not claim tool
  use or factual reliability.
- The **card/prompt is a first-class pilot task** (reproduce formal vs plain, tune, document
  what works). The code passes the configured card through unchanged; it does not tune it.
- **Substantive answers** are an acceptance criterion, not a guarantee. Failure criteria
  include greeting-only/rambling that makes the pilot pointless.

---

## 3. Architecture

```
┌─────────────── Qt app (existing process) ───────────────┐
│ DesktopWindow                                           │
│  • continuous 24 kHz capture (SounddeviceCapture)       │
│  • continuous 24 kHz playback (SounddevicePlayer+queue) │
│  • mic button / wake word -> HaruSession                │
│  • transcript bubble (streamed Haru text), chat history │
│  • barge-in: cut playback, keep feeding audio           │
│  • fallback to existing PTT pipeline + clear message    │
│  • Splash quit/restore, resource guard, logs            │
│        │  loopback TCP 127.0.0.1:47721, JSON-lines      │
└────────┼────────────────────────────────────────────────┘
         │ hello/start/audio(3200 f32 LE)/barge_in/status/stop
┌────────┼──────────────── harud helper process ────────────┐
│ │  one connection, one model, one DuplexSession           │
│ ├─ HaruServer: framing, framing validation, busy guard    │
│ ├─ MlxHaruEngine: 8-bit loader (or official bf16),       │
│ │  DuplexSession.start/feed/step, RSS/MLX peak, close    │
│ └─ logs to ~/.jarvis/haru/harud.log or app stderr        │
└──────────────────────────────────────────────────────────┘
```

### 3.1 Responsibilities

| Component | Owns | Must not |
|---|---|---|
| Qt app (`desktop_qt.py` + `jarvis/haru/*`) | 24 kHz devices, capture/playback timing, UI, transcript, Splash lifecycle, guard, fallback | load/own the MLX model; touch app-side secrets |
| `harud` helper (`jarvis/haru/server.py`, `engine.py`) | model load/prefill, per-frame inference, model RSS/peak, unload | drive Qt/UI, open devices, decide UX |
| `jarvis/haru/session.py` | duplex state machine, input back-pressure, first-audio metrics, error reporting | touch Qt or devices |
| `jarvis/haru/protocol.py` | wire framing, audio codec, error codes | assume a live model |
| `scripts/haru-pilot.sh` | manual start/stop/trial/preflight/doctor/config | install into the app venv, run a model in unit tests |

### 3.2 Why a separate process, and why loopback JSON

- MLX/Metal state is per thread; the spike's harness had to run the model on one thread.
  A helper thread/process gives a single owner and crash isolation: if the helper dies,
  the app sees a closed socket and falls back; Qt never segfaults inside a Metal kernel.
- The helper can run in a **different Python environment** (MLX + `haru_mlx` + the 8-bit
  loader) without installing 7 GB of dependencies or a Metal toolkit into the app runtime.
  `app.haru.python` / `HARU_PYTHON` selects that interpreter; the app's own interpreter is
  the fallback and fails with a clear "install the helper environment" message.
- JSON-lines was chosen over a binary protocol for debuggability and test simplicity. Audio
  is base64 float32 LE; the cost is small on loopback and frames are self-describing.
  The wire limit is 4 MB/line; audio messages are capped at 2 s (the app sends 133 ms).
  One session at a time; a second connection during a session gets `busy`.

### 3.3 Audio path (duplex, overlap)

- **Capture:** `SounddeviceCapture` opens 24 kHz mono float32; if the device does not offer
  24 kHz it opens 48 kHz and resamples in the PortAudio callback
  (`resample_linear`, documented as a device bridge, not a DSP stage). Blocks go to
  `HaruSession.push_audio` (audio thread → lock-protected buffer).
- **Input framing:** `HaruSession.pump` sends whole 3,200-sample frames while the number of
  frames in flight is below `max_outstanding_frames` (default 12 ≈ 1.6 s). If the helper
  stalls, input latency is bounded; if the buffer grows past `max_input_seconds` (10 s), the
  oldest frames are dropped and counted (`dropped_frames`). Dropping a little user audio is
  preferred to unbounded latency/memory. **Duplex means input keeps flowing while the
  assistant speaks** (this was a bug fixed in the session: draining only in LISTENING would
  have stopped user audio during SPEAKING).
- **Playback:** `SounddevicePlayer` owns a persistent `OutputStream` and an
  `AudioQueue`; the PortAudio callback pulls blocks, writes silence on underrun, and counts
  `underruns`. No `afplay`, no per-turn WAV, so the assistant and user can overlap.
- **Barge-in:** the app cuts playback/clears the output queue and sends `barge_in`; the
  session stays LISTENING and keeps feeding user audio. Haru has no abort token, so the
  model's next frame reacts to the new audio; the app-side cut is what the user hears
  immediately. The helper counts barge-ins (`barge_ins`) for telemetry. This is *overlap*,
  not a guaranteed model-level interruption.
- **Turn semantics:** the session stays open after the first PTT/wake until Stop, an error,
  or app shutdown. The model decides when to stop speaking (it is duplex); the app shows
  SPEAKING while audio/text is recent (1.2 s hysteresis) and LISTENING in gaps. There is no
  forced turn-taking and no per-turn STT/TTS on the Haru path.

### 3.4 Helper lifecycle and model loading

- `harud serve` binds the socket **before** loading the model, so the app can show
  "Loading Haru" and the helper loads on the first `start`.
- `start` → `loading` → `ready` (load_ms, RSS, MLX peak, prefill text/audio) → prefill frame
  → per-frame `frame` messages (text, audio, rms/peak, step_ms, RSS/peak, seq/index/done).
- `stop` unloads the model (`MlxHaruEngine.close`, `mx.clear_cache`) and acks `stopped`;
  `shutdown` exits. The helper process may stay alive (model unloaded) for the next start;
  the app kills it on shutdown only if it spawned it.
- Loaders: `eightbit` loads `load_haru_8bit.py` from the model directory (the 6.6 GB
  conversion); `official` uses `haru_mlx.models.load_model(..., quantize)` for bf16. The
  spike: bf16 is not viable under this machine's memory pressure; 8-bit is the pilot path.
- `preflight` loads and closes without audio; `trial` runs a real helper/client/session
  exchange with a WAV user turn offline.

### 3.5 Splash lifecycle (coexistence NO-GO)

Spike data: with Splash loaded, 8-bit runs grew swap (2.72→6.48 GB / 6.23→7.38 GB) and hit
p95 129 ms / max 159–2884 ms against the 133 ms budget. With Splash off: 7.14–7.35 GB peak,
51–55 ms median/p95, no swap growth.

Therefore `app.haru.splash.action: quit` (default when enabled) runs
`osascript -e 'tell application "Splash" to quit'` (with a `pkill -TERM` fallback for the
engine process) before connecting, and `restore()` (`open -a /Applications/Splash.app`,
waits for port 8000) in **every** teardown: user Stop, helper error, resource guard,
start failure/fallback, app shutdown. If restore fails, the app shows
`voice.haru_splash_restore_failed` and logs; text/tools stay unusable until Splash is back,
and the log says what to run. `splash.action: none` is available when Splash is already
unloaded or when the app should not touch it (the pilot script's `stop` can skip restore
via `HARU_SPLASH=none`).

The pilot script does not quit Splash for `trial`/`measure` (offline, no app); the live app
owns the unload/restore. This is intentional: the app is the thing whose latency is being
measured.

### 3.6 Resource guard and failure model

- Helper-side pre-load check: current RSS > `max_process_rss_mb` (default 9000 MB) refuses
  to load (`resource_guard`).
- Per-frame check: the session reads RSS/MLX peak from every frame and fails the session
  if either exceeds the guard (the helper reports both; MLX peak is the trustworthy
  footprint per the spike).
- App logs every ~5 s: state, first_audio_s (from start), first_audio_after_ready_s,
  frames, dropped frames, RSS/peak, last step ms.
- Typed failures → `_haru_fail` → stop audio/helper, restore Splash, append a system bubble
  (`voice.haru_fallback` / `voice.haru_resource`), and for a user tap immediately run the
  standard PTT pipeline (`_begin_listening`). A wake-triggered failure pauses the always-on
  wake loop instead of looping; the user taps to retry/fall back.
- Start failure (helper not listening/auto-start off/load error) never leaves the app stuck
  on "Loading Haru": it falls back within the worker's timeout budget (`timeout_s`,
  default 120 s; the app shows loading and the worker returns the error).

### 3.7 Qt integration and config

`config/jarvis.yaml` → `app.haru` (new, default off):

```yaml
haru:
  enabled: false            # pilot opt-in
  python: ""                # helper interpreter with MLX+haru_mlx; empty =
                           #   HARU_PYTHON, ~/.haru-venv/bin/python, repo .venv, python3
  model_dir: ""             # e.g. ~/.cache/haru/Haru-4B-mlx-8bit
  reference: ""             # 3–180 s mono voice wav (rights required)
  card: ""                  # character card txt (tune; formal render_card was silent)
  host: 127.0.0.1
  port: 47721
  auto_start: true          # app spawns harud if the port is closed
  trigger: ptt              # ptt (mic tap) | wake (always-on "hey jarvis" + clip)
  loader: eightbit          # eightbit (measured) | official (bf16, not viable here)
  quantize: 8
  seed: 0
  speak_first: false
  max_frames: 0             # 0 = library default (60 min)
  haru_mlx_path: ""         # optional haru_mlx checkout
  sample_rate: 24000
  frame_ms: 133.0
  max_process_rss_mb: 9000
  monitor_interval_s: 2.0
  splash:
    action: quit            # quit | none
    relaunch: true
  timeout_s: 120
  log_dir: ""               # empty = ~/.jarvis/haru
```

Behavior:

- **Off:** no helper, no timer work, no capture/playback changes; the existing PTT/wake/
  text/tools pipeline is byte-for-byte the same code path. The shipped config keeps it off;
  tests assert the default.
- **On:** the window creates a 50 ms pump timer and a `HaruSession`. PTT starts/restarts the
  session; the always-on wake loop builds **only the wake stage** (not Whisper/Kokoro/LLM)
  and, on "hey jarvis", starts Haru with the wake clip resampled to 24 kHz as the first
  input, then pauses the loop while the session is open. Stop resumes wake.
- **Transcript:** the first assistant text chunk creates a live assistant bubble; subsequent
  chunks update it (streaming transcript); on stop/finalize the full text is appended to
  `history` and logged. Haru does **not** emit user text (it is not an ASR), so the chat
  shows the assistant transcript; the user audio duration/log is the record of the input.
  This is an explicit limitation, not a missing ASR feature.
- **Fallback:** if the helper is down/misconfigured/load fails/resource guard/crash, the app
  shows a clear message and (for a tap) runs the current pipeline. If Splash was unloaded,
  it is restored first. The standard pipeline's own errors are unchanged.
- **i18n:** new `voice.haru_*` keys exist in `en` and `hi_en` (including the loading hint,
  duplex listening/speaking hints, fallback/resource/splash-restore/audio/config errors,
  stopped, input label). The pilot voice is English (Haru's trained languages); `hi_en` UI
  strings are localized but Haru speech is not Hindi in this pilot.

---

## 4. Pilot steps (runbook)

Everything below is manual/live except the fake-engine tests. No paid calls.

0. **Preflight (one-time).**
   ```bash
   # helper env with MLX + haru_mlx (not the app venv):
   python3 -m venv .haru-venv
   .haru-venv/bin/pip install -e <haru-mlx-repo>   # or pip install haru-speech-mlx
   .haru-venv/bin/pip install huggingface_hub
   export HARU_PYTHON="$PWD/.haru-venv/bin/python"

   ./scripts/haru-pilot.sh fetch                 # 6.6 GB 8-bit conversion (manual, resumable)
   ./scripts/haru-pilot.sh doctor                # model files, deps, port, splash, swap
   ./scripts/haru-pilot.sh preflight             # load only: load_ms/RSS/peak (expect ~3–9 s cold, ~7 GB)
   ```
   Record the preflight numbers in the pilot log. If `preflight` swaps or exceeds the guard,
   stop: this machine/config is not the measured path.

1. **Configure (opt-in).** Paste the `app.haru` block from `scripts/haru-pilot.sh config`
   into `config/jarvis.yaml`, set `enabled: true`, the model/card/reference paths, and
   `splash.action: quit`. Keep a copy/rollback diff. The pilot is off until this is done.
   Provide a voice reference you have rights to (no cloning real people without consent).

2. **Offline trial (helper + protocol + audio, no Qt).**
   ```bash
   ./scripts/haru-pilot.sh trial --model ... --reference ... --card ... \
     --user /path/to/24k-mono-user.wav --out .haru/reply.wav
   ```
   This starts an in-process helper on an ephemeral port, feeds the WAV in 133 ms frames,
   collects text/audio, and prints frames, RTF, p50/p95 step, first audio (from start and
   after ready), RSS/peak, drops. It is **not** device latency; use it to catch wiring/framing
   problems before the live run. `measure` runs a 60 s tail and applies the step/first-audio
   thresholds (offline compute only).

3. **Start the helper / app.**
   ```bash
   ./scripts/haru-pilot.sh serve          # real model, logs to .haru/harud.log
   # or set app.haru.auto_start: true and let the app spawn it (same command/env)
   ```
   Launch the app with Haru enabled. Expect "Loading Haru…"; the helper loads the 8-bit
   model (~3–9 s cold per the spike; ~0.4 s warm) and prefills. First audio may take a few
   seconds; this is the cold-load cost, separate from the post-ready target.

4. **Live scripted turns (5–10).** Use wired mic + wired headphones (Bluetooth adds
   latency/jitter), close heavy apps, keep the machine plugged in/thermally stable, and
   **Splash unloaded** (the app quits it for the session). Script:
   - greet / short answer ("hi, how are you?") — check the reply is substantive, not just
     "How are you?"/"I am so excited!";
   - a question needing a short answer (accept that Haru may be loose; note quality);
   - **overlap/barge-in**: talk over Haru mid-sentence — expect immediate cut, natural
     response, no crash, no stuck state;
   - a pause (5–10 s) then another turn — the session stays open; no re-PTT needed;
   - stop (mic button) — expect idle, Splash restored, helper unloaded;
   - fallback drill: stop the helper (or set a bad port/auto_start false), tap — expect the
     clear message and the standard PTT pipeline; then restart the helper and confirm recovery;
   - resource guard drill (optional): lower `max_process_rss_mb` temporarily and confirm the
     guard trips, Splash restores, and the fallback message appears.
   Measure latency with the app log (every 5 s) and the pilot script; use Activity Monitor /
   `sysctl -n vm.swapusage` before/after a 2-min run. Note the helper log for load/errors.

5. **Evaluate against §5.** Do not call it a pass on offline RTF alone; the live criteria
   include first audio after ready, p95 step, no swap growth, no underruns, substantive
   transcript, and natural overlap. If the formal card still silences, fix/tune the card
   (pilot task 1b) and rerun; do not blame the transport.

6. **Rollback.** Set `app.haru.enabled: false` (or quit the app), `scripts/haru-pilot.sh stop`
   (kills the helper it started, restores Splash), and confirm the standard PTT/wake/text
   path works. The helper process is separate; killing it never kills Qt. Remove the
   `app.haru` block only if you want a clean diff; leaving it disabled is safe.

---

## 5. Acceptance criteria (live pilot)

Baselines from the spike (8-bit, Splash off, M6/32 GB): load 2.9–8.7 s cold / 0.38 s warm;
first audio 7–13 s wall-clock cold (0.13–2.9 s after `start()`); step median 51–55 ms,
p95 54–55 ms (Splash off; 85–129 ms Splash-on); RTF 0.38–0.80; peak 7.1–7.4 GB; no swap
growth (7.40→7.11, 6.94→6.78 GB).

| # | Criterion | Threshold (live) | How measured | Fail |
|---|---|---|---|---|
| 1 | Helper/model load (cold, Splash off) | < 10 s (warn > 10 s) | app "Loading Haru" → ready; helper log `load_ms` | > 15 s or swap growth |
| 2 | Post-ready first audible audio | < 3 s (target < 1 s after ready) | session `first_audio_after_ready_s`; app log | ≥ 3 s twice |
| 3 | Wall-clock first audio after PTT/wake (includes load) | record, no hard gate (expected 7–13 s cold) | `first_audio_s` | not reported |
| 4 | Per-frame step p95 | < 133 ms (target < 60 ms) | helper `step_ms`/trial `step_p95_ms`; app log last step | ≥ 133 ms repeatedly |
| 5 | Loop RTF (compute/input) | < 0.8 (spike 0.38–0.80) | offline trial `rtf`; live frame/input ratio | ≥ 0.8 |
| 6 | Memory: app + helper | < ~14 GB total; helper peak 7.1–7.4 GB target | `rss_mb`/`peak_mb` in frames/log, Activity Monitor | helper > 9 GB (guard) or swap growth > 1 GB in 2 min |
| 7 | Swap/stability | no swap growth > 1 GB in a 2-min run, Splash off | `sysctl -n vm.swapusage` before/after | > 2 GB or repeated underruns |
| 8 | Audio quality/dropouts | no dropouts/underruns for 2 min; speech intelligible | player underruns/log, listening | repeated underruns/unclear speech |
| 9 | Transcript | matches the audio stream; **substantive** replies (not greeting-only/formal silence) | listen + read chat bubble | greeting-only/incomprehensible |
| 10 | Overlap/barge-in | immediate cut; session recovers; no crash/stuck; model reacts | scripted talk-over | no cut, crash, or stuck |
| 11 | Fallback | missing/failing Haru → clear message + standard pipeline; Splash restored before text | kill helper / bad port; tap | stuck on Loading, no message, Splash not restored |
| 12 | Resource guard | configurable guard trips cleanly (optional drill) | lower guard | guard not honored / app crash |
| 13 | Restore | after Stop/error/shutdown, Splash serves on :8000 and text works | `curl localhost:8000/v1/models` or Splash UI | Splash not back / text broken |
| 14 | Existing paths | with Haru off, PTT/wake/text/tools unchanged; PTT intact | regression suite + manual | any existing behavior change |

Failure criteria (stop and revisit): p95 ≥ 133 ms or swap growth > 2 GB, repeated underruns,
incoherent/incomprehensible speech, model refuses/fails to stop, or the formal-card silence
not resolved by tuning. The spike's "first audio 7–13 s cold" is expected; the gate is
post-ready < 3 s and stable stepping.

**Not accepted by offline metrics alone:** the trial's RTF/step are compute/wire numbers;
device clock, Bluetooth, callback jitter and memory pressure are live-only. The pilot must
run the live scripted turns before any verdict.

---

## 6. Explicitly out of scope (this pilot)

- **Tools / tool loop / agent actions** from voice: Haru-4B is a base model with no tool
  calling. No email/calendar/browser/file actions from the voice pilot. Text/tools keep
  using Splash/the existing agent path.
- **Replacing the assistant/LLM layer** or claiming Haru follows instructions/facts.
- **Text chat replacement**: text remains the existing pipeline; Haru is voice-only.
- **bf16 on this M6** (NO-GO in the spike: loaded 11 GB, swapped/timed out) and **4-bit**
  (collapses). `loader: official` exists for a better-connected/larger-memory machine, not
  for this pilot's acceptance.
- **Fine-tuning / character training / voice cloning** of real people; license/voice-rights
  work. The pilot uses one reference clip with rights and a tuned card.
- **Streaming wake-word detection on the 24 kHz duplex stream** as a primary mode: the
  pilot reuses the existing always-on wake stage and feeds the wake clip as the first input
  (`trigger: wake`). A true always-on streaming tap/16 kHz pipeline is a follow-up.
- **Model-level barge-in abort**: Haru has no abort token; the app cuts playback and the
  model reacts to new audio. This is overlap, not guaranteed interrupt semantics.
- **Multi-client / multi-session** helper access (one session at a time; second gets
  `busy`), remote/non-loopback binding, authentication of the helper socket.
- **Long sessions / 60-min frame caps, multi-character/multi-voice switching, voice
  cloning, non-English voice packs** (the pilot is one English character/voice; UI is
  en/hi_en).
- **Guaranteed Bluetooth latency**, sample-rate conversion quality beyond the device bridge,
  or processing beyond 24 kHz mono.
- **Automated live-model CI**: unit tests use fakes/mocks only; a real 6.6 GB model run is
  a manual pilot step (and must not be part of the default test suite).

---

## 7. Risks and mitigations

| Risk | Evidence / why | Mitigation |
|---|---|---|
| Base-model quality: formal card silence, greeting-only replies | Spike §3.1/§6.1 | Treat card/prompt as pilot task 1b; tune/reproduce; acceptance requires substantive answers; fall back to revisiting prompt/fine-tune, not shipping as assistant |
| 8-bit conversion is unofficial/community | Spike §2.2 | Pin the conversion/commit, verify notices/license, keep `loader: official` available; compare if bandwidth allows |
| Splash coexistence / swap pressure | Spike §4.3: p95 129 ms, swap +3.7 GB, max 2884 ms | Quit Splash for the session, restore on every teardown; guard; close heavy apps; wired audio |
| bf16 memory swap | Spike §3.1: 11.0 GB load, 10.24 GB swap, timeout | 8-bit only for this pilot; preflight fails closed |
| First audio / cold load 7–13 s | Spike §3.1 | Separate load vs post-ready metrics; show "Loading Haru"; warm helper reuse; accept cold wall-clock but gate post-ready < 3 s |
| Audio device rate/underruns/Bluetooth | Spike §7 | 24 k with 48 k fallback + callback resample; queue/underrun counter; wired headphones in the pilot; record device rates |
| Helper crash / MLX thread issues | Spike §7 (young MLX port, per-thread state) | Separate process, crash isolation, fallback, shutdown joins, logs |
| Resource guard false positives/negatives | Spike peak 7.1–7.4 GB; machine pressure | 9000 MB default, per-frame RSS+peak, pre-load check, logs; tune per machine; fail closed |
| No user transcript (Haru has no ASR) | Design | Clear doc/UI limitation; log input duration; future ASR/optional transcript |
| hi_en voice not supported | Haru trained languages; English pilot | UI en/hi_en; document English voice; follow-up language work |
| Prompt/card tuning is manual | Spike §6.1b | Pilot step 1b and acceptance; no silent ship |
| Download egress / disk | Spike §2.3: 4-way ~11 MB/s, 16/32-way throttled | `fetch` resumable; 8-bit 6.6 GB; document time; no paid calls |
| Protocol/frame bugs | New wire | Fakes/mocks tests, framing validation, busy guard, 2 s audio cap, 4 MB line cap |
| App regressions when off | New imports/timer always constructed when disabled? (timer only when enabled) | Default-off tests, full suite, manual PTT/wake smoke |

---

## 8. Tests and coverage (this change)

Unit/integration tests use fakes/mocks only — no live model, no MLX, no mic, no paid calls:

- `tests/test_haru_protocol.py` — framing, base64/f32 codec, length/protocol validation.
- `tests/test_haru_server.py` — real loopback socket with the fake engine: hello/ready/
  prefill frame/audio seq/barge-in/stop, bad sample rate, closed port, busy second client.
- `tests/test_haru_session.py` — state machine, chunking, duplex input while SPEAKING,
  barge-in, resource guard, input drop/back-pressure, stop/IDLE (scripted client).
- `tests/test_haru_settings.py` — defaults/off, missing paths, invalid values, official
  config.json check, launch command/PYTHONPATH, `helper_running`.
- `tests/test_haru_splash.py` — injected runner/port checker: unload, restore, none,
  failure, missing app.
- `tests/test_haru_i18n.py` — new keys in en/hi_en and `{reason}` interpolation.
- `tests/test_haru_qt.py` — Qt offscreen: Haru off keeps the normal path; end-to-end with
  the fake helper + fake audio devices (session starts, transcript bubble, playback blocks,
  stop/cleanup/idle); start failure falls back to the standard pipeline with a message.
- `tests/test_haru_cli.py` — `trial --fake` runs the full protocol and writes a 24 kHz WAV;
  threshold failure exits nonzero.

**Not** in unit tests: real 8-bit inference, live device latency, Bluetooth, swap under the
real app set, model quality. Those are the manual pilot steps (§4/§5). The real model is
available in the spike environment; this change's suite intentionally does not download or
load 6.6 GB in CI.

Run: `.venv/bin/python -m pytest tests/test_haru_*.py -q` (and the full suite before
merge). Report real counts and any skipped/xfailed in the commit/PR summary.

### 8.1 Real validation (manual, run on 2026-12-15, not part of the suite)

Run with the spike environment (`haru-spike/venv`, Python 3.13, MLX 0.32.5, editable
`haru_mlx`) against the spike's 8-bit model and clips. These are not unit tests and are not
run in CI; they validate that the new engine/loader/protocol path drives the real model.

- `preflight` (load only, Splash running): `load_ms=7813.8`, MLX `peak_mb=6599`,
  process `rss_mb=980` (MLX unified memory is not in ps RSS; trust peak).
- `trial` (6 s user clip, plain card, Splash running): `ok=true`; 45 input frames sent,
  46 received; step p50 73.7–97.3 ms, p95 111–131 ms (< 133); RTF 0.609–0.74; peak
  7331–7353 MB; first audio after ready 0.0 s (the prefill frame spoke); first audio from
  start 7.4–12.5 s (includes model load). Transcript:
  "Hello, I am a voice assistant. I am ready to help you. Please" — a greeting/loop, which
  **confirms the spike's card/prompt quality finding** (pilot task 1b), not a transport
  bug. The compute/wire path is sound; the voice is not assistant-substantive yet.
- The real trial caught a bug the fakes could not: `MlxHaruEngine.feed` must pass each
  chunk to `DuplexSession.step(chunk)`; feeding without stepping made the codec raise
  "no complete frame has been fed". Fixed; fakes added a chunking test.

### 8.2 Known gaps in this change

- The existing `tests/test_desktop_qt.py` has a **pre-existing hang** (verified in a temp
  worktree at `4eaeda5`, before this change): it stops completing after the settings/chat
  tests on both base and this branch. It is not caused by the Haru pilot; targeted
  affected tests (`test_config`, `test_i18n`, `test_cli`, `test_settings`) and the new
  `test_haru_qt.py` pass. The full desktop suite cannot be used as a merge gate until that
  hang is fixed separately.
- No live-model, live-device, Bluetooth, swap-under-app-set or model-quality test is in the
  suite (by design; see §6 out of scope). Those are the manual §4/§5 steps.
- The helper's real-engine import path (`haru_mlx`, `load_haru_8bit.py`) is exercised only
  by the manual §8.1 run, not by CI; a missing helper environment fails with a clear
  "install the helper environment" error (unit-tested at the settings/preflight level).

---

## 9. Files added/changed (this change)

- `docs/research/haru-pilot-plan.md` — this document.
- `src/jarvis/haru/` — `protocol.py`, `client.py`, `server.py`, `engine.py`, `session.py`,
  `audio.py`, `settings.py`, `splash.py`, `cli.py`, `__main__.py`.
- `src/jarvis/desktop_qt.py` — opt-in wiring: settings load, helper auto-start, session
  pump, 24 kHz capture/playback, live transcript, barge-in, fallback, Splash restore,
  resource guard, shutdown/teardown, wake-stage-only loop when Haru is on.
- `config/jarvis.yaml` — `app.haru` block, default off, with the spike rationale/comments.
- `src/jarvis/i18n.py` — `voice.haru_*` en/hi_en.
- `scripts/haru-pilot.sh` — manual runbook (doctor/fetch/preflight/serve/stop/trial/measure/
  config), fake-engine mode, no paid calls.
- `tests/test_haru_*.py` — the suite above.

## 10. Open decisions for Dipesh (not blocking the code)

1. Approve the 8-bit/Splash-unloaded pilot and provide a voice reference + card (rights).
2. Confirm the text/tools split: Splash for text/tools, Haru for voice (recommended), vs
   later work moving tools into Haru (not pilot scope).
3. Decide whether to invest in card/prompt tuning or fine-tuning if the base model stays
   greeting-only; the pilot includes tuning as step 1b but not training.
4. Confirm the helper environment/venv and `app.haru.python` (or `HARU_PYTHON`) for the
   shipped app; the pilot must not install MLX into the app runtime.
5. Accept the English-only voice for this pilot (UI en/hi_en), or defer until a language
   path exists.