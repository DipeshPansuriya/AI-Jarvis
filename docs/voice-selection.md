# Voice selection and name-based wake

This branch adds a switchable voice (local Kokoro vs Sarvam Bulbul) and an
optional **name-based wake** mode. Defaults are unchanged: Kokoro TTS and the
openWakeWord "hey jarvis" mode. Nothing paid is called unless you select
Sarvam *and* provide `SARVAM_API_KEY` - in the environment or in the macOS
Keychain (Settings > Voice).

## Settings > Voice

| Setting | What it does |
| --- | --- |
| Voice provider (TTS) | `kokoro` (local, free) or `sarvam` (Sarvam Bulbul). Sarvam is shown as **unavailable** with a reason until a key is reachable - in the environment or stored in the Keychain. |
| Model | The active speech model/voice: any of the 36 Kokoro-82M voices (`af_heart`, `af_bella`, `am_adam`, ...), or Sarvam `bulbul:v3` with the persona below, offered only when a Sarvam key is reachable (env or Keychain). An unknown id is refused on Save and the previous model keeps working. Persisted as `tts.kokoro.voice` (Kokoro) or `voice_selection.sarvam.tts.model` (Sarvam). The active model (provider + model + voice + language) is shown under the control, in the sidebar voice block, in the Chat subtitle and in assistant bubble meta. |
| Sarvam voice persona | The Bulbul persona/voice id (`ritu` by default). |
| Sarvam STT model | Only used if you also set the STT stage to Sarvam (`pipeline.stages.stt: sarvam`); otherwise the local Whisper stage stays. |
| Language mode | `en` or `hi_en` (Hindi+English replies). Drives Kokoro's language/voice and the STT initial prompt. |
| Caps / pricing | Per-request and monthly ceilings in USD, an enabled flag, and an alert fraction. |
| Usage log | JSONL path (default `~/.jarvis/voice/sarvam_usage.jsonl`), one line per request. |

The provider is the single source of truth. Saving it also writes
`pipeline.stages.tts` to match, and resetting the provider resets the stage to
Kokoro. Config validation rejects a config where the two disagree.

## Maya Research models (research-only, OFF by default)

`maya.enabled: true` plus `pipeline.stages.stt: maya_transcribe` adds Maya
Transcribe Hindi/Hinglish STT (flag-gated, `faster_whisper` fallback, mixed
script default). `pipeline.stages.tts: maya2` is a config-only advanced stage
for Linux/NVIDIA CUDA 12.8 hosts; it is not exposed in this UI and does not
run on macOS/CPU (the reference engine needs Triton CUDA kernels). Both are
off in the shipped config; measured numbers, transcripts and gaps are in
[maya-voice-eval.md](research/maya-voice-eval.md).

### Sarvam key: environment or macOS Keychain, never config

Two ways to get a key to the stage; the env-only path keeps working exactly as
before.

* **Environment (unchanged).** Export the key in the environment that runs
  Jarvis, e.g. `export SARVAM_API_KEY=...` (or the name configured in
  `voice_selection.sarvam.api_key_env`; the field is validated to be a valid
  environment-variable name). Nothing is stored by the app.
* **In the app (new).** Settings > Voice has a password field **Sarvam API
  key** next to the env-var NAME field. Paste the key and Save: the app stores
  it in the login Keychain with
  `security add-generic-password -U -s AI-OS -a SARVAM_API_KEY -w <key>` and
  writes only `voice_selection.sarvam.api_key_env: SARVAM_API_KEY` and
  `voice_selection.sarvam.enabled: true`. The provider stays on Kokoro until
  you pick Sarvam in the dropdown (the key makes it selectable). No terminal,
  and the key is never shown back in the UI.
* **Resolution per request.** The env var `voice_selection.sarvam.api_key_env`
  wins when it is set; otherwise the Keychain item
  (`security find-generic-password -s AI-OS -a SARVAM_API_KEY -w`) is used. If
  neither has a key, the adapter raises a funding error that names both and
  points at Settings > Voice.
* **Remove key.** The row shows "Remove key" only while an item is stored.
  Confirming deletes it (`security delete-generic-password -s AI-OS -a
  SARVAM_API_KEY`) and turns Sarvam off: provider and `pipeline.stages.tts`
  switch to Kokoro and `voice_selection.sarvam.enabled` becomes `false`
  (a config selecting Sarvam while disabled is rejected). Deleting cannot be
  undone, so the UI asks first.
* The config stores **only the variable name**, never the key. Saving Sarvam
  with neither env nor Keychain is refused with a clear error, and the provider
  stays disabled in the UI with the reason in the row/tooltip and as a tooltip
  on the unavailable item.
* The key is never written to the override file, the app log, the usage log, or
  error messages. Reset restores Kokoro/Kokoro and clears the override but does
  not delete a stored Keychain item - use Remove key for that. Restart Jarvis
  after changing the provider/model: the engines are constructed at startup.

### Cost cap

Caps live under `voice_selection.sarvam.caps`:

```yaml
voice_selection:
  sarvam:
    pricing:
      usd_per_million_chars: 0.0   # placeholder: fill in Sarvam's published rate
    caps:
      enabled: true
      per_request_usd: 0.05
      monthly_usd: 5.0
      alert_fraction: 0.8
```

* Before each request the adapter estimates the cost from the text length and
  the price. If a single request or the month-to-date total would exceed a
  ceiling, it raises a funding error **before** sending anything.
* `caps.enabled: false` disables the ceilings without code changes; usage is
  still logged and a warning is printed. `pricing.usd_per_million_chars: 0`
  means "unpriced": requests are allowed and cost is reported as 0, with a
  warning, so the ceiling cannot bind until you fill in the real rate.
* The usage log appends one JSON object per request (`chars`, `cost_usd`,
  cumulative `requests`/`chars`/`cost_usd`, timestamp). It never contains the
  API key. A log-write failure does not fail the turn.

### Sarvam STT

Select it with `pipeline.stages.stt: sarvam` (the provider setting only
selects the TTS engine). It sends base64 16 kHz mono PCM, accepts an empty
transcript (silence is a no-match, not a contract error), and raises a clear
error if the response has no `text` field. It shares the same key/caps
settings and the same mock-only test approach.

## Name-based wake

`wake.mode: name` makes the app listen in short windows (`wake.name.window_s`,
default 3 s), transcribe each, and start a turn when the transcript contains
the configured assistant name (`app.name`, e.g. `Mira`) or the alternate phrase
(`wake.name.alternate_wake_word`, default `hey jarvis`).

```yaml
wake:
  mode: name
  name:
    always_listen: true     # false = stay out of the mic until push-to-talk,
                           # then the utterance must START with the name
    sensitivity: 0.6        # 0.2 loose/false-accepts .. 1.0 strict/misses
    window_s: 3.0           # length of each listen window
    max_windows: 20         # give up after this many windows
    match_position: start   # "start" (strict) or "any" (name may be mid-sentence)
    alternate_wake_word: "hey jarvis"   # "" disables the alternate
```

How a turn starts:

1. The window is transcribed once. That same transcript is the command — the
   app does not re-listen after the name.
2. The transcript is tokenized; a token must equal the name (case/punctuation
   insensitive), or match it within `sensitivity` using a similarity measure.
   One-letter extensions of the name (`mirah`) count as phonetic variants; an
   extension of two or more letters (`mirage`) is treated as a different word,
   so "mirage" does not wake on "Mira".
3. Names of three letters or fewer require a near-exact token (0.85 floor) so
   `Max` does not fire on `mac`/`map`.
4. `match_position: start` requires the name/alternate in the first token
   group (the utterance must begin with the name); `any` accepts it anywhere.
5. With `always_listen: false` the app only listens after push-to-talk and
   requires the name at the start; one window is enough, and a miss is a clean
   "say your name first" gate rather than a turn.

Push-to-talk is untouched: `wake.mode: push_to_talk` keeps the mic button as
the only trigger, and with name mode + `always_listen: false` the PTT path
passes the same name gate.

### Honest limits (latency and false accepts)

* **Latency**: each window costs `window_s` of listening plus STT inference
  (roughly a few hundred ms to ~1 s for a small Whisper model per window on
  this hardware; the first window is usually empty). Speak the command
  immediately after the name inside the same window; do not pause between the
  name and the command, or the tail may fall into the next window.
* **False accepts**: any voice that says the name wakes the assistant — there
  is no speaker verification, and a name said in a video/song/another
  conversation can trigger it. Mitigations: `sensitivity: 1.0`,
  `match_position: start`, `always_listen: false` (PTT-gated), or a longer
  `window_s` with a stricter alternate. The matching is text-based, so it
  cannot tell "Mira, turn it off" from "Mira, turn it off" said by someone
  else.
* **False rejects**: heavy accents, Hinglish code-switching, or the name
  split across a window boundary can miss it; raise `sensitivity` (looser) or
  `window_s` (more context) if that matters more than false accepts.
* The alternate `hey jarvis` is a **text phrase** in name mode, not the
  openWakeWord acoustic model; the acoustic model is only used by
  `wake.mode: openwakeword`.
* The name loop runs in a background thread; the mic is not held while the
  pipeline runs, and switching modes stops the loop cleanly without killing a
  capture in progress.

## Wiring summary

* `voice_selection.provider` (kokoro|sarvam) is the setting; the pipeline's
  TTS stage follows it on save. Sarvam is constructed lazily and only raises
  a funding error when used without the key.
* Settings > Voice's **Sarvam API key** password field is not config: Save
  stores the value in the Keychain (service AI-OS, account SARVAM_API_KEY) and
  writes only the env-var NAME + enabled flag; the stage resolves env-first,
  then Keychain; **Remove key** deletes the item and disables Sarvam.
* Settings > Voice > Model is one provider-specific control: it writes
  `tts.kokoro.voice` for Kokoro or `voice_selection.sarvam.tts.model` for
  Sarvam, and refuses an id the active provider does not offer (the UI
  reverts to the last working model with a reason).
* `build_wake(cfg, stt=...)` selects `NameWake` for `wake.mode: name` and
  reuses the pipeline STT to avoid a second model load; a factory is used when
  the STT is not supplied yet.
* The desktop Settings panel rebuilds the form on save: an unavailable provider
  is shown with its reason and cannot be left selected; saving without the key
  is refused; Reset restores Kokoro/Kokoro and clears the override.

## Tests (mocks only, no live paid calls)

`tests/test_sarvam.py` exercises chunking, auth (env name), caps/usage log,
WAV/PCM decoding, STT contracts, and funding errors with a fake transport. One
test patches `urllib.request.urlopen` to fail and asserts the adapter raises
`TransportError` instead of reaching the network. `tests/test_wake_name.py`
covers matching (case, punctuation, fuzzy drift, `mirage`, short names, start
vs any, alternate), the window loop, the budget, PTT-gated mode, file mode,
and the pipeline gate (one transcription, no LLM call on a miss).
`tests/test_voice_settings.py` covers the schema, key-required saves, no-secret
writes, provider/stage consistency, and name-wake validation.
`tests/test_sarvam_keychain.py` covers the `security` argv/exit codes, app-save
to a fake Keychain, env-vs-Keychain resolution (with a fake transport), the
clear error, and Remove key; `tests/test_desktop_qt.py` covers the masked UI
field, the stored/Remove state, confirmation-before-delete, and that the
override/log never contain the key.

## Gaps / not done

* No remote Sarvam voice catalog: personas are config values (validated
  non-empty, not existence-checked).
* No remote model catalog: Kokoro's 36 voices and Sarvam's `bulbul:v3` are
  listed in code (`settings.KOKORO_VOICES`, `tts_model_options`), so a new
  upstream voice/model needs a one-line catalog update.
* Sarvam TTS is not streaming: long replies are synthesized in chunks and
  concatenated, so there can be small gaps/pauses between chunks and first-audio
  latency includes the first chunk.
* Sarvam STT is batch-only (no streaming transcription).
* Usage accounting is char-based with the configured price; it is not a
  invoice reconciliation.
* Name matching has no speaker verification or wake-word model training; the
  openWakeWord model stays tied to "hey jarvis".
* Keychain is macOS-only (the app is macOS-only) and needs an unlocked login
  keychain; if `security` fails, the UI says the Keychain is unavailable and
  Sarvam stays disabled rather than falling back to a plain file.
* The key is passed to `/usr/bin/security` as an argv element, so it is briefly
  visible in `ps` to the same user - the same tradeoff as the `security` CLI
  itself; it is never written to a file, log, or config.