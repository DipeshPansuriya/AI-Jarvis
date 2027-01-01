# Install AI-OS (Jarvis) on this Mac

AI-OS is a **native desktop app** (a real window, PySide6/Qt 6 with a Tk
fallback): chat, microphone, wake word and settings. **AI-OS is a native
desktop app. No browser, no web view, no local port.** Install once, then
launch "AI-OS" from Spotlight/Launchpad.

## 1. Install (once)

In Finder, open this folder and double-click **`Install AI-OS.command`**.

It opens Terminal and:

1. checks `uv` (`brew install uv` installs it once);
2. copies this checkout to **`~/AI-OS/app`** (code only: no `.git`, no `out/`,
   no `.venv`) and creates a Python 3.12 venv **there**;
3. installs into that runtime exactly the versions in `uv.lock` (the tested
   ones), then the project and the English speech helper
   (`scripts/runtime_deps.sh`; `--check` fails if versions differ);
4. verifies every runtime import (including `jarvis.desktop` and `tkinter`) and
   the CLI;
5. builds **`AI-OS.app`** into `/Applications` (no sudo: `ditto`; falls back to
   `~/Applications`) and points it at `~/AI-OS/app`;
6. launches it once and prints `DONE:`.

**Why the copy?** A checkout under `~/Desktop` sits in a macOS-protected folder,
so a launch from there triggers *"python3.12 would like to access files in your
Desktop folder"* every time. The app runs from `~/AI-OS/app` instead, which
needs no folder permission at all. Keep editing the checkout in
`~/Desktop/...` as usual; push changes into the runtime with `--refresh`.

| command | what it does |
| --- | --- |
| `./"Install AI-OS.command"` | full install / update (runtime + app) |
| `./"Install AI-OS.command" --refresh` | re-copy **this** checkout into `~/AI-OS/app`, reinstall, relaunch |
| `./"Install AI-OS.command" --check` | verify an existing install, change nothing |

Override the runtime location with `AIOS_RUNTIME=/path` (must not be the
checkout itself). `AIOS_NO_OPEN=1` skips the launch at the end.

## 2. Launch

Spotlight (`Cmd-Space`) or Launchpad → **AI-OS** → Return.

- one window, dark theme, left rail: **Overview, AI Core, Chat, AI Agent,
  Tasks, Approvals, Calendar, Memory, Media, Browser, Settings**;
- the **Chat** panel talks to your local model; **Mic** records a spoken turn
  (record → STT → LLM → TTS → play);
- the **AI Agent** page runs a small allowlist of actions (app/URL/file,
  system status, today's calendar, unread mail count), each behind a
  confirmation and an audit log; sending, buying, permission changes and
  deleting are not enabled;
- the wake word **"hey jarvis"** runs in a background thread of the same app
  (the model is fixed to that phrase; the assistant *name* is configurable in
  Settings but does not rename the wake word);
- **Settings** edits your own config, including the assistant name (see
  `docs/research/ai-agent-name-plan.md`).

Quit with `Cmd-Q` or the window's close button. Only this app stops; nothing
else on the machine is touched.

Paths:

- app: `/Applications/AI-OS.app` (or `~/Applications/AI-OS.app`)
- runtime: `~/AI-OS/app` (code + `.venv` the app runs)
- logs: `~/AI-OS/app/out/app.log` (lifecycle, mic check),
  `~/AI-OS/app/out/voice.log` (wake loop: `Listening…`, `transcript:`,
  `reply ready`, `played reply`)
- spoken reply: **`~/.jarvis/voice/reply.wav`** (never in the repo)

## 3. macOS permissions: what may be asked, and what to click

macOS never lets an app grant itself a privacy permission. Only you can flip
the switch; the app can only *ask once* and tell you exactly what to click.

| What macOS may ask | When | What to click |
| --- | --- | --- |
| **"AI-OS" would like to access the Microphone** | first launch (once) | **Allow** |
| "python3.12" would like to access the Microphone (older installs / CLI use) | when a terminal runs the voice CLI | **Allow** |
| "...would like to access files in your Desktop folder" | **should not appear any more** after the `~/AI-OS/app` install | if it does, click **Allow** once - or re-run the installer so the runtime lives outside the Desktop |
| Calendar (only if you enable `calendar.enabled`) | when the calendar panel first reads | **Allow**; this app is read-only |

### The Microphone entry is **python3.12**, not "AI-OS"

AI-OS is a script bundle, so macOS attributes the microphone to the
interpreter that actually opens the device. **There will never be a separate
"AI-OS" row** - that is expected, not a fault.

- The entry to switch on is **python3.12**. The app logs the exact path on
  every launch in `~/AI-OS/app/out/app.log`:
  `mic responsible binary: /Users/<you>/.local/share/uv/python/.../bin/python3.12`
  and also `mic venv python3.12: ~/AI-OS/app/.venv/bin/python3.12`.
- If the row is missing, click **+** in System Settings → Privacy & Security →
  Microphone and add that `python3.12` binary, then relaunch AI-OS.
- The app proves the result by measuring, not guessing: `out/app.log` carries
  `mic check: peak=<level> granted=True|False` from a real 0.5 s capture. The
  in-app warning only appears when that capture is silent (peak < 0.01).

### If the microphone is silent (peak 0.0000)

Check the **input device**: Bluetooth headphones report silence when they are
not being worn, and they are often the system default. Pick another device in
**Settings → Voice → Input device** (e.g. `MacBook Pro Microphone`; leave it
empty for the system default), or set `wake.push_to_talk.device` in
`~/.jarvis/config.yaml`. The Command Center panel's level bar shows what the mic
is actually hearing.

**Device fallback chain.** Some USB wireless receivers open without an
error and record pure digital silence (peak 0.0000), so "the stream opened" is
not proof that anything is heard. Capture therefore tries the primary device,
and when it fails to open *or* records silence (peak < 0.01) it retries each
`wake.push_to_talk.device_fallback` entry in order - shipped default: empty; for
example `My iPhone Microphone`. The winner is logged and remembered for the rest of
the session:

```
mic: primary 'Wireless Microphone' silent, fell back to 'My iPhone Microphone' (peak 0.28)
```

At launch the app also probes every input and shows which one hears you
(`Input: My iPhone Microphone · peak 0.28 (fallback)`). A fallback device is
never promoted to primary by itself - it stays the safety net.

### First-run microphone dialog

On the first launch the app explains what is about to happen and asks macOS for
the microphone once (AVFoundation request). The outcome and the responsible
binary are written to `out/app.log`. Nothing is asked again unless access is
missing.

## 4. Settings (the app edits your config, not the repo)

The **Settings** panel writes to **`~/.jarvis/config.yaml`** (honours
`JARVIS_USER_CONFIG`), which is merged over the shipped `config/jarvis.yaml` at
load time. The tracked file is never modified, so `git status` stays clean.

- **Sections:** LLM (profile, base URL, model, timeout), Wake word (on/off,
  threshold slider 0.2–0.9 — shipped default 0.4 — model, listen window,
  **Test wake word**: records 5 s and reports the peak score vs the threshold),
  Voice (input device, STT model, TTS voice, speed), Memory (dir, database),
  Reminders, Calendar, Email, Media caps, Browser (headless, dry run,
  allow/deny domains), Tools.
- **Input device** is the usual fix for "it never hears me": a paired Bluetooth
  headset whose mic is silent looks exactly like a blocked microphone. The
  Overview level bar and the `mic check: peak=...` log line tell you which it is.
- **Asterisk (\*)** next to a field means it comes from your override file.
- **Save** validates first: bad numbers, unknown choices or a config that
  fails validation are refused with an inline message and nothing is written.
- **Reload** re-reads both files and refreshes every panel.
- **Reset … to defaults** removes that section's keys from the override, so the
  shipped value applies again.
- **Test connection** checks the active LLM (`/v1/models` or Ollama
  `/api/tags`), IMAP (read-only login), and the calendar backend.
- **Secrets:** `password_env` accepts only an ALL-CAPS environment-variable
  NAME. A value that looks like a password is refused; a name that looks like a
  pasted credential gets a warning. Settings Save also refuses a pasted key or
  token (`sk-`, `ghp_`, `AIza`, `hf_`, `xox`, long hex/base64) in any field. The
  secret itself lives in your environment, the macOS Keychain or the project
  `.env`: set it with `jarvis secrets set NAME` or Settings > Keys and passwords
  (see `docs/secrets.md`).

## 5. Saying "hey jarvis"

1. AI-OS is running (window open);
2. wake-word models are present (`~/.cache/jarvis/openwakeword`, downloaded
   once, ~3.7 MB);
3. the app has Microphone access (section 3);
4. say "hey jarvis" within the listen window;
5. a local LLM is reachable (Splash on `127.0.0.1:8000`, or
   `llm.active_profile: ollama`).

`out/voice.log` shows one `Listening for "hey jarvis"…` per attempt, then
`transcript: …`, `reply (splash): …`, `reply ready`, `played reply (afplay exit
0)`. A stream of "no wake word or voice error" lines means the loop is alive
but the phrase was not detected or the mic is blocked.

## 6. Troubleshooting

- **Nothing happens when I say "hey jarvis".** Check `out/voice.log` for
  `Recording …`; if it never appears, the mic is blocked (section 3). If it
  appears but no `reply ready`, the phrase was missed - move closer, or lower
  the threshold in Settings.
- **`afplay failed` in the log.** Replies are always written to
  `~/.jarvis/voice/reply.wav`; if afplay still fails, run
  `/usr/bin/afplay ~/.jarvis/voice/reply.wav` in Terminal and report the error.
- **The window does not open.** Run `~/AI-OS/app/.venv/bin/python -m
  jarvis.desktop` in Terminal to see the error, and check `out/app.log`.
- **AI-OS shows a generic/blank icon in Launchpad or the Dock.** The bundle must
  contain `Contents/Resources/AppIcon.icns` and `CFBundleIconFile=AppIcon` in
  `Contents/Info.plist`. Re-run the installer (or `--refresh`) so it copies
  `resources/AppIcon.icns` and re-pins both; `--check` reports the icon state.
- **The dashboard/web UI.** `jarvis ui` still exists as an optional developer
  tool (`--host 127.0.0.1 --port 28700`), but the app never starts it and never
  opens a browser.
- **I changed the code and the app did not change.** The app runs
  `~/AI-OS/app`; run `./"Install AI-OS.command" --refresh`.
- **Calendar is empty.** Enable it in Settings, then grant **Calendars** in
  System Settings → Privacy & Security; the panel is read-only by design.

### Quick health check

Run `jarvis doctor` (from the app folder: `.venv/bin/jarvis doctor`). It lists what is ready and, for
anything that is not, one line saying how to fix it. It never prints a key value.

## 7. Deterministic wake check (no microphone)

```bash
.venv/bin/pytest -q tests/test_wake_openwakeword.py -k real_inference
```

Runs real openWakeWord inference on `tests/fixtures/hey_jarvis_cmd.wav`
(positive) and `hello.wav` (negative). It proves the model and config wiring,
not live capture.

## 8. Language

Exactly two choices, by design:

| `app.language` | UI | STT (`stt.faster_whisper.language`) | Voice (Kokoro) | Replies |
|---|---|---|---|---|
| `en` (default) | English | `en` | `lang_code: a`, `af_heart` | English |
| `hi_en` | Hindi + English, e.g. `चैट (Chat)` | `null` = auto-detect (Hindi speech is detected as Hindi; English still transcribes) | `lang_code: h`, `hf_alpha` | Hindi (Devanagari), technical terms in English |

Set it in **Settings → General → Language** (Save writes
`~/.jarvis/config.yaml`), or edit `app.language` directly. The wake word does
**not** change: it stays English "hey jarvis" in both modes, because the
openWakeWord model is English.

## 9. Requirements

- macOS on Apple Silicon (the wake-word extra is darwin-only today).
- `uv` (`brew install uv`); `portaudio` (`brew install portaudio`) for mic
  capture. The native window needs the `[desktop]` extra
  (`PySide6-Essentials`, LGPL - no QtWebEngine). The installer also puts PyObjC
  (the `[macos]` extra: core, Cocoa, EventKit) into the runtime: the calendar
  backend needs EventKit and the microphone request goes through AVFoundation,
  which is what makes macOS show the prompt at all. `ffmpeg` is only needed for
  the optional web dashboard's Mic button.
- A local LLM endpoint: Splash on `127.0.0.1:8000` (default profile) or Ollama
  on `localhost:11434`.

The installer never runs `sudo`, never writes outside the checkout,
`~/AI-OS`, `/Applications` (or `~/Applications`), `~/.cache` and `~/.jarvis`,
and never puts a key in a file.
