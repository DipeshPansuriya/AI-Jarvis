# AI-Jarvis

A voice assistant for macOS that runs as a native desktop app (AI-OS): say "hey jarvis" or press the mic,
speech is turned into text, a language model answers, and the answer is read aloud.
It is for people with an Apple Silicon Mac who want to run and change their own assistant, and who are
comfortable with a terminal and a local model server.

This is an early personal project (version 0.1.0), not a finished product.

```
wake ("hey jarvis", or push-to-talk)
  -> VAD (Silero) -> STT (faster-whisper) -> LLM (Splash or Ollama) -> TTS (Kokoro)
                                              |
                                              +-- memory and tools
```

![The chat screen: a microphone button, Speak replies and Hands-free switches](docs/ui/talk.png)

## What works today
- **Voice loop** from the desktop app or the command line, including a file-in, file-out mode.
- **Desktop app** (PySide6/Qt) with chat, things, memory and settings, and more panels behind "More".
- **Memory** in readable Markdown files plus a SQLite full-text index.
- **Tools**: files inside one sandbox folder, remember and recall, reminders, calculator, unit conversion.
- **Scheduled jobs**, starter presets, [Agent Skills](docs/PLATFORM.md) and a small local evaluation harness.
- **English, or Hindi with English** (`app.language`: `en` or `hi_en`).
- **`jarvis doctor`** to check the microphone, models, model server, `ffmpeg`, disk and keys.

Off until you turn them on: read-only connectors (weather, RSS news, Apple Notes, Obsidian, Apple Music),
read-only calendar and IMAP email, browser control, [system access](docs/SYSTEM-ACCESS.md), the
[phone page](docs/phone.md), [Telegram](docs/channels.md), MCP client, image and video through a paid
hosted service.

## Limits and experimental parts
- macOS only. Tested on Apple Silicon.
- You need a language model server. None is bundled.
- **Not everything stays on your Mac by default.** The fallback profile (`ollama`) names a `:cloud` model, so a
  request that uses it goes to Ollama's cloud. Set a local model tag in `config/jarvis.yaml` to avoid that.
  Turned-on features such as weather, news, email or hosted media also use the network.
- The wake phrase is fixed to "hey jarvis". Renaming the assistant does not change it.
- The openWakeWord model weights are for **non-commercial use only** (CC BY-NC-SA 4.0).
- Experimental: image generation through the Ollama command line, and the Haru-4B voice pilot
  ([plan](docs/research/haru-pilot-plan.md)).
- Not verified on real devices or accounts: several checks are listed in
  [docs/VERIFY-ON-DEVICE.md](docs/VERIFY-ON-DEVICE.md). Telegram was tested only against a fake server, Notes and
  Music only with a fake runner.
- The phone page listens on this Mac only; access from a phone over the network is switched off.
- Teams are groups of AI personas with limited action lists. There is no user login, so roles are not a
  security boundary.

## Requirements
- macOS on Apple Silicon.
- [uv](https://docs.astral.sh/uv/) and Python 3.12 (3.13 is not supported).
- `portaudio` for the microphone and `ffmpeg` for the web page mic button (`brew install portaudio ffmpeg`).
- A model server: Splash on `127.0.0.1:8000`, or Ollama on `localhost:11434`.
- Disk space for speech models, downloaded on first run (roughly 1 GB), plus your language model.

## Install

```sh
git clone https://github.com/DipeshPansuriya/AI-Jarvis.git
cd AI-Jarvis
```

**Desktop app:** double-click `Install AI-OS.command`. It copies the project to `~/AI-OS/app`, creates a Python
environment there with the versions in `uv.lock`, builds `AI-OS.app` in `/Applications` (or `~/Applications`)
and launches it. Then start it from Spotlight or Launchpad. Details and macOS permissions: [INSTALL.md](INSTALL.md).

**Command line only:**

```sh
uv sync --all-extras
```

## Use

```sh
.venv/bin/jarvis doctor                 # what is ready and what is missing
.venv/bin/jarvis desktop                # open the window
.venv/bin/jarvis run --mode mic --duration 5 --output out/reply.wav
.venv/bin/jarvis run --profile ollama --mode file \
  --input tests/fixtures/hey_jarvis_cmd.wav --output out/reply.wav
.venv/bin/jarvis ui --port 28700        # optional web page, http://127.0.0.1:28700/
.venv/bin/jarvis --help                 # all commands
```

In file mode with the wake word on, the input must contain "hey jarvis", as `hey_jarvis_cmd.wav` does.
The first microphone use needs the macOS permission; the entry to switch on is `python3.12`.

## Configuration
Defaults are in `config/jarvis.yaml`. The app's Settings write your changes to `~/.jarvis/config.yaml`, which is
merged over the defaults. `JARVIS_USER_CONFIG` points to another file.

| Setting | Meaning |
|---------|---------|
| `llm.active_profile`, `llm.fallback_profile` | which model profile answers (`splash`, `ollama`, `hermes`) |
| `llm.profiles.<name>.base_url`, `.model` | model server and model |
| `wake.wake_word.enabled`, `.threshold` | wake word on or off, and how strict it is |
| `stt.faster_whisper.model` | speech-to-text model size |
| `memory.dir`, `tools.sandbox_dir` | where memory lives and where file tools may work |
| `connectors.enabled`, `proactive`, `calendar.enabled`, `media.enabled` | optional features |

Keys and passwords are read by name from the environment, the macOS Keychain or a `.env` file, in that order
(see [docs/secrets.md](docs/secrets.md) and `.env.example`): `SARVAM_API_KEY`, `FAL_KEY`,
`JARVIS_EMAIL_PASSWORD`, `TELEGRAM_BOT_TOKEN`, `NOUS_API_KEY`. None is needed for the basic local loop.

## Tests
Run the files related to what you changed:

```sh
.venv/bin/pytest -q tests/test_presets.py tests/test_scheduler.py tests/test_cli_platform.py
```

The full suite is large. Some tests need a running model server or downloaded models.

## Project layout

| Path | Content |
|------|---------|
| `config/jarvis.yaml` | all defaults |
| `src/jarvis/` | the application; `stages/` holds wake, VAD, STT, LLM and TTS |
| `src/jarvis/connectors/`, `channels/`, `haru/` | connectors, chat channels, voice pilot |
| `scripts/` | installer helpers, benchmarks, checks |
| `tests/` | tests and audio fixtures |
| `benchmarks/` | recorded benchmark results and eval sets |
| `docs/` | feature notes |

## More documentation
[Install](INSTALL.md) · [Platform: skills, presets, schedules](docs/PLATFORM.md) ·
[System access](docs/SYSTEM-ACCESS.md) · [Teams](docs/teams.md) · [Secrets](docs/secrets.md) ·
[Phone](docs/phone.md) · [Channels](docs/channels.md) · [Voice selection](docs/voice-selection.md) ·
[Third-party licences](LICENSES.md) · [Contributing](CONTRIBUTING.md) · [Security policy](SECURITY.md)

## License
MIT. See [LICENSE](LICENSE).

Third-party code and model weights keep their own licences (some are GPL or LGPL, and the wake-word weights are
non-commercial): see [LICENSES.md](LICENSES.md).

- The speech packages that `kokoro` pulls in (`phonemizer-fork`, `espeak-ng`) are GPL-3.0, so a bundled app or
  binary cannot be distributed under MIT alone.
- The wake-word weights (openWakeWord) are CC BY-NC-SA 4.0: non-commercial use only. They are not in this repository.
