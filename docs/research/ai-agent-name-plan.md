# Assistant name + the safe AI Agent page (rows 2296 / 2297)

Status: implemented on `main` (one change set). This note records the design,
the limits, and what is deliberately not in this pass.

* **Configurable assistant name** — `app.name` (default `Jarvis`), applied to
  the window title, sidebar/brand, chat header, empty-state greeting, chat
  input placeholder, the AI Agent page header/placeholder, bubble timestamps,
  log prefixes, the spoken greeting, spoken agent replies and the LLM system
  prompt. Renaming writes only the user override (`~/.jarvis/config.yaml`).
* **AI Agent page** — a new nav panel under Jarvis: natural language, a six
  action allowlist, a four-item "not enabled" list, a confirmation dialog
  before every action, and an audit log in-UI and in `app.log`/`voice.log`.

---

## 1. Assistant name

### Configuration and validation

`config/jarvis.yaml` gains:

```yaml
app:
  name: Jarvis
```

`settings.field_groups()` exposes it as the first General field
(`app.name`, text). `settings.check_app_name()` and `config._validate_app()`
agree on the rules, and both run before anything is written:

* non-empty, at most 40 characters;
* one line only (no `\n`, `\r`, `\t`);
* no leading/trailing spaces (the UI would otherwise store a value that
  renders differently from what was typed);
* the tracked `config/jarvis.yaml` is never written — `SettingsStore.save()`
  writes `~/.jarvis/config.yaml` (atomic temp + `os.replace`, mode 0600).

`jarvis.config.assistant_name(raw)` / `JarvisConfig.assistant_name()` are the
single resolution point (default `Jarvis` when absent/blank). The Qt window
reads it live from `store.merged()`, so renaming in Settings applies without a
restart; `save_settings()` re-renders and re-binds the name-aware strings.

The LLM prompt is the one place a hardcoded name could survive: the shipped
prompt is now `You are {assistant_name}, ...` and
`JarvisConfig.from_dict()` substitutes the configured name before the profile
is used, so a renamed app does not tell the model to answer as Jarvis. Other
surfaces that build their own prompt (memory, tools) keep their own wording;
they do not name the assistant.

### Where the name appears

| Surface | Key / mechanism |
| --- | --- |
| Window title | `window.title` = `{name} — AI-OS` |
| Sidebar brand | `brand.name` = `{name}` (+ `app.tagline`) |
| Chat header | `chat.header` = `{name} · voice chat` |
| Empty-state greeting | `chat.greeting` (name-interpolated) |
| Chat input placeholder | `talk.placeholder` (name-interpolated) |
| Assistant bubble timestamp | `bubble.assistant` = `{name}` |
| Agent page header/placeholder | `agent.header`, `agent.placeholder` |
| Spoken greeting (window show) | `voice.greeting` = `{name} here. How can I help?` |
| Spoken agent replies | `"{name} here. {reply}"` (voice path) |
| Agent log lines | `{name}: {reply}` |
| LLM system prompt | `{assistant_name}` substitution in `config.py` |

All of these are `en` and `hi_en` keys with the **same key set** (enforced by
`test_catalog_covers_both_languages_with_the_same_keys`). Strings with the
name use `{}` placeholders and are interpolated with `DesktopWindow._t()`
(`.format`, with a safe fallback), because `i18n.t()` itself does no formatting.

### Wake word: deliberately fixed

The wake word is **not** configurable and stays `"hey jarvis"` / model
`hey_jarvis_v0.1` (openWakeWord). The trained model is tied to that phrase;
renaming the assistant does not re-train or re-point it, and a wake word like
"hey mira" would need a new model (the shipped v0.5.1 weights are CC BY-NC-SA
4.0, non-commercial — see `config/jarvis.yaml` and `LICENSES.md`). This is
stated in:

* the Settings field help text and the field tooltip,
* the Wake Word group note,
* this note,
* the README.

Users hear the new name in greetings/status/replies, but must still say
"hey jarvis" to wake the assistant.

### Voice Agent identity (spoken strings)

* One spoken greeting on window show: `"{name} here. How can I help?"`,
  synthesized with the existing Kokoro pipeline and played through the normal
  reply path. It is logged and fired once (`_greeting_shown`).
* On the AI Agent page, the page header is `"{name} · AI agent"`.
* A spoken agent request is answered with `"{name} here. {reply}"` before the
  existing TTS/playback path, so the voice and the text agree on identity.
* The chat assistant timestamp is the configured name, not "AI-OS".

The TTS voice is **not** changed by a rename: the name is text, and swapping
voices would be a separate, audible decision. `app.language` still selects
STT/TTS behaviour exactly as before.

### Pre-existing bug fixed while wiring this

`_ui_language()` called `i18n.normalize(None)` for an unset `app.ui_language`;
`normalize(None)` returns `"en"`, so the `or` short-circuited and the UI always
stayed English even when `app.language: hi_en`. It now treats an unset/blank
`ui_language` as "fall back to `app.language`". This is why the language
switch test was failing before this change.

---

## 2. AI Agent page

### Placement and language

Nav section MAIN, after Chat: `agent` / "AI Agent" (`nav.agent`,
`panel.agent`). The page has an intro, a header with the configured name, a
text input + Ask + Clear, a transcript/log, and two lists:

* **IT CAN TAKE** — six allowlisted actions with one-line descriptions.
* **NOT ENABLED** — four refused categories with the reason, visually dashed
  and dimmed.

Both lists are rebuilt on language change (`_render_agent_lists`), so `en` /
`hi_en` never drift.

### Allowlist (only these can run)

| Action | Target | Read-only | Notes |
| --- | --- | --- | --- |
| `launch_app` | app name / `.app` path | no | macOS `open -a`; Linux `xdg-open`/`open` |
| `open_url` | http/https URL | no | scheme allowlist; no `file:`/`javascript:`/`ftp:` |
| `open_file` | existing regular file | no | must exist and be a file; `~` expanded |
| `system_status` | — | yes | uptime, `df -h /`, battery (`pmset`), running apps/processes |
| `calendar_today` | — | yes | today's events via the configured calendar backend (Apple EventKit or fake fixtures) |
| `email_unread` | — | yes | UNSEEN count via IMAP read-only session, or fake fixtures |

`agent.ALLOWED` is the single registry the UI lists and the executor checks
against. Adding an action means adding a registry entry, a validator and a
intention — never a new free-form code path.

### Denylist and unknown input

Recognised but refused, each with its own line (shown in the UI and spoken):

* sending messages/calls/emails → `agent.disabled.send_message`
* purchases/orders/payments → `agent.disabled.purchase`
* permission/privacy/access/security changes → `agent.disabled.permissions`
* deleting/removing/erasing/uninstalling → `agent.disabled.delete`

The deny patterns are anchored to a leading verb, so `open notes_delete_me.txt`
is an open, not a deletion. Anything else that is not allowlisted returns
`agent.unknown` — a clear line, no guessing, no fallback to a plausible action.

### Confirmation gate (every action)

`DesktopWindow.agent_handle()` builds a `QMessageBox` titled "Confirm action"
with:

* the exact `what` text for that action, including the target
  (e.g. `Launch the app "Safari".`);
* a second line: "Read-only: this only reads local state…" or
  "This launches or opens something on this Mac…";
* **Run** (accept) and **Cancel** (reject), with Cancel default and the dialog
  non-destructive by construction.

Execution happens only after `clickedButton() is run_button`. Every outcome is
logged: declined, confirmed, invalid target, denied, unknown, and the result
(lines or error). The agent log panel shows the same turn with timestamps.

This is the safety property the tests pin: with the dialog answering Cancel,
`execute_logged` is never called; with Run, it is called once with the parsed
target, and the log contains the confirm/outcome lines.

### Execution safety details

* No shell: `subprocess.run([...])` with an argv list (`agent._run`).
* URL targets must parse with scheme `http`/`https` and a non-empty host.
* File targets must exist and be regular files; NUL/line-break characters are
  rejected; the resolved path is what gets opened.
* App names cannot start with `-` (option injection) or contain control
  characters, and are length-capped.
* Read-only actions cannot write: status is subprocess reads, calendar is a
  read-only backend query, mail is a read-only `UNSEEN` search.
* Failures return a `Result(ok=False, detail=...)` with a short human line and
  no traceback; unexpected exceptions are caught at the action boundary.

### Mail: one small additive change

`mail.EmailBackend` gained an abstract `unread_count()`; `FakeEmailBackend`
counts fixtures (all unread) and `ImapEmailBackend` runs
`UID SEARCH UNSEEN` inside the existing read-only session — no `BODY` fetch, no
flag changes, mailbox stays `readonly=True`. The credential handling, scrubbing
and logout are the existing ones. This is the only way the unread count can be
read without adding a write path.

### Voice

On the AI Agent page, a completed voice turn routes through the same
`agent_handle()` (same confirmation, same logging) instead of the LLM; the
spoken reply is `"{name} here. {reply}"`. On other panels the pipeline is
unchanged. No voice pipeline rework.

### Explicitly not enabled / not in this pass

* Sending messages, emails or calls; purchases/orders/payments; permission or
  privacy changes; deleting anything — refused with a specific line, and not
  implemented anywhere in the agent module.
* Multi-step actions, chaining, scheduling, background agents, writes to
  files/mail/calendar/settings, and anything requiring a model decision about
  permission. The LLM is never asked whether an action is allowed.
* Renaming the wake word (needs a new model, see above).
* Rebuilding the voice pipeline; the page is text-first with a thin voice hook.

### Known limitations / honest gaps

* Intent parsing is pattern-based, so paraphrases it does not know return the
  clear "not enabled/unknown" line rather than a wrong action. That is
  deliberate (fail closed), but it means coverage is not LLM-wide.
* `launch_app`/`open_url`/`open_file` use the macOS `open` command; Linux uses
  `xdg-open` when present, otherwise a clean error. Other macOS behaviours
  (e.g. licensing/permissions dialogs) are the OS's.
* Calendar "today" needs the calendar permission granted in System Settings;
  without it the action returns a clean failure line. Email needs an app
  password in the configured env var; otherwise it says mail is unavailable.
* The confirmation dialog is modal: a voice turn waits for the answer (the
  turn watchdog still applies at 60 s).
* The in-UI agent log is a view; the durable audit is `app.log`/`voice.log`
  (lines include the action id and target, not secrets).
* No undo: opening an app/URL/file is not reversible by design; there is no
  delete/rename/write path to undo.

---

## 3. Tests (all offline/offscreen)

New:

* `tests/test_agent.py` (47): catalog parity for every action/disabled key,
  routing allow/deny/unknown, anchored deny vs filenames, target validation
  (URL scheme, existing regular file, option injection), argv construction
  without a shell, refused unlisted actions, failure reporting,
  `execute_logged` audit lines, system status parsing, calendar/email disabled
  paths.
* `tests/test_desktop_qt.py` additions: 11 panels including agent; name default
  in title/brand/greeting/placeholder; rename applies UI + LLM prompt; name
  field validation and override write; agent page lists (6 allowed / 4
  disabled); denied/unknown never execute; confirmation gate (Cancel does not
  execute and logs, Run executes once with the parsed target); system status
  runs; voice turn on the agent page uses the agent, not the LLM; spoken agent
  reply and greeting/header use the configured name.
* `tests/test_settings.py`: name field present, invalid values refused without
  writing, valid value written/merged/reset, default Jarvis when absent.
* `tests/test_i18n.py`: stale Hindi-voice assertions updated to the committed
  behaviour (English Kokoro voice for Latin-script Hinglish, Hinglish reply
  instruction); new catalog keys required; name not hardcoded in the catalog;
  prompt follows `app.name`; wake word still `hey_jarvis_v0.1`.

Also fixed: `_ui_language()` falling back to English when `ui_language` is
unset (the language-switch test was failing before this change).

Run: `.venv/bin/pytest -q` (full suite), or the focused files above.

---

## 4. Screenshots

`docs/ui/agent.png` — AI Agent page (input primed, both lists, name in header).
`docs/ui/settings-name.png` — Settings filtered to the Assistant name field,
with the override set to `Mira`, showing the wake-word limitation in the help
text.

Captured offscreen with
`QT_QPA_PLATFORM=offscreen .venv/bin/python -u scripts/capture_ui.py`
(QWidget.grab(), no browser, no web view; the script exits with `os._exit`
because the mic autodetect thread aborts normal interpreter cleanup).

---

## 5. Rollout / refresh

Mira refreshes the runtime copy with the checkout's own installer (this does
not modify `/Applications/AI-OS.app`, which is not touched here):

```
./"Install AI-OS.command" --refresh
```

Then launch AI-OS, open Settings → General, optionally set Assistant name to
e.g. `Mira`, and open the AI Agent page. Logs: `~/AI-OS/app/out/app.log` and
`voice.log`.

---

## 6. Notes for reviewers

* The name is display/identity text, not a security principal: it does not
  change permissions, the wake word, or the LLM's tool policy (there is no
  tool policy in this build; the agent allowlist is the only action gate).
* The agent page is deliberately narrow: one target per request, read-only by
  default, confirm before run, log everything. Broadening it should be a new
  change set with its own deny/allow tests.
* No new dependencies were added (stdlib + PySide6 + existing calendar/mail
  modules), so the OSS-only rule and `requirements.lock` are unchanged.