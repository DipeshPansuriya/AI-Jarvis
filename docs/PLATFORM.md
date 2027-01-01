# Platform layer: skills, presets, schedules, eval

This is the OpenJarvis-style platform surface added on `gap/platform`:

1. **Skills** - catalog + install/sync/import/use (agentskills.io),
2. **Presets** - five starter configs via `jarvis init --preset`/UI,
3. **Scheduled/continuous agents** - cron/interval jobs with persistent SQLite
   state, run/cancel, fake-clock tests,
4. **Local-first eval** - accuracy plus latency, cost ($), energy/FLOPs.

Everything is local and stdlib-only (plus PyYAML already a dependency). The
test suites use fixtures, a fake clock and synthetic agents: no network, no
model downloads, no live paid calls.

---

## 1. Skills (agentskills.io)

### Format

A skill is a directory with `SKILL.md`:

```markdown
---
name: pdf
description: Extract text from PDFs
version: 1.2
metadata: {category: files}
---

Use the scripts in `scripts/` to extract text. ...

Resources:
- scripts/extract.py
```

Required frontmatter: `name` (1-64 chars, letters/digits/`.`/`-`/`_`) and
`description`. Optional `version` and arbitrary `metadata`. Everything below
the frontmatter is the instruction body. `scripts/`, `references/` and
`assets/` are optional resources; scripts can be run by the agent (or by
`jarvis skills use`) with an argv list, never a shell string.

Optional `requires:` (row 2386) gates a skill on its environment. Env vars are
checked by NAME only (the value is never read into output):

```yaml
requires:
  bins: [ffmpeg]            # on PATH
  env: [GEMINI_API_KEY]     # set and non-empty
  config: [mcp.enabled]     # dotted key present and truthy in the app config
  os: [macos]               # macos|linux|windows
```

(`["bin:git", "env:NAME", "config:a.b", "os:linux"]` and the OpenClaw nesting
`metadata.openclaw.requires` are read too.) A skill with unmet requirements is
listed as `needs binary ffmpeg, env var GEMINI_API_KEY` and is hidden from the
agent; `jarvis skills enable` refuses it. Note: YAML 1.1 reads a bare `on` key as
`true`, so avoid config keys named `on`/`off`/`yes`/`no`.

Layouts supported: a single skill, a tree of skills (`skills/<name>/SKILL.md`,
Hermes-style `~/.hermes/skills/...`), or a repo root containing either. A
folder with a malformed `SKILL.md` is skipped and reported, not fatal.

### Catalog and install/sync/import

```bash
export JARVIS_SKILLS_DIR=~/.jarvis/skills     # default

jarvis skills list                     # installed skills + resource counts
jarvis skills list --search pdf        # substring/token search
jarvis skills show pdf                 # frontmatter + instructions + resources
jarvis skills install ./some/repo      # copy every skill in the tree (conflict: skip)
jarvis skills install git@github.com:org/skills.git   # shallow clone into the cache
jarvis skills import ~/Downloads/hermes-skills  # SAFE import (disabled until enabled), see below; was an alias for install (tree import)
jarvis skills sync ./source            # make the root match the source (overwrite)
jarvis skills sync ./source --prune    # ...and remove local skills absent from source
jarvis skills use pdf                  # print instructions
jarvis skills use pdf --script scripts/extract.py --args file.pdf
```

`install` defaults to `--conflict skip` (never clobbers local edits);
`sync` defaults to `overwrite` because the source is explicitly the source of
truth. Both report added/updated/unchanged/removed/skipped. `install` and
`sync` never mutate the source. Git URLs are cloned shallowly into
`$JARVIS_SKILL_CACHE` (default `~/.jarvis/skills-cache`) and reused when
present.

`install`/`sync` of a Hermes install (~150 skills) or an OpenClaw tree (~13.7k in
a full checkout) is a tree scan: every `SKILL.md` becomes a skill, deduped by
name (the first root wins; duplicates are listed in the catalog/JSON). They are
the trusted path (your own folders); `install`/`sync` never follow symlinks when
copying. Third-party skills use `import` below.

### Safe import of third-party skills (`jarvis skills import`)

`install`/`sync` are for skills you wrote or trust. Anything from someone else
(Hermes, OpenClaw, a zip from the web) uses `import`:

```bash
jarvis skills import ~/Downloads/some-skill.zip --dry-run   # risk report only, nothing written
jarvis skills import hermes:arxiv --dry-run                 # looked up in ~/.hermes/skills (or skills.sources.hermes.dir)
jarvis skills import openclaw:alice/pdf-tools               # ~/.openclaw/skills or skills.sources.openclaw.dir
jarvis skills import ./tree --accept-risk                   # medium/high risk needs this, after reading the report
jarvis skills enable pdf-tools [--allow-scripts]            # imported skills start DISABLED
jarvis skills disable pdf-tools
```

* **Sources**: a folder, a local `.zip`, `file://`, `hermes:<name>` /
  `openclaw:<owner>/<name>` (local installs first, any depth, `owner/name` when
  the name is not unique; the layouts were read from the Hermes install on this
  Mac and the OpenJarvis cross-check, not from a live registry), and an https
  `.zip` URL. Fetching is OFF until the host is in `skills.import_allowed_hosts`
  (config); it uses the SSRF-guarded `HttpFetcher` (https, port 443, no
  redirects, all addresses must be public). `skills.sources.<name>.url_template`
  (with `{name}`) lets a named source fetch a zip from an allowlisted host. Git
  clone is not used by `import`.
* **Confinement**: every file goes through a confined copier into a private
  staging folder first: no symlinks, `..`, absolute paths, drive letters,
  backslashes or special files (zip-slip refused); caps (200 files, 1 MiB a file,
  5 MiB a skill, 200 skills, 5000 archive members, 50 MiB unpacked, 20 MiB
  download; tune with `skills.import_limits`); allowed types only (text, code,
  png/jpg/gif/webp, LICENSE/README); hidden files dropped; execute bits dropped;
  YAML aliases refused. Nothing is executed or imported as code.
* **Scan** (`skill_scan.py`, no external tool): shell exec, process spawn,
  network calls, base64/hex obfuscation, credential and `.env` reads,
  prompt-injection phrases, invisible text, path escapes. Report is
  low/medium/high with reasons; excerpts redact key-like strings. A clean scan
  is a tripwire, not a guarantee.
* **State**: `<skills root>/.skills-state.json` (0600, outside the skill folder)
  holds source label, sha256 content hash, risk, enabled and scripts flags. A
  skill with no entry is yours and stays enabled. An imported skill whose files
  change after import is switched off ("changed since import"); a corrupt state
  file disables every skill in that folder (fails closed).
* Imported skill text is labelled untrusted when loaded; its scripts need
  `enable --allow-scripts`.

### Agent use and UI

The agent loop gets two tools when skills are enabled (`skills.enabled`,
default true; `skills.dir` / `skills.extra_dirs` choose the roots):

* `list_skills` - every installed skill and description
* `use_skill` {name, script?, args?} - load instructions, or run a script

`jarvis ui` -> **Platform** panel (Skills tab) shows the catalog, resource
counts, roots and each skill's instructions. The same panel's Presets/Schedules
tabs cover the rest of this document. The CLI is authoritative for writes
(install/sync); the UI installs presets and runs/cancels jobs.

Security notes: skill scripts run with the invoking user's privileges, with an
argv list (no shell interpolation) and a configurable timeout; `use_skill`
refuses paths that escape the skill directory. Installing a skill is an
explicit act - the catalog never executes anything on discovery.

---

## 2. Presets

Five presets are defined in `src/jarvis/presets.py` and validated end-to-end
against the normal config loader:

| preset | what it is | jobs |
| --- | --- | --- |
| `morning-digest-mac` | spoken 07:30 digest: email + calendar + health + news | `morning-digest` (digest runner) |
| `deep-research` | research prompt, tools+memory, daily findings saved | `daily-research` (llm) |
| `code-assistant` | coding prompt, sandboxed file tools, daily review | `daily-review` (llm) |
| `scheduled-monitor` | lightweight, TTS on, recurring checks | `disk-check` (every 6h), `inbox-check` (every 30m) |
| `chat-simple` | minimal chat: no tools, no memory, no jobs | - |

```bash
jarvis presets list
jarvis presets show morning-digest-mac
jarvis init --preset chat-simple --out ~/.jarvis/chat-simple.yaml
jarvis init --preset morning-digest-mac            # writes config/presets/morning-digest-mac.yaml
jarvis run --config config/presets/morning-digest-mac.yaml
jarvis ui --config config/presets/morning-digest-mac.yaml   # Platform > Presets > Install
```

`init` deep-merges the preset overlay onto the shipped `config/jarvis.yaml`,
validates the result with the normal config loader, and writes a standalone YAML
with a generated-by header. It refuses to overwrite unless `--force`; a preset
that would produce an invalid config fails before writing anything.

The web UI's Presets tab lists them, shows whether the default
`config/presets/<name>.yaml` exists, and installs one (writing that file; the
request can include a `path` and `force`).

### The digest preset's channels

`morning-digest-mac` enables the read-only **email** and **calendar** backends
with fixtures (2 messages, 1 event) and declares `digest.channels:
[email, calendar, health, news]`, `digest.tts: true`, and a `morning-digest`
job using the `digest` runner at `daily 07:30`. The runner assembles a plain
text brief from:

* email: unread count + 5 recent subjects/senders (`list_recent`, read-only,
  no send, no \Seen marking),
* calendar: events from local midnight today through the next 7 days,
* health: `~/.jarvis/digest/health.txt` (local text; missing = "not configured"),
* news: `~/.jarvis/digest/news.txt` (same),
* the configured `digest.prompt` as the brief instruction.

Swap the fake fixtures for `email.backend: imap` (host/username/password_env)
or `calendar.backend: apple` for real data. Nothing sends mail or writes to
the calendar; health/news are local files, so the preset works offline.

---

## 3. Scheduled/continuous agents

Config (`schedules:` section; presets can declare jobs):

```yaml
schedules:
  enabled: true
  db_path: ~/.jarvis/scheduler.db
  outbox_dir: ~/.jarvis/scheduler/outbox
  timezone: local                    # optional default for declared jobs (local = this Mac, or e.g. Asia/Kolkata)
  jobs:
    - name: morning-digest
      schedule: "daily 07:30"        # cron "0 7 * * *" or "every 30 minutes" also work
      runner: digest                 # llm | digest
      channels: [console, file, memory, tts]
      prompt: "Build the morning digest..."
      # model_profile: splash        # optional, for runner: llm
      # tz: Asia/Kolkata             # time zone of the wall clock (default: local for new jobs)
      # missed: run_once             # skip | run_once | run_all:3  (default: run_once for digest, else skip)
      # retries: 2                   # extra tries after a failure (default 2); backoff_s: 60 doubles each try
```

State is SQLite (`jobs` + `runs`): enabled flag, next_run_at (always stored in UTC), last run/status/error,
run_count, and full run output/error/duration. Jobs and history survive restarts, and an older database is
upgraded in place on first open.

### Time zones and daylight saving

* `tz` is the zone of the wall clock: `local` (this Mac, follows you when you travel), an IANA name such as
  `Asia/Kolkata`, or `UTC`. Jobs saved before this change have no zone and keep running on UTC, exactly as before.
  New jobs (CLI, UI, the `add_schedule` tool, declared jobs) default to `local`, so `daily 07:30` means 07:30 on your clock.
* Spring forward: a time that does not exist (02:30) runs once, at the shifted time (03:30). Fall back: a fixed time in
  the repeated hour (01:30) runs once, the first time; an every-hour job runs in both. `every N minutes/hours` counts
  elapsed time and ignores the zone. There is no random jitter anywhere.
* A clock that is set backwards cannot strand a job: a stored next run later than the legitimate next slot is pulled in.

### One run at a time, and what happens after sleep

* A job never overlaps itself. A run takes a lock in the database (so it works across the daemon, `schedule run` and the
  UI); a second start is skipped with the reason `already running`. A lock left by a crash is broken after an hour.
* After the Mac sleeps or the daemon is down, every due job runs at most once per tick (never a burst), and the next run
  is scheduled from completion time.
* `missed` says what to do with slots that passed while nothing was running (older than 5 minutes):
  `skip` (drop them; history shows a `missed` row), `run_once` (one late run), `run_all:N` (the most recent N, one after
  the other; older ones are noted, and a failure stops the loop). New digest jobs default to `run_once`, other new jobs
  to `skip`. Jobs saved before this change keep their old behaviour (one late run when overdue). Resuming a paused job
  starts from now, so a long pause is never a "missed" slot.

### Retries and failure notices

A failed run is retried up to `max_attempts` (`retries` + 1) with exponential back-off (60 s, 120 s, 240 s, capped at one
hour, never past the next regular slot). After the last try fails there is ONE calm notice through the proactive layer
(`proactive.enabled: true`; switch off with `proactive.alerts.job_failures: false`): scrubbed text, never spoken, held
until quiet hours end, with the alert cool-down and daily cap, so it can never loop. With the proactive layer off the
failure is still in the run history and the Schedules list.

### Say it in words

```bash
jarvis schedule parse 'every weekday at 9'        # shows how it is understood, saves nothing
jarvis schedule add --name inbox --when 'roz subah 8 baje' --prompt 'Check the inbox' --yes
jarvis schedule add --name x --when 'on the 1st of every month' --prompt '...' --preview
```

`--when` understands: `every weekday at 9`, `weekdays at 9:30am`, `every monday and friday at 7`, `daily 07:30`,
`every 2 hours`, `every half hour`, `every 2 weeks`, `on the 1st of every month`, `every morning`, and Hindi/Hinglish
such as `roz subah 8 baje`, `har somvar shaam 6 baje`, `har 2 ghante`, `har mahine ki 1 tarikh`, plus a few Devanagari
words. It prints a plain echo ("Every weekday at 9:00 AM (your local time)") and any assumption it made ("No time given:
using 9:00 AM"); it refuses what is unclear (a one-time "tomorrow at 9" belongs to reminders; "every week" needs a day;
more than once a minute is refused) instead of guessing. Without `--yes` (or `--preview`) a script is refused, and a
terminal asks. The voice/chat tool `add_schedule` cannot confirm for itself (row 2417): the app shows a yes/no window with the plain
schedule, the local model profile, the channels and the estimated runs per day, and with no window nothing is saved. A job
the assistant makes is marked `source=model` and the scheduler boxes it in: at most one run per 15 minutes, a daily run cap
(`schedules.model_job_daily_cap`, default 24), a run limit (`schedules.model_job_max_runs`, default 100, then it turns
itself off), a local model only (a remote, paid or `:cloud` profile is refused at save and again at run time), output to a
file, and speech only when the window said "SPEAK ALOUD". Code: `src/jarvis/schedule_parse.py`, `src/jarvis/tools_schedule.py`.

### Commands

```bash
jarvis schedule add --name inbox --schedule 'every 30 minutes' \
  --prompt 'Check the inbox unread count' --channels console,file --runner llm
jarvis schedule add ... --tz Asia/Kolkata --missed run_all:3 --retries 2 --backoff 60
jarvis schedule list
jarvis schedule status inbox            # state, plain-English when, catch-up policy + recent runs
jarvis schedule run inbox              # run now (uses the configured runner)
jarvis schedule cancel inbox           # pause (kept for audit)
jarvis schedule enable inbox           # resume (starts from now)
jarvis schedule delete inbox           # remove the job and its history
jarvis schedule daemon --interval 30    # foreground loop; Ctrl-C stops
jarvis schedule daemon --once           # one tick (cron/CI friendly)
```

`runner: llm` calls the configured LLM profile (local Ollama/Splash by default;
no hosted/paid model is assumed). `runner: digest` is the read-only morning
digest described above. Channels: `console` (stdout), `file` (JSONL outbox),
`memory` (same `MemoryService.remember` as the voice loop: appends MEMORY.md
and indexes the FTS5 row), `tts` (writes a wav via the configured TTS stage;
in the UI, a temp file). A channel failure is recorded per run, not fatal.

### Settings > Schedules (the screen)

Settings has a Schedules panel (English and Hindi + English): a list with name, plain-English "when", next run and last
result; Add (type the time in words, see the echo, then Save), Pause/Resume, Run now (on a worker thread), Delete with a
30-second Undo, and the last 10 runs of the selected job with what each said or why it failed. Jobs declared in the config
come back at the next start if deleted; pause those instead. Code: `src/jarvis/ui/schedules_panel.py`.

### Start it at login (the service)

The scheduler only runs while `jarvis schedule daemon` runs. To start it at every login as a launchd LaunchAgent:

```bash
jarvis service preview                       # prints the exact plist and commands; changes nothing
jarvis service install --yes-i-approve       # writes ~/Library/LaunchAgents/com.jarvis.scheduler.plist and loads it
jarvis service status
jarvis service uninstall --yes-i-approve     # stops it and deletes the plist
```

The plist runs `<project>/.venv/bin/python -m jarvis schedule daemon --config <project>/config/jarvis.yaml --interval 30`
with `RunAtLoad` and `KeepAlive`, logs to `~/.jarvis/logs/scheduler.{out,err}.log`, and holds NO secret: its environment
is only PATH, HOME and PYTHONUNBUFFERED. A job that needs a key reads it by name the way the app does (the preview lists
those names). `install` and `uninstall` refuse without `--yes-i-approve` and print the path and the change first. Nothing
is installed by default and the tests use a fake launchctl.

The scheduler is a library too: `ScheduleStore` + `Scheduler` + an injected
`Clock`/`Runner` (see `tests/test_scheduler*.py`), which is how the fake-clock
tests run without sleeping.

---

## 4. Local-first eval

`jarvis eval` runs a tasks file through an agent and reports accuracy plus
latency, cost ($) and energy/FLOPs as first-class metrics.

```bash
jarvis eval                                            # synthetic benchmark, text table
jarvis eval --json --out /tmp/report.json
jarvis eval --tasks my.yaml --input-price-per-1k 0.5 --output-price-per-1k 1.5
jarvis eval --fail-under 0.9                            # exit 1 below a threshold
jarvis eval --agent module:my_pkg:my_agent_callable
```

Tasks YAML:

```yaml
tasks:
  - id: greeting
    prompt: "Say hello."
    expect: "hello"          # contains (newline/| separates multiple terms)
    match: contains          # contains | exact | regex | json
    tags: [basic]
    fake_reply: "Hello!"     # used by the built-in fake agent
```

Metrics in the report (JSON and text):

* **accuracy** - passed/total; agent errors and exceptions count as failures
* **latency** - per-task ms, p50/p95/max and total (nearest-rank percentiles)
* **cost** - `(input_tokens/1000 * input_price) + (output_tokens/1000 * output_price)`
  in USD; default prices are 0 (local models), pass flags or
  `--pricing-source` to model a paid API. Agents should report token counts;
  when they don't, whitespace counts are used and the report is still explicit
  about the number it used per task.
* **energy/FLOPs** - estimated with a documented model:
  `FLOPs = 2 * params * (input_tokens + output_tokens)` (forward pass) and
  `energy_J = FLOPs * joules_per_flop` (default 7e9 params, 1e-12 J/FLOP).
  `--params` / `--j-per-flop` override them. These are order-of-magnitude
  estimates from token counts, not measurements; the report labels them as such.

Agents: `--agent fake` (deterministic, uses `fake_reply`) or
`--agent module:<module>:<callable>` where the callable takes an `EvalTask` and
returns text or `AgentOutput(text, input_tokens, output_tokens, error)`.
`benchmarks/eval/synthetic_tasks.yaml` is a self-contained 8-task file (5 pass
/ 3 fail with the fake agent) that exercises every check kind and the metric
math.

Known limits: the harness measures the agent callable you give it (tool loops,
retries and latency inside a real agent loop belong in that callable or a
future wrapper); energy/FLOPs are estimates; cost depends entirely on the
prices/token counts you supply. There is no network or model download in
`jarvis eval` itself.

---

## Running the tests

```bash
python3 -m pytest tests/test_skills.py tests/test_presets.py \
  tests/test_scheduler.py tests/test_agent_eval.py tests/test_webui_platform.py -q
```

New suites use tmp_path fixtures, `FakeClock` (scheduler), synthetic YAML tasks
and fake agents, and a loopback UI server with a temp config. They do not need
network, models or keys. Full suite (all tests) is the broad check; note that
some pre-existing CLI tests assume no user config override
(`JARVIS_USER_CONFIG` pointing at a missing file makes them hermetic).