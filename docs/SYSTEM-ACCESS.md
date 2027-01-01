# System access by command (row 2401, lane K5)

"Access the system as per my command", in five tiers. Each tier is its own switch under `system_access:` in
`config/jarvis.yaml` (or Settings > System access), and every default is the cautious one.

| Tier | Switch (default) | What Jarvis may do | Asks first? | Undo |
|---|---|---|---|---|
| 0 Read | `read: true` | system info (CPU, memory, disk, battery, uptime, network + Wi-Fi name, OS), open apps, busiest processes (names + pids), file info inside approved folders | no | n/a |
| 1 Reversible | `reversible: true` | open / focus / minimise an app, volume, mute, brightness, dark mode, Focus status, lock screen | lock screen only | yes (shared Undo button) |
| 2 Files | `files: true`, but OFF until `folders` has a valid entry | list, read, copy, move, rename, make folder, zip, unzip, move to Trash (Finder), only inside approved folders | every change, exact paths shown | move back, put back from Trash, or Trash the copy |
| 3 Commands | `commands: false` | run an allowlisted macOS Shortcut; run a config command template | every run (templates marked `read_only: true` run without asking) | no |
| 4 Shell | `allow_arbitrary_shell: false` | one command line of an allowlisted read-mostly program, no shell | every command, exact resolved text shown | no |

Documents and Desktop are NOT approved by default. Add folders in Settings or `system_access.folders`
(for example `["~/Downloads"]`). Never `/`, the home folder itself, `~/.ssh`, `~/Library`, `~/.jarvis`, `~/.config`.

## How a request is decided

Every action goes through one function, `system_access.authorize(action, cfg)`, which returns `allow`, `confirm`
or `deny` with a plain reason. Order: unknown action or wrong tier is denied; a switched-off tier is denied; Tier 2
with no approved folder is denied; a Shortcut not on the list is denied; a command that breaks the shell allowlist or deny list
is denied (a program not on `shell_allowed_programs`, a wrapper, an interpreter, a dangerous target). Only then does an allowed action run, or a confirm action show its dialog.

* **The model can never say yes for itself.** There is no `confirmed` argument anywhere. A yes comes only from the
  Settings dialog (or the `jarvis system` terminal prompt). With no dialog connected, nothing mutating runs. The CLI
  has no `--yes`; with no interactive terminal it refuses. A kill-switch press while a dialog is open cancels it.
* After the yes, the plan is checked again (source, destination and approved folder must be the same files); if
  anything changed, nothing is done.
* Tier 2-4 changes (and the undo of a file change) write an audit "intent" record first (refused if the log cannot be written), hold the acting lock
  (one actor at a time, otherwise `busy: <who>`), do the work, then write a "result" record.
* Results use the shared words: verified / unverified / failed / cancelled. A command that exits 0 is "unverified":
  nothing can see what it changed.

## Files (Tier 2)

* Paths are checked with realpath on the parent, a same-directory test (inode) against the approved folder (so
  case, Unicode forms and a sibling like `/approved-evil` cannot fool it), and a refusal of control/format
  characters, lookalike dots and `~user`. A symlink is never followed out; moving/renaming/trashing acts on the link.
* Nothing is overwritten or hard-deleted. "Delete" is the Finder Trash. Secret-looking files (`.env`, `id_rsa`,
  `*.pem`, `*.key`, keychains) are never read, copied or zipped. Links are never copied or zipped.
* Caps: entries listed, bytes read, files and bytes to copy/zip, unzip size and compression ratio (`system_access.limits`).
  Zip-slip, absolute names, backslashes, link members and names that collide on a case-insensitive disk are refused
  before the first byte is written.
* File text goes to the model scrubbed and marked as untrusted data.

## Commands (Tier 3) and shell (Tier 4)

* Templates: `name`, `argv` (a list, never a shell line), `params`, `cwd`, `timeout_s`, `max_output`, `read_only`.
  A placeholder is a whole argument (`"{folder}"`), typed: `int` (range), `choice`, `word`, `path` (must be inside an
  approved folder), `text` (short). A value that starts with `-` is refused for every type except int/choice.
* **Tier 4 is an allowlist of programs, not a deny list** (row 2416, review R2). Only programs named in
  `system_access.shell_allowed_programs` run. The default is read-mostly: `ls cat head tail wc grep find stat file du
  df date uptime whoami pwd echo sort uniq which ps top lsof sw_vers system_profiler networksetup defaults git hostname
  uname id groups basename dirname realpath readlink diff cmp shasum md5 cut mdls mdfind vm_stat ioreg pmset diskutil
  sysctl ifconfig plutil who w cal`. Mutating tools (`rm`, `mv`, `cp`, `touch`, `mkdir`, `chmod`, `tee` ...) are not on
  it: make them command templates (Tier 3). Several programs also have an argument check: `find` refuses
  `-exec -execdir -ok -okdir -delete -fprint*`; `ps` refuses the environment flags (`e`/`E`); `top` needs `-l N`;
  `git` allows only `status log diff show rev-parse ls-files blame describe shortlog ls-tree cat-file grep` with no
  `-c`/`-C`/`--output`/`--ext-diff`; `defaults` only `read read-type domains find`; `networksetup` only `-get*`/`-list*`;
  `sort` refuses `-o`; `uniq` takes one file; readers (`cat`, `grep` ...) never open key/password files or `~/.jarvis`.
  With `allow_network_commands: true` the read-only diagnostics `curl ping dig nslookup host whois traceroute` also
  work (`curl` may not write files or send data).
* Never run in Tier 4 even if you list them: shells (`sh bash zsh ...`), `sudo su doas`, exec wrappers (`env arch
  taskpolicy script nohup nice time timeout xargs command exec builtin eval ...`), interpreters and editors (`python*
  perl ruby node php osascript sed tee ...`), `launchctl security shutdown reboot` and our own `jarvis` CLI. A line is
  one command: a pipe, `;`, `&&`, `||`, `&`, a redirect or `$(...)` is refused (there is no shell), and every part of
  such a line is still checked first so a wrapper hidden in a second command is named as the reason.
* The hard deny list also holds when you widen the allowlist: `rm -rf`/`chmod -R`/`chown -R`/`mv` of the root, a home
  or a top-level folder, and any `rm`/`chmod`/`chown`/`chgrp`/`chflags`/`mv`/`ln` target inside `/System /private /usr
  /Library /Applications /bin /sbin /etc /var /opt /dev /Volumes`. Targets are resolved with `realpath` against the
  folder the command really runs in, so `../..` and links into those folders count (`/private/tmp` and
  `/private/var/folders` stay usable). Also: `dd` to a device, `mkfs`, `diskutil erase*`, a fork bomb, `curl | sh`,
  administrator-privilege AppleScript. Network tools (`curl`, `ping` ...) need `allow_network_commands: true`.
* A program given by path must be in `/bin /usr/bin /usr/sbin /sbin /usr/local/bin /opt/homebrew/bin` unless its exact
  path is in `system_access.program_paths`. The dialog shows the RESOLVED path that will run.
* Runner: argv only (no shell), minimal environment (PATH, HOME, LANG, TMPDIR: no inherited secrets), own process
  group, stdin closed, timeout, output cap (a command that floods is stopped), scrubbed and capped output, registered
  with the kill switch (Esc Esc ends it: terminate, then kill).

## Audit log

`~/.jarvis/system-audit.jsonl` (folder 0700, file 0600), append-only, rotated at 1 MB into numbered files (`.1` newest ... `.5` oldest; `limits.audit_keep`, default 5, so history survives many rotations), secrets scrubbed,
values trimmed. One line per step: time, who (voice | cli | ui), tier, action, phase (intent | result | denied |
cancelled), a short args summary, outcome, detail. Every new line is hash-chained (it carries `prev`, the hash of the
line before it, and its own `hash`); `jarvis audit verify` checks the family (rotated files oldest first) and reports
the first broken line. Lines written before chaining stay readable and count as legacy. Show it with
`jarvis system audit` or Settings > System access.

## Ways in

* Voice (tools): `system_info`, `system_apps`, `system_top_processes`, `system_open_app`, `system_focus_app`,
  `system_minimise_app`, `system_volume_set`, `system_volume_change`, `system_mute`, `system_brightness_set`,
  `system_dark_mode`, `system_focus_status`, `system_lock_screen`, `system_undo`; with Tier 2 on: `fs_list`, `fs_read`,
  `fs_metadata`, `fs_copy`, `fs_move`, `fs_rename`, `fs_mkdir`, `fs_zip`, `fs_unzip`, `fs_trash`; with Tier 3 on:
  `shortcut_list`, `shortcut_run`, `command_templates`, `command_run`; with Tier 4 on: `shell_run`. Tools for a tier
  are registered when Jarvis starts, so turning Tier 2/3/4 on in Settings shows them to the voice after a restart.
  Only the status tools are read-only (remote channels such as Telegram get nothing that changes or reveals files).
* CLI: `jarvis system info|apps|top|run-template|audit|status`.
* Settings > System access: one switch per tier (shell asks an extra question), approved folders, Shortcuts allowlist,
  last 20 audit entries; English and Hinglish, accessible names.

## Not in this lane

Clicking or typing inside other apps (needs Accessibility and a separate yes), changing Wi-Fi power, sleeping the
Mac, installing anything. Honest limits: a local process with write access to an approved folder could still race a
swap between our check and the system call (mitigated by O_NOFOLLOW, O_EXCL and the re-check after the yes, not
eliminated); the Finder Trash needs Automation permission for Finder; lock screen puts the display to sleep and
only locks if macOS asks for the password on wake; the real process spawn path is covered only through an injected
fake, and the real Finder, osascript and `shortcuts` calls were never run (no real system was touched by tests).

Tests: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/test_system_*.py -q`.
