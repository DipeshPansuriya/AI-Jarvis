# P3-13 (B-10): opt-in calendar write-back

Status: implemented behind a flag, fake-EventKit tested. Live EventKit writes
are implemented but not exercised on a real calendar in this lane.

## What ships

* `calendar.add_event: false` (default OFF). The Settings > Calendar group has
  an "Allow creating events" switch for the same key.
* When the flag is ON, the tool registry gains two tools:
  * `calendar_add_event(title, start, end?, calendar?, location?, notes?, all_day?)`
  * `undo_calendar_add()` - removes the newest event this process created.
* When the flag is OFF neither tool exists, so the model cannot see or call a
  write path. The shipped config keeps it OFF.

## Security gates (all fail closed)

1. **Separate interface.** `CalendarBackend` still has no write methods; the
   writer lives in `CalendarWriteBackend` (`create_event` / `delete_event`).
   A read-only install cannot write even by mistake.
2. **Policy flag.** `CalendarManager.add_event` refuses unless the manager was
   built with `add_event_enabled=True`. `build_calendar_backend` copies the
   config flag; a manager built by hand defaults to the backend flag (absent =
   false).
3. **UI confirmation only.** The handler reads `registry.confirm(action,
   detail)` at call time. There is no `confirmed` argument in the schema or the
   function signature, and only the literal `True` from the callback counts.
   No callback, a callback that raises, or any other return value creates
   nothing. The desktop app wires this to its existing on-screen OK dialog
   (`_tool_confirm`); the voice/CLI path without a dialog refuses.
4. **No permission prompt.** `AppleCalendarBackend.create_event/delete_event`
   call `_ensure_access(..., allow_prompt=False)`, and the manager resolves the
   write target through `calendar_list_for_write()` (also no prompt). If
   Calendar access is not already granted they return a clean `CalendarError`;
   they never call `requestFullAccessToEventsWithCompletion_` mid-turn. Tests
   use a stub EventKit module and never touch the real permission prompt.
5. **Allowlist + writable calendar.** The manager resolves the target calendar
   through the existing allowlist/`default_calendar` logic and refuses unknown
   or read-only calendars before the dialog is shown. EventKit is asked to save
   only after approval.
6. **Undo entry.** Each successful create records `CalendarUndoEntry(event_id,
   title, calendar, start, created_at)` on the manager. `undo_calendar_add` is
   LIFO, one shot, capped at `MAX_UNDO_ENTRIES` (20), process-local, and can
   only remove ids this process created; the model never supplies an id.
7. **Untrusted text.** Titles/notes/locations from the model or an event are
   plain data. The tool layer strips control characters, caps lengths
   (title 200 / location 200 / notes 2000), scans with
   `untrusted.scan_for_injection` and wraps every event-text result with
   `untrusted.mark_untrusted` (read tools too). A flagged pattern is logged as
   labels only, never the matched text.

## EventKit write call

On the stub (and in the real binding path):

1. `EKEventStore.alloc().init()`, status check with prompting disabled.
2. Resolve the calendar from `calendarsForEntityType_`, refuse `isMutable` false.
3. `EKEvent.eventWithEventStore_(store)`, set title/calendar/start/end/allDay/
   location/notes, then `saveEvent_span_error_` with `EKSpanThisEvent`.
4. Undo uses `eventWithIdentifier_` + `removeEvent_span_error_`.

`_span_call` tries the explicit `(event, span, None)` form first and falls back
to the two-argument PyObjC out-parameter form.

## Deliberately deferred

* Real Calendar access grant and a live create/delete run: D-09 (permission);
  tests and this lane use a stub EventKit only.
* Recurring events, attendees, alarms, attachments, time-zone overrides.
* Editing arbitrary events, deleting events Jarvis did not create in this
  process, and a persistent undo across restarts.
* Linking a task's `linked_reminder_id` to a calendar event (K2 keeps them
  separate).

## Tests

`tests/test_calendar_add_event.py` covers the flag, the tool surface, the
no-`confirmed` schema, no dialog / false / non-True / crashing dialog, preview,
allowlist and read-only refusal, LIFO undo + cap, untrusted wrapping, config
defaults/validation, the Settings field, the claim-honesty hook, and the Apple
write/undo path through a stub EventKit (including "never prompts").
