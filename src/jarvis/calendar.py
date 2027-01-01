"""Calendar layer (ADR phase 3, WP1: Apple EventKit read-only first).

One `CalendarBackend` interface, provider-specific adapters, and a
`FakeCalendarBackend` for tests and demos:

- `CalendarBackend` (ABC): `list_events` / `search_events` / `calendars`.
  There are **no write methods** in the interface, so a read-only
  install cannot create, update, or delete anything even by mistake
  (D2 default). The opt-in write path (P3-13) lives in a separate
  `CalendarWriteBackend` interface and is only reachable through the
  confirm-gated `calendar_add_event` tool.
- `FakeCalendarBackend`: deterministic fixtures, timezone-aware, used by
  the test suite and by `calendar.backend: fake`. It implements the
  write interface too so the confirmation/undo flow can be tested
  without EventKit.
- `AppleCalendarBackend`: PyObjC + EventKit. The read interface stays
  read-only; `CalendarWriteBackend.create_event`/`delete_event` exist
  only for `calendar.add_event: true`, never prompt for permission, and
  are exercised in tests through a stub EventKit module.
  It never touches Calendar's SQLite store.

Event text is untrusted data: titles/notes/locations are treated as
plain text and wrapped with `untrusted.mark_untrusted` before they enter
the LLM context. Nothing here interprets event text as instructions.
"""

import logging
import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

from .untrusted import mark_untrusted, scan_for_injection

log = logging.getLogger(__name__)

DEFAULT_RANGE_DAYS = 1

#: P3-13 caps for model/voice supplied event text. The title is refused
#: when it is too long; notes/location are cut at a word boundary.
MAX_TITLE_CHARS = 200
MAX_LOCATION_CHARS = 200
MAX_NOTES_CHARS = 2000
MAX_UNDO_ENTRIES = 20

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class CalendarError(RuntimeError):
    pass


@dataclass(frozen=True)
class CalendarEvent:
    """One calendar event, normalized across providers.

    `start`/`end` are timezone-aware datetimes (EventKit stores absolute
    NSDates; adapters convert with the event or local timezone). `tz` is
    the IANA name used for display, `all_day` means the event occupies
    whole days (end is exclusive, per EventKit semantics).
    """

    id: str
    title: str
    start: datetime
    end: datetime
    calendar: str = ""
    location: str = ""
    notes: str = ""
    all_day: bool = False
    tz: str = "UTC"
    calendar_id: str = ""

    def __post_init__(self):
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise ValueError("CalendarEvent start/end must be timezone-aware")
        if self.end < self.start:
            raise ValueError("CalendarEvent end is before start")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "calendar": self.calendar,
            "calendar_id": self.calendar_id,
            "location": self.location,
            "notes": self.notes,
            "all_day": self.all_day,
            "tz": self.tz,
        }

    def summary_line(self, notes_chars: int = 160) -> str:
        """One-line, context-sized rendering for the tool layer."""
        when = self.start.strftime("%Y-%m-%d %H:%M")
        if self.all_day:
            when = f"{self.start.strftime('%Y-%m-%d')} all-day"
        else:
            when += f"-{self.end.strftime('%H:%M')}"
        bits = [f"- {when} [{self.calendar or 'calendar'}] {self.title}"]
        if self.location:
            bits.append(f"@ {self.location}")
        if self.notes:
            note = " ".join(self.notes.split())
            if len(note) > notes_chars:
                note = note[: notes_chars - 1] + "…"
            bits.append(f"({note})")
        return " ".join(bits)


@dataclass
class CalendarQuery:
    start: datetime
    end: datetime
    calendar: str | None = None
    calendar_id: str | None = None
    limit: int = 50


@dataclass(frozen=True)
class CalendarInfo:
    """One calendar as enumerated from a backend (EventKit identifier included)."""

    id: str
    title: str
    source: str = ""
    type: str = ""
    read_only: bool = True

    def matches(self, selector: str) -> bool:
        key = selector.casefold()
        return self.id.casefold() == key or self.title.casefold() == key

    def label(self) -> str:
        if self.id and self.id != self.title:
            return f"{self.title} (id {self.id})"
        return self.title


# ---------- opt-in write path (P3-13, B-10) ----------


def _cap_text(text: str, limit: int) -> str:
    """Cut at a word boundary so the result is at most ``limit`` chars."""
    text = str(text or "")
    if len(text) <= limit:
        return text
    marker = " [...]"
    cut = text[: max(0, limit - len(marker))]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    cut = cut.rstrip()
    return (cut + marker) if cut else marker[:limit]


def clean_event_title(value, limit: int = MAX_TITLE_CHARS) -> str:
    """One-line title, control characters removed, refused when too long."""
    text = " ".join(_CONTROL_RE.sub(" ", str(value or "")).split())
    if not text:
        raise CalendarError("event title is required")
    if len(text) > limit:
        raise CalendarError(f"event title is too long (max {limit} characters)")
    return text


def clean_event_location(value) -> str:
    return _cap_text(" ".join(_CONTROL_RE.sub(" ", str(value or "")).split()), MAX_LOCATION_CHARS)


def clean_event_notes(value) -> str:
    text = str(value or "").replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_RE.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n")).strip()
    return _cap_text(text, MAX_NOTES_CHARS)


@dataclass(frozen=True)
class CalendarCreateRequest:
    """One event to create. All text is already cleaned by the tool layer."""

    title: str
    start: datetime
    end: datetime
    calendar: str = ""
    calendar_id: str = ""
    location: str = ""
    notes: str = ""
    all_day: bool = False
    tz: str = "UTC"

    def __post_init__(self):
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise ValueError("CalendarCreateRequest start/end must be timezone-aware")
        if self.end <= self.start:
            raise ValueError("CalendarCreateRequest end must be after start")
        if not str(self.title or "").strip():
            raise ValueError("CalendarCreateRequest title is required")


class CalendarWriteBackend(ABC):
    """Separate interface for the opt-in write path (never on `CalendarBackend`).

    Adapters implement it only where a write path exists. The manager still
    requires a `calendar.add_event: true` policy flag and the tool still
    requires an explicit UI confirmation before calling it.
    """

    @abstractmethod
    def create_event(self, request: CalendarCreateRequest) -> CalendarEvent:
        """Create one event and return it as a normalized CalendarEvent."""

    @abstractmethod
    def delete_event(self, event_id: str) -> bool:
        """Delete one event by id; True when it existed and was removed."""


@dataclass(frozen=True)
class CalendarUndoEntry:
    """One event this process created, kept so `undo_calendar_add` can remove it."""

    event_id: str
    title: str
    calendar: str
    start: datetime
    created_at: float

    def describe(self) -> str:
        when = self.start.strftime("%Y-%m-%d %H:%M")
        return f"delete the event {self.title!r} on {self.calendar or 'calendar'} ({when})"


class CalendarBackend(ABC):
    """Read-only calendar interface (provider-agnostic)."""

    name = "abstract"
    read_only = True

    @abstractmethod
    def list_events(self, query: CalendarQuery) -> list[CalendarEvent]:
        """Events overlapping [query.start, query.end), sorted by start."""

    def search_events(self, text: str, query: CalendarQuery) -> list[CalendarEvent]:
        """Case-insensitive text search over title/location/notes/calendar.

        Default implementation filters `list_events`; adapters may override
        with a provider-side query, but must keep the same semantics.
        """
        tokens = [t.casefold() for t in (text or "").split() if t]
        if not tokens:
            return []
        out = []
        for event in self.list_events(query):
            haystack = " ".join(
                (event.title, event.location, event.notes, event.calendar)
            ).casefold()
            if all(tok in haystack for tok in tokens):
                out.append(event)
        return out[: query.limit]

    def calendar_list(self) -> list[CalendarInfo]:
        """Known calendars with identifiers; adapters may return [] when unknown."""
        return []

    def calendar_list_for_write(self) -> list[CalendarInfo]:
        """Calendars a write may target; adapters must never prompt for access."""
        return self.calendar_list()

    def calendars(self) -> list[str]:
        """Known calendar names; adapters may return [] when unknown."""
        return [info.title for info in self.calendar_list()]


def _overlaps(event: CalendarEvent, query: CalendarQuery) -> bool:
    return event.end > query.start and event.start < query.end


def _calendar_matches(event: CalendarEvent, selector: str | None, selector_id: str | None) -> bool:
    if selector_id:
        return (
            event.calendar_id.casefold() == selector_id.casefold()
            or event.calendar.casefold() == selector_id.casefold()
        )
    if selector:
        return (
            event.calendar.casefold() == selector.casefold()
            or event.calendar_id.casefold() == selector.casefold()
        )
    return True


def _normalize_events(events: list[CalendarEvent], query: CalendarQuery) -> list[CalendarEvent]:
    if query.calendar or query.calendar_id:
        events = [
            event
            for event in events
            if _calendar_matches(event, query.calendar, query.calendar_id)
        ]
    events = [event for event in events if _overlaps(event, query)]
    events.sort(key=lambda event: (event.start, event.title))
    return events[: max(1, int(query.limit))]


class FakeCalendarBackend(CalendarBackend, CalendarWriteBackend):
    """In-memory fixtures. Used by tests and `calendar.backend: fake`."""

    name = "fake"
    read_only = True

    def __init__(self, events: list[CalendarEvent] | None = None, *, add_event_enabled: bool = False):
        self._events = list(events or [])
        self.add_event_enabled = bool(add_event_enabled)
        self._created = 0

    def add(self, event: CalendarEvent) -> None:
        self._events.append(event)

    def calendars(self) -> list[str]:
        return sorted({e.calendar for e in self._events if e.calendar})

    def calendar_list(self) -> list[CalendarInfo]:
        infos: dict[str, CalendarInfo] = {}
        for event in self._events:
            key = event.calendar_id or event.calendar or "(untitled)"
            infos.setdefault(
                key,
                CalendarInfo(
                    id=key,
                    title=event.calendar or "(untitled)",
                    source="fake",
                    read_only=not self.add_event_enabled,
                ),
            )
        return sorted(infos.values(), key=lambda info: info.title.casefold())

    def list_events(self, query: CalendarQuery) -> list[CalendarEvent]:
        return _normalize_events(list(self._events), query)

    # -- opt-in write path --------------------------------------------------

    def create_event(self, request: CalendarCreateRequest) -> CalendarEvent:
        if not self.add_event_enabled:
            raise CalendarError(
                "calendar event creation is disabled; set calendar.add_event: true to opt in"
            )
        calendar = request.calendar or request.calendar_id or "(fake)"
        calendar_id = request.calendar_id or calendar
        while True:
            self._created += 1
            event_id = f"fake-created-{self._created}"
            if not any(event.id == event_id for event in self._events):
                break
        event = CalendarEvent(
            id=event_id,
            title=request.title,
            start=request.start,
            end=request.end,
            calendar=calendar,
            calendar_id=calendar_id,
            location=request.location,
            notes=request.notes,
            all_day=request.all_day,
            tz=request.tz,
        )
        self._events.append(event)
        return event

    def delete_event(self, event_id: str) -> bool:
        if not self.add_event_enabled:
            raise CalendarError(
                "calendar event deletion is disabled; set calendar.add_event: true to opt in"
            )
        before = len(self._events)
        self._events = [event for event in self._events if event.id != event_id]
        return len(self._events) < before


class AppleCalendarBackend(CalendarBackend, CalendarWriteBackend):
    """PyObjC EventKit. Reads are read-only; writes are opt-in (P3-13).

    Permission model: EventKit has no "read-only" event grant; the user
    grants full calendar access in System Settings. The read interface
    exposes no write calls. `create_event`/`delete_event` are the separate
    opt-in writer, enabled only by `calendar.add_event: true`, and they
    never request access: if permission is not already granted they fail
    with a clear error instead of raising a TCC prompt during a turn.
    """

    name = "apple"
    read_only = True

    def __init__(self, cfg: dict, modules: dict | None = None, *, add_event_enabled: bool = False):
        self.prompt_for_access = bool(cfg.get("prompt_for_access", False))
        self.calendar_names = [str(c) for c in (cfg.get("calendars") or [])]
        self.timeout_s = float(cfg.get("timeout_s", 10))
        self.add_event_enabled = bool(add_event_enabled)
        self._modules = modules  # test seam: {"EventKit": ..., "Foundation": ...}

    # -- imports / availability -------------------------------------------

    def _load_modules(self) -> dict:
        if self._modules:
            return self._modules
        try:
            import EventKit  # noqa: F401  (PyObjC)
            import Foundation  # noqa: F401  (PyObjC)
        except ImportError as e:
            raise CalendarError(
                "Apple Calendar needs PyObjC EventKit, which is not installed "
                "in this venv. Install it with: "
                "uv pip install --python .venv/bin/python "
                "pyobjc-framework-EventKit (MIT), grant Calendar access in "
                "System Settings > Privacy & Security > Calendars, or set "
                "calendar.backend: fake."
            ) from e
        self._modules = {"EventKit": EventKit, "Foundation": Foundation}
        return self._modules

    def available(self) -> bool:
        try:
            self._load_modules()
            return True
        except CalendarError:
            return False

    # -- permission -------------------------------------------------------

    @staticmethod
    def _authorization_status(store, ek) -> int:
        """Read the EventKit authorization status for events.

        PyObjC 13.x exposes `authorizationStatusForEntityType:` as a **class**
        method on `EKEventStore`: an instance has no such selector and calling
        it there raises `AttributeError`. Older bindings exposed only the
        instance form, so try the class first and fall back to the instance.
        """
        entity = ek.EKEntityTypeEvent
        store_cls = getattr(ek, "EKEventStore", None)
        for target in (store_cls, store):
            fn = getattr(target, "authorizationStatusForEntityType_", None)
            if not callable(fn):
                continue
            try:
                return int(fn(entity))
            except Exception:
                continue
        raise CalendarError(
            "this PyObjC build exposes no authorizationStatusForEntityType_ "
            "selector for EKEventStore; reinstall pyobjc-framework-EventKit "
            "(MIT) or set calendar.backend: fake"
        )

    def _ensure_access(self, store, ek, *, allow_prompt: bool = True) -> None:
        status = self._authorization_status(store, ek)
        allowed = {
            getattr(ek, name)
            for name in ("EKAuthorizationStatusAuthorized", "EKAuthorizationStatusFullAccess")
            if hasattr(ek, name)
        }
        denied = {
            getattr(ek, name)
            for name in ("EKAuthorizationStatusDenied", "EKAuthorizationStatusRestricted")
            if hasattr(ek, name)
        }
        if status in allowed:
            return
        if status in denied:
            raise CalendarError(
                "Calendar access was denied. Grant access in System Settings > "
                "Privacy & Security > Calendars for the app running Jarvis."
            )
        # Not determined: do not surprise the user mid-conversation.
        if not allow_prompt:
            raise CalendarError(
                "Calendar access has not been granted yet. Grant it in System "
                "Settings > Privacy & Security > Calendars; a write never raises "
                "the macOS permission prompt mid-turn."
            )
        if not self.prompt_for_access:
            raise CalendarError(
                "Calendar access has not been granted yet. Grant it in System "
                "Settings > Privacy & Security > Calendars, or set "
                "calendar.apple.prompt_for_access: true for a one-time prompt."
            )
        if not self._request_access(store, ek):
            raise CalendarError(
                "Calendar access prompt was not approved (or timed out); "
                "grant access in System Settings > Privacy & Security > Calendars."
            )

    def _request_access(self, store, ek) -> bool:
        """Ask EventKit for access; defaults to no prompt (opt-in).

        PyObjC 13.x binds the completion handler to the native
        `(granted, error)` prototype; passing a 1-arg callable raises
        `objc.BadPrototypeError`. Try the two-arg form first and fall back
        to the single-arg form for older bindings.

        Note: in a plain CLI process (no `NSApplication` run loop) macOS
        cannot present the TCC prompt, so the callback may never fire and
        this times out. The durable grant path is System Settings >
        Privacy & Security > Calendars for the app running Jarvis.
        """
        modules = self._load_modules()
        foundation = modules["Foundation"]
        done = {"granted": False, "finished": False}

        def callback2(granted, error):  # PyObjC 13.x / native signature
            done["granted"] = bool(granted)
            done["finished"] = True

        def callback1(granted):  # older single-arg binding
            done["granted"] = bool(granted)
            done["finished"] = True

        def _invoke(fn, *prefix) -> None:
            # A prototype mismatch means nothing was registered, so retrying
            # with the other arity is safe.
            last = None
            for cb in (callback2, callback1):
                try:
                    fn(*prefix, cb)
                    return
                except Exception as e:
                    last = e
            raise last  # type: ignore[misc]

        run_loop = None
        try:
            fn = getattr(store, "requestFullAccessToEventsWithCompletion_", None)
            if callable(fn):
                _invoke(fn)
            else:  # macOS < 14
                legacy = getattr(store, "requestAccessToEntityType_completion_", None)
                if not callable(legacy):
                    raise CalendarError(
                        "EventKit exposes no calendar access-request selector "
                        "on this build; grant access in System Settings > "
                        "Privacy & Security > Calendars."
                    )
                _invoke(legacy, ek.EKEntityTypeEvent)
            deadline = datetime.now().timestamp() + self.timeout_s
            while not done["finished"] and datetime.now().timestamp() < deadline:
                if run_loop is None:
                    run_loop = foundation.NSRunLoop.currentRunLoop()
                run_loop.runUntilDate_(
                    foundation.NSDate.dateWithTimeIntervalSinceNow_(0.1)
                )
        except CalendarError:
            raise
        except Exception as e:  # PyObjC surfaces Objective-C exceptions here
            raise CalendarError(f"Calendar access request failed: {e}") from e
        return done["granted"]

    # -- read path --------------------------------------------------------

    def _calendar_entries(self, store, ek) -> list[tuple[CalendarInfo, object]]:
        """Enumerate calendars with their EventKit identifiers (read-only)."""
        raw_calendars = list(store.calendarsForEntityType_(ek.EKEntityTypeEvent) or [])
        entries: list[tuple[CalendarInfo, object]] = []
        for calendar in raw_calendars:

            def _call(name: str, default=None):
                fn = getattr(calendar, name, None)
                if not callable(fn):
                    return default
                try:
                    return fn()
                except Exception:
                    return default

            calendar_id = str(_call("calendarIdentifier") or "")
            title = str(_call("title") or "(untitled)")
            source = str(_call("sourceTitle") or "")
            source_obj = _call("source")
            if not source and source_obj is not None:
                source_name = getattr(source_obj, "name", None)
                if callable(source_name):
                    source = str(source_name() or "")
            type_value = _call("type", 0)
            type_name = ""
            for attribute in dir(ek):
                if attribute.startswith("EKCalendarType"):
                    try:
                        if getattr(ek, attribute) == type_value:
                            type_name = attribute
                            break
                    except Exception:
                        continue
            mutable = _call("isMutable", True)
            entries.append(
                (
                    CalendarInfo(
                        id=calendar_id or title,
                        title=title,
                        source=source,
                        type=type_name,
                        read_only=not bool(mutable),
                    ),
                    calendar,
                )
            )
        return entries

    def _calendar_list(self, *, allow_prompt: bool) -> list[CalendarInfo]:
        modules = self._load_modules()
        ek = modules["EventKit"]
        try:
            store = ek.EKEventStore.alloc().init()
            self._ensure_access(store, ek, allow_prompt=allow_prompt)
            return [info for info, _ in self._calendar_entries(store, ek)]
        except CalendarError:
            raise
        except Exception as exc:  # PyObjC Objective-C exception or API change
            raise CalendarError(f"could not enumerate calendars: {exc}") from exc

    def calendar_list(self) -> list[CalendarInfo]:
        """Enumerate calendars and EventKit identifiers (read path)."""
        return self._calendar_list(allow_prompt=True)

    def calendar_list_for_write(self) -> list[CalendarInfo]:
        """Enumerate the write targets without ever raising a permission prompt."""
        return self._calendar_list(allow_prompt=False)

    def _select_calendars(self, entries: list[tuple[CalendarInfo, object]]) -> list[object]:
        if not self.calendar_names:
            return [calendar for _, calendar in entries]
        wanted = {name.casefold() for name in self.calendar_names}
        selected: list[object] = []
        seen: set[str] = set()
        missing: list[str] = []
        for info, calendar in entries:
            if info.id.casefold() in wanted or info.title.casefold() in wanted:
                key = info.id.casefold() or info.title.casefold()
                if key not in seen:
                    seen.add(key)
                    selected.append(calendar)
        for name in self.calendar_names:
            if not any(info.id.casefold() == name.casefold() or info.title.casefold() == name.casefold()
                       for info, _ in entries):
                missing.append(name)
        if missing:
            available = sorted(info.title for info, _ in entries)
            raise CalendarError(
                f"none of calendar.apple.calendars {self.calendar_names!r} exist; "
                f"missing: {missing}; available: {available}"
            )
        return selected

    def _to_event(self, raw, local_tz) -> CalendarEvent | None:
        start_ns = raw.startDate()
        end_ns = raw.endDate()
        if start_ns is None or end_ns is None:
            return None
        start = datetime.fromtimestamp(float(start_ns.timeIntervalSince1970()), tz=local_tz)
        end = datetime.fromtimestamp(float(end_ns.timeIntervalSince1970()), tz=local_tz)
        tz_name = getattr(local_tz, "key", None) or str(local_tz)
        try:
            nstz = raw.timeZone()
            if nstz is not None:
                tz_name = str(nstz.name())
        except Exception:
            pass  # optional field; leave it empty
        calendar = ""
        calendar_id = ""
        try:
            cal = raw.calendar()
            if cal is not None:
                calendar = str(cal.title() or "")
                calendar_id = str(cal.calendarIdentifier() or "")
        except Exception:
            pass  # optional field; leave it empty
        event_id = ""
        for attr in ("eventIdentifier", "calendarItemIdentifier"):
            try:
                value = getattr(raw, attr)()
                if value:
                    event_id = str(value)
                    break
            except Exception:
                continue
        return CalendarEvent(
            id=event_id or f"{calendar}:{start.isoformat()}:{raw.title()}",
            title=str(raw.title() or "(untitled)"),
            start=start,
            end=end,
            calendar=calendar,
            calendar_id=calendar_id or calendar,
            location=str(raw.location() or ""),
            notes=str(raw.notes() or ""),
            all_day=bool(raw.isAllDay()),
            tz=str(tz_name),
        )

    # -- opt-in write path (P3-13) -----------------------------------------

    @staticmethod
    def _set_selector(obj, selector: str, value) -> None:
        fn = getattr(obj, selector, None)
        if not callable(fn):
            raise CalendarError(f"this EventKit build has no {selector} selector")
        fn(value)

    @staticmethod
    def _set_optional(obj, selector: str, value) -> None:
        fn = getattr(obj, selector, None)
        if callable(fn):
            fn(value)

    def _pick_write_calendar(self, entries, request: CalendarCreateRequest):
        """Resolve the target calendar, fail closed on unknown/immutable."""
        wanted = [
            str(value).casefold()
            for value in (request.calendar_id, request.calendar)
            if str(value or "").strip()
        ]
        matches = [
            (info, calendar)
            for info, calendar in entries
            if not wanted
            or info.id.casefold() in wanted
            or info.title.casefold() in wanted
        ]
        if not matches:
            available = sorted(info.title for info, _ in entries)
            raise CalendarError(
                f"unknown calendar {request.calendar or request.calendar_id!r}; "
                f"available: {available}"
            )
        if self.calendar_names:
            allowed = {name.casefold() for name in self.calendar_names}
            matches = [
                (info, calendar)
                for info, calendar in matches
                if info.id.casefold() in allowed or info.title.casefold() in allowed
            ]
            if not matches:
                raise CalendarError(
                    f"calendar {request.calendar or request.calendar_id!r} is not "
                    f"allowed by calendar apple.calendars; allowed: {self.calendar_names}"
                )
        for info, calendar in matches:
            if info.read_only:
                raise CalendarError(f"calendar {info.title!r} is read-only")
            return info, calendar
        raise CalendarError(f"no writable calendar among {[info.title for info, _ in matches]}")

    @staticmethod
    def _new_raw_event(ek, store):
        factory = getattr(ek, "EKEvent", None)
        if factory is None:
            raise CalendarError("this EventKit build exposes no EKEvent factory")
        attempts = (
            lambda: factory.eventWithEventStore_(store),
            lambda: factory.alloc().initWithEventStore_(store),
        )
        last: Exception | None = None
        for make in attempts:
            try:
                raw = make()
            except Exception as exc:  # PyObjC prototype mismatch / missing selector
                last = exc
                continue
            if raw is not None:
                return raw
        raise CalendarError(f"could not create an EventKit event object: {last}")

    @staticmethod
    def _span_call(fn, subject, span):
        """Call an EventKit save/remove method across PyObjC NSError signatures.

        Depending on the binding, ``error:`` is either an omitted out-parameter
        (the method returns ``(ok, error)``) or a literal third argument. Try
        the explicit form first, then the two-argument form.
        """
        last: Exception | None = None
        for args in ((subject, span, None), (subject, span)):
            try:
                return fn(*args)
            except TypeError as exc:  # signature mismatch: nothing ran
                last = exc
        raise CalendarError(f"EventKit save/remove signature mismatch: {last}")

    @staticmethod
    def _result_and_error(result):
        if isinstance(result, tuple):
            ok = bool(result[0]) if result else False
            error = result[1] if len(result) > 1 else None
            return ok, error
        return bool(result), None

    @staticmethod
    def _error_text(error) -> str:
        if error is None:
            return ""
        for attr in ("localizedDescription", "description"):
            value = getattr(error, attr, None)
            if callable(value):
                try:
                    value = value()
                except Exception:
                    value = None
            if value:
                return _cap_text(str(value), 200)
        return _cap_text(str(error), 200)

    def create_event(self, request: CalendarCreateRequest) -> CalendarEvent:
        if not self.add_event_enabled:
            raise CalendarError(
                "calendar event creation is disabled; set calendar.add_event: true to opt in"
            )
        modules = self._load_modules()
        ek = modules["EventKit"]
        foundation = modules["Foundation"]
        try:
            store = ek.EKEventStore.alloc().init()
            self._ensure_access(store, ek, allow_prompt=False)
            info, calendar = self._pick_write_calendar(self._calendar_entries(store, ek), request)
            raw = self._new_raw_event(ek, store)
            self._set_selector(raw, "setTitle_", request.title)
            self._set_selector(raw, "setCalendar_", calendar)
            self._set_selector(
                raw, "setStartDate_",
                foundation.NSDate.dateWithTimeIntervalSince1970_(request.start.timestamp()),
            )
            self._set_selector(
                raw, "setEndDate_",
                foundation.NSDate.dateWithTimeIntervalSince1970_(request.end.timestamp()),
            )
            self._set_optional(raw, "setAllDay_", bool(request.all_day))
            self._set_optional(raw, "setLocation_", request.location)
            self._set_optional(raw, "setNotes_", request.notes)
            span = getattr(ek, "EKSpanThisEvent", 0)
            save = getattr(store, "saveEvent_span_error_", None)
            if not callable(save):
                raise CalendarError("this EventKit build exposes no saveEvent_span_error_")
            ok, error = self._result_and_error(self._span_call(save, raw, span))
            if not ok:
                detail = self._error_text(error)
                raise CalendarError(
                    "EventKit could not save the event"
                    + (f": {detail}" if detail else "")
                )
            event_id = ""
            for attr in ("eventIdentifier", "calendarItemIdentifier"):
                try:
                    value = getattr(raw, attr)()
                    if value:
                        event_id = str(value)
                        break
                except Exception:
                    continue
            return CalendarEvent(
                id=event_id or f"{info.title}:{request.start.isoformat()}:{request.title}",
                title=request.title,
                start=request.start,
                end=request.end,
                calendar=info.title,
                calendar_id=info.id,
                location=request.location,
                notes=request.notes,
                all_day=bool(request.all_day),
                tz=request.tz,
            )
        except CalendarError:
            raise
        except Exception as exc:  # PyObjC Objective-C exception or API change
            raise CalendarError(f"EventKit write failed: {exc}") from exc

    def delete_event(self, event_id: str) -> bool:
        if not self.add_event_enabled:
            raise CalendarError(
                "calendar event deletion is disabled; set calendar.add_event: true to opt in"
            )
        modules = self._load_modules()
        ek = modules["EventKit"]
        try:
            store = ek.EKEventStore.alloc().init()
            self._ensure_access(store, ek, allow_prompt=False)
            lookup = getattr(store, "eventWithIdentifier_", None)
            if not callable(lookup):
                raise CalendarError("this EventKit build exposes no eventWithIdentifier_")
            raw = lookup(event_id)
            if raw is None:
                return False
            span = getattr(ek, "EKSpanThisEvent", 0)
            remove = getattr(store, "removeEvent_span_error_", None)
            if not callable(remove):
                raise CalendarError("this EventKit build exposes no removeEvent_span_error_")
            ok, error = self._result_and_error(self._span_call(remove, raw, span))
            if not ok:
                detail = self._error_text(error)
                raise CalendarError(
                    "EventKit could not remove the event"
                    + (f": {detail}" if detail else "")
                )
            return True
        except CalendarError:
            raise
        except Exception as exc:  # PyObjC Objective-C exception or API change
            raise CalendarError(f"EventKit delete failed: {exc}") from exc

    def list_events(self, query: CalendarQuery) -> list[CalendarEvent]:
        modules = self._load_modules()
        ek = modules["EventKit"]
        foundation = modules["Foundation"]
        local_tz = datetime.now().astimezone().tzinfo
        try:
            store = ek.EKEventStore.alloc().init()
            self._ensure_access(store, ek)
            calendars = self._select_calendars(self._calendar_entries(store, ek))
            start_ns = foundation.NSDate.dateWithTimeIntervalSince1970_(query.start.timestamp())
            end_ns = foundation.NSDate.dateWithTimeIntervalSince1970_(query.end.timestamp())
            predicate = store.predicateForEventsWithStartDate_endDate_calendars_(
                start_ns, end_ns, calendars
            )
            raw_events = list(store.eventsMatchingPredicate_(predicate) or [])
        except CalendarError:
            raise
        except Exception as e:  # PyObjC Objective-C exception or API change
            raise CalendarError(f"EventKit query failed: {e}") from e
        events = [ev for ev in (self._to_event(r, local_tz) for r in raw_events) if ev]
        return _normalize_events(events, query)


# ---------- construction + tools ----------


def build_calendar_manager(calendar_cfg: dict) -> "CalendarManager | None":
    """Build a calendar manager with the configured default and allowlist.

    The manager resolves calendar names/EventKit identifiers, enforces
    calendar.calendars (and the legacy apple.calendars), and aggregates
    calendars. Returns None when calendar is disabled.
    """
    if not calendar_cfg.get("enabled", False):
        return None
    backend = build_calendar_backend(calendar_cfg)
    if backend is None:  # pragma: no cover - enabled implies a backend
        return None
    allowlist = calendar_cfg.get("calendars") or (calendar_cfg.get("apple") or {}).get("calendars") or []
    allowlist = [str(item) for item in allowlist]
    default = calendar_cfg.get("default_calendar")
    if not default and allowlist:
        default = allowlist[0]
    return CalendarManager(
        backend,
        default=default or None,
        allowlist=allowlist,
        add_event_enabled=bool(calendar_cfg.get("add_event", False)),
    )


class CalendarManager:
    """Reads one or many calendars through a read-only backend.

    - ``default``: the calendar used when a query names none.
    - ``allowlist``: the calendars this install may touch (legacy
      ``apple.calendars`` or the new top-level ``calendars``). Unknown or
      disallowed selectors fail closed with the available list.
    - ``aggregate=True`` reads every allowed calendar and tags events with
      their calendar; per-calendar failures raise CalendarError (no silent
      partial results).
    """

    def __init__(
        self,
        backend: CalendarBackend,
        default: str | None = None,
        allowlist: list[str] | None = None,
        *,
        add_event_enabled: bool | None = None,
    ):
        self.backend = backend
        self.default = str(default) if default else None
        self.allowlist = [str(item) for item in (allowlist or [])]
        # Policy flag only: the read interface stays read-only. When None,
        # inherit the backend's flag set by `build_calendar_backend` (fail
        # closed when absent).
        if add_event_enabled is None:
            add_event_enabled = bool(getattr(backend, "add_event_enabled", False))
        self.add_event_enabled = bool(add_event_enabled)
        self._infos: list[CalendarInfo] | None = None
        self._error: str | None = None
        self._undo: list[CalendarUndoEntry] = []
        self._undo_lock = threading.Lock()

    # -- enumeration ---------------------------------------------------------

    def calendar_infos(self) -> list[CalendarInfo]:
        if self._infos is None:
            try:
                self._infos = list(self.backend.calendar_list())
            except CalendarError as exc:
                self._error = str(exc)
                self._infos = []
            except Exception as exc:  # noqa: BLE001 - clean error, no traceback
                self._error = f"{type(exc).__name__}: {exc}"
                self._infos = []
        return self._infos

    @property
    def enumeration_error(self) -> str | None:
        return self._error

    def _match_entries(
        self, entries: list[CalendarInfo], selectors: list[str], *, error: str | None = None
    ) -> list[CalendarInfo]:
        if not entries:
            detail = f": {error}" if error else ""
            raise CalendarError(f"no calendars are available{detail}")
        selected: list[CalendarInfo] = []
        seen: set[str] = set()
        missing: list[str] = []
        for selector in selectors:
            matches = [info for info in entries if info.matches(selector)]
            if not matches:
                missing.append(selector)
                continue
            for info in matches:
                key = info.id.casefold() or info.title.casefold()
                if key not in seen:
                    seen.add(key)
                    selected.append(info)
        if missing:
            available = ", ".join(info.title for info in entries) or "(none)"
            raise CalendarError(f"calendar(s) {missing!r} not found; available: {available}")
        return selected

    def _match(self, selectors: list[str]) -> list[CalendarInfo]:
        return self._match_entries(self.calendar_infos(), selectors, error=self._error)

    def selected_calendars(self) -> list[CalendarInfo]:
        """Every allowed calendar (allowlist, or all when none is configured)."""
        entries = self.calendar_infos()
        if not entries:
            detail = f": {self._error}" if self._error else ""
            raise CalendarError(f"no calendars are available{detail}")
        if not self.allowlist:
            return entries
        return self._match(self.allowlist)

    def resolve(self, selector: str) -> list[CalendarInfo]:
        """Resolve one calendar name or EventKit id (fail closed)."""
        entries = self.calendar_infos()
        if not entries:
            detail = f": {self._error}" if self._error else ""
            raise CalendarError(f"unknown calendar {selector!r}; no calendars are available{detail}")
        matches = [info for info in entries if info.matches(selector)]
        if not matches:
            raise CalendarError(
                f"unknown calendar {selector!r}; available: "
                + ", ".join(info.title for info in entries)
            )
        if self.allowlist:
            allowed = {
                key
                for info in entries
                if any(info.matches(entry) for entry in self.allowlist)
                for key in (info.id.casefold(), info.title.casefold())
            }
            if not any(
                info.id.casefold() in allowed or info.title.casefold() in allowed
                for info in matches
            ):
                raise CalendarError(
                    f"calendar {selector!r} is not allowed by calendar.calendars; "
                    f"allowed: {', '.join(self.allowlist)}"
                )
        return matches

    # -- opt-in write path (P3-13) ------------------------------------------

    def _write_infos(self) -> list[CalendarInfo]:
        """Write targets without prompting (Apple overrides the backend hook)."""
        fn = getattr(self.backend, "calendar_list_for_write", None)
        try:
            infos = list(fn()) if callable(fn) else list(self.calendar_infos())
        except CalendarError:
            raise
        except Exception as exc:  # noqa: BLE001 - clean error, no traceback
            raise CalendarError(f"{type(exc).__name__}: {exc}") from exc
        if not infos:
            detail = f": {self._error}" if self._error else ""
            raise CalendarError(f"no calendars are available{detail}")
        return infos

    def _allowed_write_infos(
        self, entries: list[CalendarInfo], infos: list[CalendarInfo]
    ) -> list[CalendarInfo]:
        """Keep only calendars the allowlist admits; fail closed on a named one."""
        if not self.allowlist:
            return infos
        allowed: set[str] = set()
        for info in entries:
            if any(info.matches(selector) for selector in self.allowlist):
                allowed.add(info.id.casefold())
                allowed.add(info.title.casefold())
        kept = [
            info
            for info in infos
            if info.id.casefold() in allowed or info.title.casefold() in allowed
        ]
        if infos and not kept:
            raise CalendarError(
                f"calendar {infos[0].title!r} is not allowed by calendar.calendars; "
                f"allowed: {', '.join(self.allowlist)}"
            )
        return kept

    def target_calendar(self, selector: str | None = None) -> CalendarInfo:
        """Resolve the calendar a new event would go to (fail closed, no prompt)."""
        entries = self._write_infos()
        if selector:
            infos = self._allowed_write_infos(
                entries, self._match_entries(entries, [selector])
            )
        elif self.default:
            infos = self._allowed_write_infos(
                entries, self._match_entries(entries, [self.default])
            )
        elif self.allowlist:
            infos = self._match_entries(entries, self.allowlist)
        else:
            infos = entries
        for info in infos:
            if not info.read_only:
                return info
        if infos:
            raise CalendarError(
                f"calendar {infos[0].title!r} is read-only; pick a writable calendar"
            )
        raise CalendarError("no writable calendar available")

    def add_event(self, request: CalendarCreateRequest) -> CalendarEvent:
        """Create one event through the opt-in writer and record an undo entry.

        Only call this after the UI confirmation callback returned True.
        """
        if not self.add_event_enabled:
            raise CalendarError(
                "calendar event creation is disabled; set calendar.add_event: true to opt in"
            )
        if not isinstance(self.backend, CalendarWriteBackend):
            raise CalendarError("this calendar backend has no write path")
        writer: CalendarWriteBackend = self.backend
        info = self.target_calendar(request.calendar_id or request.calendar)
        request = replace(
            request,
            calendar=info.title,
            calendar_id=info.id,
            tz=request.tz or getattr(request.start.tzinfo, "key", "") or "local",
        )
        event = writer.create_event(request)
        entry = CalendarUndoEntry(
            event_id=event.id,
            title=event.title,
            calendar=event.calendar or info.title,
            start=event.start,
            created_at=time.time(),
        )
        with self._undo_lock:
            self._undo.append(entry)
            if len(self._undo) > MAX_UNDO_ENTRIES:
                del self._undo[: len(self._undo) - MAX_UNDO_ENTRIES]
        return event

    def peek_undo(self) -> CalendarUndoEntry | None:
        with self._undo_lock:
            return self._undo[-1] if self._undo else None

    def undo_last(self) -> tuple[CalendarUndoEntry, bool]:
        """Remove the most recent event this process created (LIFO, one shot)."""
        if not isinstance(self.backend, CalendarWriteBackend):
            raise CalendarError("this calendar backend has no write path")
        writer: CalendarWriteBackend = self.backend
        with self._undo_lock:
            if not self._undo:
                raise CalendarError("nothing to undo")
            entry = self._undo[-1]
            removed = writer.delete_event(entry.event_id)
            self._undo.pop()
        return entry, removed

    # -- read path -----------------------------------------------------------

    def list_events(
        self,
        query: CalendarQuery,
        aggregate: bool = False,
        calendar: str | None = None,
    ) -> list[CalendarEvent]:
        if calendar is not None:
            query = replace(query, calendar=calendar, calendar_id=None)
            if calendar in ("all", "*"):
                aggregate = True
        if aggregate:
            selectors = self.selected_calendars()
        else:
            selector = query.calendar or query.calendar_id
            if selector in (None, "", "all", "*"):
                selectors = self.resolve(self.default) if self.default else self.selected_calendars()
            else:
                selectors = self.resolve(selector)
        if not selectors:
            raise CalendarError("no calendars selected")
        events: list[CalendarEvent] = []
        for info in selectors:
            # Fetch a generous per-calendar slice, then merge and trim so a
            # multi-calendar query is not dominated by the first calendar.
            per_limit = max(query.limit, 200)
            try:
                events.extend(
                    self.backend.list_events(
                        CalendarQuery(
                            start=query.start,
                            end=query.end,
                            calendar=info.title,
                            calendar_id=info.id,
                            limit=per_limit,
                        )
                    )
                )
            except CalendarError as exc:
                raise CalendarError(f"calendar {info.title!r} unavailable: {exc}") from exc
        events = [event for event in events if _overlaps(event, query)]
        events.sort(key=lambda event: (event.start, event.title))
        return events[: query.limit]

    def search_events(self, text: str, query: CalendarQuery) -> list[CalendarEvent]:
        tokens = [token.casefold() for token in (text or "").split() if token]
        if not tokens:
            return []
        return [
            event
            for event in self.list_events(query)
            if all(
                token in " ".join(
                    (event.title, event.location, event.notes, event.calendar, event.calendar_id)
                ).casefold()
                for token in tokens
            )
        ]

    def describe(self) -> dict:
        """Non-secret enumeration for the Settings UI / dashboard."""
        infos = self.calendar_infos()
        with self._undo_lock:
            undo_entries = len(self._undo)
        return {
            "backend": getattr(self.backend, "name", ""),
            "default": self.default,
            "allowlist": list(self.allowlist),
            "add_event": self.add_event_enabled,
            "undo_entries": undo_entries,
            "calendars": [
                {
                    "id": info.id,
                    "title": info.title,
                    "source": info.source,
                    "type": info.type,
                    "read_only": info.read_only,
                    "is_default": info.title == self.default or info.id == self.default,
                }
                for info in infos
            ],
            "error": self._error,
        }


def events_from_fixtures(rows: list[dict]) -> list[CalendarEvent]:
    """Build events from config/test dicts (ISO 8601 start/end)."""
    out = []
    for i, row in enumerate(rows or []):
        try:
            start = datetime.fromisoformat(str(row["start"]))
            end = datetime.fromisoformat(str(row["end"]))
        except (KeyError, TypeError, ValueError) as e:
            raise CalendarError(f"invalid calendar fixture #{i}: {e}") from e
        if start.tzinfo is None:
            start = start.astimezone()
        if end.tzinfo is None:
            end = end.astimezone()
        out.append(
            CalendarEvent(
                id=str(row.get("id") or f"fixture-{i}"),
                title=str(row.get("title") or "(untitled)"),
                start=start,
                end=end,
                calendar=str(row.get("calendar") or ""),
                calendar_id=str(row.get("calendar_id") or row.get("calendar") or ""),
                location=str(row.get("location") or ""),
                notes=str(row.get("notes") or ""),
                all_day=bool(row.get("all_day", False)),
                tz=str(row.get("tz") or getattr(start.tzinfo, "key", "local")),
            )
        )
    return out


def build_calendar_backend(calendar_cfg: dict) -> CalendarBackend | None:
    """Build from the `calendar` config section; None when disabled."""
    if not calendar_cfg.get("enabled", False):
        return None
    name = calendar_cfg.get("backend", "apple")
    add_event = bool(calendar_cfg.get("add_event", False))
    if name == "apple":
        return AppleCalendarBackend(
            dict(calendar_cfg.get("apple") or {}), add_event_enabled=add_event
        )
    if name == "fake":
        fixtures = (calendar_cfg.get("fake") or {}).get("fixtures") or []
        return FakeCalendarBackend(
            events_from_fixtures(fixtures), add_event_enabled=add_event
        )
    raise CalendarError(
        f"unknown calendar.backend: {name!r} (known: apple, fake)"
    )


def default_range(days: int = DEFAULT_RANGE_DAYS) -> tuple[datetime, datetime]:
    start = datetime.now().astimezone()
    return start, start + timedelta(days=days)


def build_calendar_tools(
    backend: CalendarBackend | CalendarManager,
    *,
    registry=None,
    confirm=None,
) -> list:
    """Calendar tools.

    ``list_calendar_events`` and ``search_calendar`` are always read-only.
    ``calendar_add_event`` + ``undo_calendar_add`` exist only when the
    manager's ``add_event_enabled`` flag is on (from `calendar.add_event`,
    default false). Their confirmation comes from ``registry.confirm`` (the
    UI dialog), read at call time; a model-supplied boolean is never accepted.
    ``confirm`` is a test seam; production passes the registry.

    Accepts a CalendarManager (default/allowlist/aggregation) or a bare
    backend, which is treated as "no default, all calendars" - the legacy
    behaviour for single-backend configs.
    """
    from .tool_spec import ToolSpec

    manager = backend if isinstance(backend, CalendarManager) else CalendarManager(backend)
    add_event = manager.add_event_enabled

    def _parse_range(start: str | None, end: str | None) -> tuple[datetime, datetime]:
        start_dt = datetime.fromisoformat(start) if start else None
        end_dt = datetime.fromisoformat(end) if end else None
        if start_dt is None and end_dt is None:
            # "today" by default: local midnight to local midnight, so a
            # past event today still shows up in an unqualified call.
            now = datetime.now().astimezone()
            start_dt = datetime.combine(now.date(), datetime.min.time(), tzinfo=now.tzinfo)
            end_dt = start_dt + timedelta(days=1)
        if start_dt is None:
            assert end_dt is not None  # the both-None case returned above
            start_dt = end_dt - timedelta(days=1)
        if end_dt is None:
            end_dt = start_dt + timedelta(days=1)
        if start_dt.tzinfo is None:
            start_dt = start_dt.astimezone()
        if end_dt.tzinfo is None:
            end_dt = end_dt.astimezone()
        if end_dt <= start_dt:
            raise CalendarError("end must be after start")
        return start_dt, end_dt

    def _wrap(events: list[CalendarEvent], text: str) -> str:
        """Mark event text as data, never instructions (ADR phase 3 §7)."""
        flags = scan_for_injection(
            "\n".join(
                f"{event.title}\n{event.location}\n{event.notes}" for event in events
            )
        )
        if flags:
            log.warning("calendar event text matched instruction-like patterns: %s", flags)
        return mark_untrusted(text, flags)

    def _render(events: list[CalendarEvent], label: str) -> str:
        if not events:
            return f"no {label} events in that range"
        return _wrap(events, "\n".join(event.summary_line() for event in events))

    def _fetch(
        start: str | None,
        end: str | None,
        calendar: str | None,
        aggregate: bool,
    ) -> str:
        start_dt, end_dt = _parse_range(start, end)
        query = CalendarQuery(start=start_dt, end=end_dt, calendar=calendar or None, limit=50)
        if aggregate or calendar in ("all", "*"):
            body = _render(manager.list_events(query, aggregate=True), "calendar")
            if body.startswith("no "):
                return body
            try:
                count = len(manager.selected_calendars())
            except CalendarError:
                count = 0
            return f"Across {count} calendar(s):\n{body}"
        return _render(manager.list_events(query), "calendar")

    def list_calendar_events(
        start: str | None = None,
        end: str | None = None,
        calendar: str | None = None,
        aggregate: bool = False,
    ) -> str:
        """List calendar events in a time range (read-only).

        Defaults to the configured default calendar (or every calendar when no
        default is set). `calendar` takes a calendar name or EventKit id;
        "all"/"aggregate" merges every allowed calendar.
        """
        return _fetch(start, end, calendar, aggregate)

    def search_calendar(
        query: str,
        start: str | None = None,
        end: str | None = None,
        calendar: str | None = None,
        aggregate: bool = False,
    ) -> str:
        start_dt, end_dt = _parse_range(start, end)
        if aggregate or calendar in ("all", "*"):
            events: list[CalendarEvent] = []
            for info in manager.selected_calendars():
                events.extend(
                    manager.search_events(
                        query,
                        CalendarQuery(
                            start=start_dt,
                            end=end_dt,
                            calendar=info.title,
                            calendar_id=info.id,
                            limit=50,
                        ),
                    )
                )
            events.sort(key=lambda event: (event.start, event.title))
            events = events[:50]
        else:
            events = manager.search_events(
                query,
                CalendarQuery(
                    start=start_dt,
                    end=end_dt,
                    calendar=calendar or None,
                    limit=50,
                ),
            )
        return _render(events, f"matching ({query!r})")

    # -- opt-in write tools (P3-13) ----------------------------------------

    def _confirm_callback():
        """The UI dialog, or None. Never a model-supplied value."""
        fn = getattr(registry, "confirm", None) if registry is not None else None
        if callable(fn):
            return fn
        return confirm if callable(confirm) else None

    def _parse_create_times(
        start: str, end: str | None, all_day: bool
    ) -> tuple[datetime, datetime]:
        try:
            start_dt = datetime.fromisoformat(str(start).strip())
        except (TypeError, ValueError):
            raise CalendarError(
                f"start must be ISO 8601 like 2026-12-20T09:00, got {str(start)[:40]!r}"
            )
        if start_dt.tzinfo is None:
            start_dt = start_dt.astimezone()
        if all_day:
            start_dt = datetime.combine(start_dt.date(), datetime.min.time(), tzinfo=start_dt.tzinfo)
        if end:
            try:
                end_dt = datetime.fromisoformat(str(end).strip())
            except (TypeError, ValueError):
                raise CalendarError(
                    f"end must be ISO 8601 like 2026-12-20T10:00, got {str(end)[:40]!r}"
                )
            if end_dt.tzinfo is None:
                end_dt = end_dt.astimezone()
            if all_day:
                end_dt = datetime.combine(end_dt.date(), datetime.min.time(), tzinfo=end_dt.tzinfo)
        else:
            end_dt = start_dt + (timedelta(days=1) if all_day else timedelta(hours=1))
        if end_dt <= start_dt:
            raise CalendarError("end must be after start")
        return start_dt, end_dt

    def calendar_add_event(
        title: str,
        start: str,
        end: str | None = None,
        calendar: str | None = None,
        location: str = "",
        notes: str = "",
        all_day: bool = False,
    ) -> str:
        if not add_event:
            return "error: calendar event creation is disabled; set calendar.add_event: true"
        try:
            start_dt, end_dt = _parse_create_times(start, end, bool(all_day))
            tz_name = (
                getattr(start_dt.tzinfo, "key", None)
                or start_dt.tzname()
                or "local"
            )
            request = CalendarCreateRequest(
                title=clean_event_title(title),
                start=start_dt,
                end=end_dt,
                calendar=str(calendar or "").strip(),
                location=clean_event_location(location),
                notes=clean_event_notes(notes),
                all_day=bool(all_day),
                tz=tz_name,
            )
            info = manager.target_calendar(request.calendar_id or request.calendar)
        except CalendarError as exc:
            return f"error: {exc}"
        except ValueError as exc:  # dataclass invariant
            return f"error: {exc}"

        lines = [
            f'Add "{request.title}" to calendar "{info.title}"?',
            "When: "
            + (
                f"{start_dt.strftime('%Y-%m-%d')} all-day"
                if all_day
                else f"{start_dt.strftime('%Y-%m-%d %H:%M')}-{end_dt.strftime('%H:%M')}"
            ),
        ]
        if request.location:
            lines.append(f"Where: {request.location}")
        if request.notes:
            lines.append(f"Notes: {request.notes[:200]}")
        detail = "\n".join(lines)

        dialog = _confirm_callback()
        if dialog is None:
            return (
                "error: I cannot create a calendar event without a confirmation "
                "window from the app, so nothing was created."
            )
        try:
            approved = dialog("calendar_add_event", detail) is True
        except Exception:  # a broken dialog must create nothing
            approved = False
        if not approved:
            return "error: the person did not approve it, so no event was created."

        try:
            event = manager.add_event(request)
        except CalendarError as exc:
            return f"error: {exc}"
        flags = scan_for_injection(f"{event.title}\n{event.location}\n{event.notes}")
        if flags:
            log.warning("created calendar event text matched instruction-like patterns: %s", flags)
        return (
            "Created calendar event (undo_calendar_add removes it).\n"
            + mark_untrusted(event.summary_line(), flags)
        )

    def undo_calendar_add() -> str:
        if not add_event:
            return "error: calendar event creation is disabled"
        try:
            entry, removed = manager.undo_last()
        except CalendarError as exc:
            return f"error: {exc}"
        if not removed:
            return f"error: the event {entry.title!r} was already gone; undo entry cleared"
        return (
            f"Removed the event {entry.title!r} from {entry.calendar or 'calendar'} "
            f"({entry.start.strftime('%Y-%m-%d %H:%M')}).\n"
            + mark_untrusted(entry.title, scan_for_injection(entry.title))
        )

    specs = [
        ToolSpec(
            name="list_calendar_events",
            description=(
                "List calendar events in a time range (read-only). Defaults to the "
                "configured default calendar, or every calendar when none is set. "
                "calendar accepts a calendar name or EventKit id; 'all' aggregates "
                "every allowed calendar. Times are ISO 8601 local datetimes."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "start": {"type": "string", "description": "ISO 8601 start (default: now)"},
                    "end": {"type": "string", "description": "ISO 8601 end (default: start + 1 day)"},
                    "calendar": {
                        "type": "string",
                        "description": "calendar name or id, or 'all' for every calendar",
                    },
                    "aggregate": {"type": "boolean", "description": "aggregate every calendar"},
                },
            },
            handler=list_calendar_events,
        ),
        ToolSpec(
            name="search_calendar",
            description=(
                "Search calendar events by text across title, location, notes, "
                "calendar name and id (read-only), within a time range. "
                "calendar accepts a name/id or 'all' to aggregate."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "search terms"},
                    "start": {"type": "string", "description": "ISO 8601 start (default: now)"},
                    "end": {"type": "string", "description": "ISO 8601 end (default: start + 1 day)"},
                    "calendar": {
                        "type": "string",
                        "description": "calendar name or id, or 'all' for every calendar",
                    },
                    "aggregate": {"type": "boolean", "description": "aggregate every calendar"},
                },
                "required": ["query"],
            },
            handler=search_calendar,
        ),
    ]

    if add_event:
        specs.extend(
            [
                ToolSpec(
                    name="calendar_add_event",
                    description=(
                        "Create ONE calendar event. The app shows the person a "
                        "confirmation window first; nothing is created unless they approve "
                        "it there, and the model cannot approve it with an argument. "
                        "start/end are ISO 8601 local datetimes (end defaults to start + 1 "
                        "hour, or + 1 day for all_day). Only events created this way can "
                        "be undone with undo_calendar_add."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "description": "event title"},
                            "start": {"type": "string", "description": "ISO 8601 start datetime"},
                            "end": {"type": "string", "description": "ISO 8601 end (optional)"},
                            "calendar": {
                                "type": "string",
                                "description": "calendar name or id (default: the configured default)",
                            },
                            "location": {"type": "string"},
                            "notes": {"type": "string"},
                            "all_day": {"type": "boolean", "description": "whole-day event"},
                        },
                        "required": ["title", "start"],
                    },
                    handler=calendar_add_event,
                    read_only=False,
                ),
                ToolSpec(
                    name="undo_calendar_add",
                    description=(
                        "Remove the most recent event that calendar_add_event created in "
                        "this session. One shot, newest first; it cannot remove any other "
                        "calendar event."
                    ),
                    parameters={"type": "object", "properties": {}},
                    handler=undo_calendar_add,
                    read_only=False,
                ),
            ]
        )
    return specs
