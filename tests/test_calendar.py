"""Calendar layer tests (ADR phase 3, WP1).

- DTO validation: timezone-aware, ordered, serializable.
- FakeCalendarBackend: range overlap, calendar filter, text search, limit.
- AppleCalendarBackend: clean PyObjC-missing error, plus EventKit
  translation/permission tests through a stub module (no PyObjC needed).
- Read-only guarantee: the interface and the tool surface expose no writes.
- Config: disabled by default, known backends only, read_only enforced.
"""

import importlib.util
import inspect
from datetime import datetime, timedelta, timezone

import pytest

from jarvis.calendar import (
    AppleCalendarBackend,
    CalendarBackend,
    CalendarError,
    CalendarEvent,
    CalendarQuery,
    FakeCalendarBackend,
    build_calendar_backend,
    build_calendar_tools,
    events_from_fixtures,
)
from jarvis.tools import ToolRegistry

IST = timezone(timedelta(hours=5, minutes=30))
BASE = datetime(2026, 12, 15, 9, 0, tzinfo=IST)


def ev(i, title, start, hours=1, calendar="Work", **kw):
    return CalendarEvent(
        id=f"e{i}",
        title=title,
        start=start,
        end=start + timedelta(hours=hours),
        calendar=calendar,
        **kw,
    )


@pytest.fixture()
def fake_backend():
    return FakeCalendarBackend(
        [
            ev(1, "Standup", BASE, calendar="Work", location="Google Meet"),
            ev(2, "Dentist", BASE + timedelta(days=1, hours=9), calendar="Personal",
               notes="Dr. Shah, bring insurance card"),
            ev(3, "School fee", BASE + timedelta(days=2), all_day=True, calendar="Family"),
            ev(4, "Old event", BASE - timedelta(days=30), calendar="Work"),
        ]
    )


# ---------- DTO ----------


def test_event_requires_aware_and_ordered_datetimes():
    with pytest.raises(ValueError):
        CalendarEvent("x", "naive", datetime(2026, 1, 1, 9), datetime(2026, 1, 1, 10))
    with pytest.raises(ValueError):
        CalendarEvent("x", "backwards", BASE, BASE - timedelta(minutes=1))


def test_event_to_dict_and_summary_line():
    event = CalendarEvent(
        "e1", "Standup", BASE, BASE + timedelta(minutes=30), "Work", "Meet", "daily", False, "Asia/Kolkata"
    )
    d = event.to_dict()
    assert d["start"].startswith("2026-12-15T09:00") and d["tz"] == "Asia/Kolkata"
    line = event.summary_line()
    assert "2026-12-15 09:00-09:30" in line and "Standup" in line and "@ Meet" in line


def test_all_day_event_summary():
    event = ev(9, "Holiday", BASE, hours=24, all_day=True)
    assert "all-day" in event.summary_line()


# ---------- fake backend ----------


def test_fake_backend_filters_range_sorts_and_limits(fake_backend):
    query = CalendarQuery(start=BASE - timedelta(hours=1), end=BASE + timedelta(days=3))
    events = fake_backend.list_events(query)
    assert [e.title for e in events] == ["Standup", "Dentist", "School fee"]
    assert fake_backend.list_events(query) == sorted(events, key=lambda e: (e.start, e.title))

    limited = fake_backend.list_events(CalendarQuery(query.start, query.end, limit=2))
    assert len(limited) == 2


def test_fake_backend_calendar_filter(fake_backend):
    query = CalendarQuery(BASE - timedelta(days=1), BASE + timedelta(days=4), calendar="Personal")
    assert [e.title for e in fake_backend.list_events(query)] == ["Dentist"]
    assert fake_backend.calendars() == ["Family", "Personal", "Work"]


def test_fake_backend_search_matches_title_location_notes(fake_backend):
    query = CalendarQuery(BASE - timedelta(days=1), BASE + timedelta(days=4))
    assert [e.title for e in fake_backend.search_events("google meet", query)] == ["Standup"]
    assert [e.title for e in fake_backend.search_events("insurance", query)] == ["Dentist"]
    assert fake_backend.search_events("nothing-here", query) == []
    assert fake_backend.search_events("", query) == []


def test_events_from_fixtures_parses_iso_and_rejects_junk():
    events = events_from_fixtures(
        [{"id": "a", "title": "A", "start": "2026-12-15T09:00:00+05:30",
          "end": "2026-12-15T10:00:00+05:30", "calendar": "Work"}]
    )
    assert events[0].start.tzinfo is not None
    with pytest.raises(CalendarError):
        events_from_fixtures([{"title": "bad"}])


# ---------- construction ----------


def test_calendar_disabled_returns_none():
    assert build_calendar_backend({"enabled": False}) is None


def test_fake_backend_selected_by_config():
    backend = build_calendar_backend(
        {
            "enabled": True,
            "backend": "fake",
            "fake": {
                "fixtures": [
                    {"id": "a", "title": "A", "start": "2026-12-15T09:00:00+05:30",
                     "end": "2026-12-15T10:00:00+05:30", "calendar": "Work"}
                ]
            },
        }
    )
    assert isinstance(backend, FakeCalendarBackend)
    assert backend.read_only is True


def test_unknown_backend_raises():
    with pytest.raises(CalendarError, match="unknown calendar.backend"):
        build_calendar_backend({"enabled": True, "backend": "google"})


def test_apple_backend_selected_without_importing_pyobjc():
    backend = build_calendar_backend({"enabled": True, "backend": "apple", "apple": {}})
    assert isinstance(backend, AppleCalendarBackend)
    assert backend.read_only is True


def test_interface_has_no_write_methods():
    forbidden = {"create", "update", "delete", "save", "add_event", "remove"}
    assert forbidden.isdisjoint(dir(CalendarBackend))


# ---------- Apple adapter: PyObjC missing ----------


@pytest.mark.skipif(
    importlib.util.find_spec("EventKit") is not None,
    reason="PyObjC EventKit is installed in this venv; the missing-dep path is moot",
)
def test_apple_backend_without_pyobjc_raises_clean_install_message():
    backend = AppleCalendarBackend({})
    assert backend.available() is False
    with pytest.raises(CalendarError) as err:
        backend.list_events(CalendarQuery(BASE, BASE + timedelta(days=1)))
    msg = str(err.value)
    assert "PyObjC" in msg and "pyobjc-framework-EventKit" in msg
    assert "calendar.backend: fake" in msg


# ---------- Apple adapter: EventKit translation via stub modules ----------


class _NSDate:
    def __init__(self, ts):
        self._ts = ts

    def timeIntervalSince1970(self):
        return self._ts


class _NSDateClass:
    @staticmethod
    def dateWithTimeIntervalSince1970_(ts):
        return _NSDate(ts)


class _TZ:
    def name(self):
        return "Asia/Kolkata"


class _Cal:
    def __init__(self, title):
        self._title = title

    def title(self):
        return self._title


class _RawEvent:
    def __init__(self, eid, title, start, end, cal, all_day=False, location="", notes=""):
        self._eid, self._title = eid, title
        self._start, self._end = _NSDate(start.timestamp()), _NSDate(end.timestamp())
        self._cal, self._all_day = _Cal(cal), all_day
        self._location, self._notes = location, notes

    def eventIdentifier(self):
        return self._eid

    def title(self):
        return self._title

    def startDate(self):
        return self._start

    def endDate(self):
        return self._end

    def calendar(self):
        return self._cal

    def isAllDay(self):
        return self._all_day

    def timeZone(self):
        return _TZ()

    def location(self):
        return self._location

    def notes(self):
        return self._notes


class _StubEK:
    EKEntityTypeEvent = 0
    EKAuthorizationStatusNotDetermined = 0
    EKAuthorizationStatusRestricted = 1
    EKAuthorizationStatusDenied = 2
    EKAuthorizationStatusFullAccess = 3

    def __init__(self, status=3, events=None, calendars=None):
        self.status = status
        self.raw_events = events or []
        self._calendars = [_Cal(c) for c in (calendars or ["Work", "Personal"])]
        self.predicate = None
        self.store = _StubStore(self)

    @property
    def EKEventStore(self):  # noqa: N802 - Objective-C class factory shape
        return _EKStoreFactory(self)


class _EKStoreFactory:
    def __init__(self, ek):
        self.ek = ek

    def alloc(self):
        return self

    def init(self):
        return self.ek.store


class _StubStore:
    def __init__(self, ek):
        self.ek = ek

    def authorizationStatusForEntityType_(self, _entity):
        return self.ek.status

    def calendarsForEntityType_(self, _entity):
        return self.ek._calendars

    def predicateForEventsWithStartDate_endDate_calendars_(self, start, end, calendars):
        self.ek.predicate = (start.timeIntervalSince1970(), end.timeIntervalSince1970(), calendars)
        return self.ek.predicate

    def eventsMatchingPredicate_(self, predicate):
        start, end, cals = predicate
        allowed = {c.title() for c in cals}
        return [
            e for e in self.ek.raw_events
            if e.endDate().timeIntervalSince1970() > start
            and e.startDate().timeIntervalSince1970() < end
            and e.calendar().title() in allowed
        ]


class _FoundationStub:
    NSDate = _NSDateClass


def _stub_modules(ek):
    return {"EventKit": ek, "Foundation": _FoundationStub}


class _InstanceLessStore(_StubStore):
    """PyObjC 13.1 shape: the store instance has no status selector.

    `getattr(store, "authorizationStatusForEntityType_")` raises
    AttributeError exactly like the real EKEventStore instance does, so a
    backend that calls the instance form fails loudly here.
    """

    @property
    def authorizationStatusForEntityType_(self):
        raise AttributeError(
            "'EKEventStore' object has no attribute "
            "'authorizationStatusForEntityType_'"
        )


class _ClassLevelStoreFactory:
    def __init__(self, ek):
        self.ek = ek

    def authorizationStatusForEntityType_(self, _entity):
        return self.ek.status

    def alloc(self):
        return self

    def init(self):
        return self.ek.store


class _ClassMethodEK(_StubEK):
    """Status lives on the EKEventStore class, as in PyObjC 13.1."""

    def __init__(self, status=3, events=None, calendars=None):
        super().__init__(status, events, calendars)
        self.store = _InstanceLessStore(self)

    @property
    def EKEventStore(self):  # noqa: N802 - Objective-C class factory shape
        return _ClassLevelStoreFactory(self)


class _ArityCheckingStore(_StubStore):
    """Rejects the wrong completion-handler prototype like the real bridge."""

    def __init__(self, ek, expected_params):
        super().__init__(ek)
        self.expected_params = expected_params
        self.prompt_granted = True

    def requestFullAccessToEventsWithCompletion_(self, callback):
        if len(inspect.signature(callback).parameters) != self.expected_params:
            raise RuntimeError(
                "BadPrototypeError: callback must take "
                f"{self.expected_params} argument(s)"
            )
        if self.expected_params == 2:
            callback(self.prompt_granted, None)
        else:
            callback(self.prompt_granted)


def test_apple_backend_maps_eventkit_events():
    ek = _StubEK(
        events=[
            _RawEvent("id-1", "Standup", BASE, BASE + timedelta(minutes=30), "Work",
                      location="Meet", notes="daily"),
            _RawEvent("id-2", "Holiday", BASE + timedelta(days=1), BASE + timedelta(days=2),
                      "Personal", all_day=True),
        ]
    )
    backend = AppleCalendarBackend({}, modules=_stub_modules(ek))
    assert backend.available() is True
    events = backend.list_events(CalendarQuery(BASE - timedelta(hours=1), BASE + timedelta(days=3)))
    assert [e.id for e in events] == ["id-1", "id-2"]
    first = events[0]
    assert first.title == "Standup" and first.location == "Meet" and first.notes == "daily"
    assert first.calendar == "Work" and first.tz == "Asia/Kolkata"
    assert first.start.timestamp() == pytest.approx(BASE.timestamp())
    assert events[1].all_day is True


def test_apple_backend_calendar_allowlist_and_unknown_name():
    ek = _StubEK(events=[_RawEvent("id-1", "X", BASE, BASE + timedelta(hours=1), "Personal")])
    backend = AppleCalendarBackend({"calendars": ["Nonexistent"]}, modules=_stub_modules(ek))
    with pytest.raises(CalendarError, match="available"):
        backend.list_events(CalendarQuery(BASE, BASE + timedelta(days=1)))


def test_apple_backend_denied_permission_is_a_clear_error():
    ek = _StubEK(status=_StubEK.EKAuthorizationStatusDenied)
    backend = AppleCalendarBackend({}, modules=_stub_modules(ek))
    with pytest.raises(CalendarError, match="denied"):
        backend.list_events(CalendarQuery(BASE, BASE + timedelta(days=1)))


def test_apple_backend_not_determined_does_not_prompt_by_default():
    ek = _StubEK(status=_StubEK.EKAuthorizationStatusNotDetermined)
    backend = AppleCalendarBackend({}, modules=_stub_modules(ek))
    with pytest.raises(CalendarError, match="not been granted"):
        backend.list_events(CalendarQuery(BASE, BASE + timedelta(days=1)))


# ---------- Apple adapter: PyObjC 13.x class-method / callback shape ----------


def test_apple_backend_reads_status_from_the_eventkit_class_not_the_instance():
    """Regression (ledger 2250): instances lack the status selector in 13.1."""
    ek = _ClassMethodEK(
        events=[_RawEvent("id-1", "Standup", BASE, BASE + timedelta(hours=1), "Work")]
    )
    with pytest.raises(AttributeError):
        ek.store.authorizationStatusForEntityType_  # the real 13.1 instance shape
    backend = AppleCalendarBackend({}, modules=_stub_modules(ek))
    events = backend.list_events(
        CalendarQuery(BASE - timedelta(hours=1), BASE + timedelta(days=1))
    )
    assert [e.id for e in events] == ["id-1"]


def test_apple_backend_class_status_not_determined_is_a_clean_error():
    ek = _ClassMethodEK(status=_StubEK.EKAuthorizationStatusNotDetermined)
    backend = AppleCalendarBackend({}, modules=_stub_modules(ek))
    with pytest.raises(CalendarError, match="not been granted"):
        backend.list_events(CalendarQuery(BASE, BASE + timedelta(days=1)))


def test_authorization_status_missing_everywhere_is_a_clean_error():
    class _EmptyEK:
        EKEntityTypeEvent = 0

    with pytest.raises(CalendarError, match="authorizationStatusForEntityType_"):
        AppleCalendarBackend._authorization_status(object(), _EmptyEK())


def test_apple_backend_request_access_uses_two_arg_completion_handler():
    """PyObjC 13.1 needs (granted, error); a 1-arg callback is BadPrototype."""
    ek = _StubEK(
        status=_StubEK.EKAuthorizationStatusNotDetermined,
        events=[_RawEvent("id-1", "Standup", BASE, BASE + timedelta(hours=1), "Work")],
    )
    ek.store = _ArityCheckingStore(ek, expected_params=2)
    backend = AppleCalendarBackend({"prompt_for_access": True}, modules=_stub_modules(ek))
    events = backend.list_events(
        CalendarQuery(BASE - timedelta(hours=1), BASE + timedelta(days=1))
    )
    assert [e.id for e in events] == ["id-1"]


def test_apple_backend_request_access_tolerates_single_arg_binding():
    ek = _StubEK(status=_StubEK.EKAuthorizationStatusNotDetermined)
    ek.store = _ArityCheckingStore(ek, expected_params=1)
    backend = AppleCalendarBackend({"prompt_for_access": True}, modules=_stub_modules(ek))
    assert backend.list_events(CalendarQuery(BASE, BASE + timedelta(days=1))) == []


def test_apple_backend_request_access_declined_prompt_is_a_clean_error():
    ek = _StubEK(status=_StubEK.EKAuthorizationStatusNotDetermined)
    store = _ArityCheckingStore(ek, expected_params=2)
    store.prompt_granted = False
    ek.store = store
    backend = AppleCalendarBackend({"prompt_for_access": True}, modules=_stub_modules(ek))
    with pytest.raises(CalendarError, match="was not approved"):
        backend.list_events(CalendarQuery(BASE, BASE + timedelta(days=1)))


def test_apple_backend_search_filters_notes():
    ek = _StubEK(
        events=[_RawEvent("id-1", "Dentist", BASE, BASE + timedelta(hours=1), "Personal",
                          notes="bring insurance card")]
    )
    backend = AppleCalendarBackend({}, modules=_stub_modules(ek))
    query = CalendarQuery(BASE - timedelta(hours=1), BASE + timedelta(days=1))
    assert [e.id for e in backend.search_events("insurance", query)] == ["id-1"]


@pytest.mark.skipif(
    importlib.util.find_spec("EventKit") is None,
    reason="PyObjC EventKit not installed in this venv; live calendar read skipped",
)
def test_apple_calendar_live_read_if_permitted():
    """Live check: runs only when PyObjC is installed AND access is granted."""
    backend = AppleCalendarBackend({"prompt_for_access": False})
    assert backend.available() is True
    start = datetime.now().astimezone()
    try:
        events = backend.list_events(CalendarQuery(start, start + timedelta(days=1)))
    except CalendarError as e:
        pytest.skip(f"Calendar permission not granted: {e}")
    assert isinstance(events, list)


# ---------- Apple adapter: live PyObjC (skipped when EventKit is absent) ----------


def _live_eventkit():
    return pytest.importorskip("EventKit")


def _live_status(ek) -> int:
    return int(
        ek.EKEventStore.authorizationStatusForEntityType_(ek.EKEntityTypeEvent)
    )


def test_live_eventkit_authorization_status_via_class_method():
    """PyObjC 13.1: the status selector exists on the class, not the instance."""
    ek = _live_eventkit()
    status = _live_status(ek)
    known = {
        ek.EKAuthorizationStatusNotDetermined,
        ek.EKAuthorizationStatusRestricted,
        ek.EKAuthorizationStatusDenied,
        ek.EKAuthorizationStatusAuthorized,
        getattr(ek, "EKAuthorizationStatusFullAccess", -1),
        getattr(ek, "EKAuthorizationStatusWriteOnly", -1),
    }
    assert status in known
    store = ek.EKEventStore.alloc().init()
    assert AppleCalendarBackend._authorization_status(store, ek) == status
    assert isinstance(status, int)


def test_live_calendar_without_grant_raises_clean_not_granted_error():
    """The live path must fail with a clean CalendarError, never AttributeError."""
    ek = _live_eventkit()
    if _live_status(ek) != ek.EKAuthorizationStatusNotDetermined:
        pytest.skip(
            "this machine already has a Calendar authorization decision; "
            "the notDetermined path is moot"
        )
    backend = AppleCalendarBackend({"prompt_for_access": False})
    start = datetime.now().astimezone()
    with pytest.raises(CalendarError) as err:
        backend.list_events(CalendarQuery(start, start + timedelta(days=1)))
    msg = str(err.value)
    assert "not been granted" in msg
    assert "AttributeError" not in msg
    assert "BadPrototypeError" not in msg


# ---------- tools ----------


def test_calendar_tools_list_and_search(fake_backend):
    reg = ToolRegistry()
    for spec in build_calendar_tools(fake_backend):
        reg.register(spec)
    assert sorted(reg.names()) == ["list_calendar_events", "search_calendar"]

    out = reg.execute(
        "list_calendar_events",
        {"start": BASE.isoformat(), "end": (BASE + timedelta(days=1)).isoformat()},
    )
    assert "Standup" in out and "Dentist" not in out

    found = reg.execute(
        "search_calendar",
        {"query": "insurance", "start": BASE.isoformat(),
         "end": (BASE + timedelta(days=3)).isoformat()},
    )
    assert "Dentist" in found


def test_calendar_tools_bad_range_returns_error_string(fake_backend):
    reg = ToolRegistry()
    for spec in build_calendar_tools(fake_backend):
        reg.register(spec)
    out = reg.execute(
        "list_calendar_events",
        {"start": BASE.isoformat(), "end": (BASE - timedelta(days=1)).isoformat()},
    )
    assert out.startswith("error:") and "end must be after start" in out


def test_calendar_tools_default_range_is_next_day(fake_backend):
    reg = ToolRegistry()
    for spec in build_calendar_tools(fake_backend):
        reg.register(spec)
    out = reg.execute("list_calendar_events", {})
    assert out.startswith("no calendar events") or "- " in out


def test_calendar_tool_schemas_are_read_only():
    reg = ToolRegistry()
    for spec in build_calendar_tools(FakeCalendarBackend([])):
        reg.register(spec)
    schema_text = str(reg.schemas()).lower()
    for verb in ("create", "update", "delete", "cancel"):
        assert verb not in schema_text


def test_calendar_tools_register_in_the_main_registry(fake_backend):
    from jarvis.tools import build_tool_registry

    reg = build_tool_registry({"sandbox_dir": "/tmp/jarvis-test"}, calendar=fake_backend)
    assert "list_calendar_events" in reg.names()
    assert "search_calendar" in reg.names()


# ---------- config ----------


def test_shipped_config_calendar_disabled_by_default(cfg):
    cal = cfg.calendar_cfg()
    assert cal["enabled"] is False
    assert cal["backend"] == "apple"
    assert cal["read_only"] is True
    assert build_calendar_backend(cal) is None


def test_config_enables_fake_calendar(make_cfg):
    cal_cfg = make_cfg(
        calendar={
            "enabled": True,
            "backend": "fake",
            "read_only": True,
            "fake": {"fixtures": [
                {"id": "a", "title": "A", "start": "2026-12-15T09:00:00+05:30",
                 "end": "2026-12-15T10:00:00+05:30"},
            ]},
        }
    ).calendar_cfg()
    backend = build_calendar_backend(cal_cfg)
    assert isinstance(backend, FakeCalendarBackend)


def test_config_rejects_unknown_calendar_backend(make_cfg):
    from jarvis.config import ConfigError

    with pytest.raises(ConfigError, match="calendar.backend"):
        make_cfg(calendar={"enabled": True, "backend": "outlook"})


def test_config_rejects_calendar_write_mode(make_cfg):
    from jarvis.config import ConfigError

    with pytest.raises(ConfigError, match="read_only"):
        make_cfg(calendar={"enabled": True, "backend": "apple", "read_only": False})


def test_config_rejects_malformed_fixture(make_cfg):
    from jarvis.config import ConfigError

    with pytest.raises(ConfigError, match="fixtures"):
        make_cfg(calendar={"enabled": True, "backend": "fake",
                           "fake": {"fixtures": [{"title": "no start"}]}})
