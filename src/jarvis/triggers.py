"""Trigger rules (HUD feature F-04, ledger row 2487): event -> condition -> allowlisted action.

A rule says: when ``event`` fires and every field in ``when`` matches its matcher,
run exactly one allowlisted action. Nothing here executes a shell, opens a socket
or touches a UI module: the only way an action runs is a callable the caller
injects through :class:`ActionRunners`.

Security rails:

* ``when`` matchers are ``equals`` / ``contains`` / ``regex``. A regex is compiled
  once at load time under a size cap (``MAX_REGEX_CHARS`` source length,
  ``MAX_REGEX_WEIGHT`` compiled-shape budget, ``MAX_REGEX_GROUPS`` groups), and
  nested repetition such as ``(a+)+`` is refused, so a rules file cannot smuggle
  in a pathological pattern.
* ``action.type`` must be one of :data:`ALLOWED_ACTION_TYPES`. An unknown type is
  refused at load (``RuleError``) and refused again at run time.
* ``preset_run`` names are checked against the injected runner's allowlist at load
  and again before every run, so editing the rules file cannot reach a preset the
  app did not offer.
* At most :data:`MAX_RULES` rules. Cooldowns and the last :data:`MAX_HISTORY` runs
  live in one JSON state file written atomically (temp file in the same folder,
  fsync, ``os.replace``, 0600).
* ``TriggerEngine.evaluate`` never raises: a bad rule, a missing runner or an
  exception inside a runner becomes a ``RunResult`` with ``ok=False``.

Files:

* ``rules_path`` - user-edited rules, ``{"rules": [...]}`` (a bare list also
  works). A missing file means "no rules", not an error.
* ``state_path`` - cooldowns + history; defaults to ``<rules stem>.state.json``
  next to the rules file.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

__all__ = [
    "ALLOWED_ACTION_TYPES",
    "ActionRunners",
    "HistoryEntry",
    "MAX_HISTORY",
    "MAX_RULES",
    "RuleError",
    "RunResult",
    "TriggerEngine",
    "TriggerError",
    "TriggerRule",
    "describe_action",
    "load_rules",
]

MAX_RULES = 200
MAX_HISTORY = 100

#: A rule may wait at most 30 days between runs; longer is almost certainly a typo.
MAX_COOLDOWN_S = 30 * 24 * 3600.0

MAX_REGEX_CHARS = 200
MAX_REGEX_GROUPS = 16
#: Budget for the compiled shape: groups, alternations, quantifiers and classes.
MAX_REGEX_WEIGHT = 120

MAX_TITLE = 120
MAX_TEXT = 2000
MAX_WHEN_TEXT = 120

ALLOWED_ACTION_TYPES = ("notify", "task_create", "reminder_create", "preset_run")

_MATCHER_KEYS = ("equals", "contains", "regex")
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}")
_EVENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}")
_FIELD_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,63}")
#: ``(a+)+`` / ``(ab*c)*``: a quantified group that already contains a quantifier.
_NESTED_REPEAT_RE = re.compile(r"\([^()]*[*+][^()]*\)\s*[*+{]")


class TriggerError(ValueError):
    """Base class for trigger configuration errors (always carries a readable message)."""


class RuleError(TriggerError):
    """A rule (or the rules file) does not validate."""


# --------------------------------------------------------------------------- values


def _text(value: object, what: str, *, required: bool = True, limit: int = MAX_TITLE) -> str:
    if value is None:
        if required:
            raise RuleError(f"{what} is required")
        return ""
    if not isinstance(value, str):
        raise RuleError(f"{what} must be a string, got {type(value).__name__}")
    text = value.strip()
    if required and not text:
        raise RuleError(f"{what} is required")
    if len(text) > limit:
        raise RuleError(f"{what} is too long (max {limit} characters)")
    return text


def _number(value: object, what: str, *, minimum: float = 0.0, maximum: float = MAX_COOLDOWN_S) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuleError(f"{what} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise RuleError(f"{what} must be a finite number")
    if number < minimum:
        raise RuleError(f"{what} must be >= {minimum:g}")
    if number > maximum:
        raise RuleError(f"{what} must be <= {maximum:g}")
    return number


def _strict_bool(value: object, what: str) -> bool:
    if not isinstance(value, bool):
        raise RuleError(f"{what} must be true or false, got {type(value).__name__}")
    return value


# --------------------------------------------------------------------------- matchers


@dataclass(frozen=True)
class _Matcher:
    op: str
    value: object
    compiled: re.Pattern[str] | None = None


def _regex_weight(pattern: str) -> int:
    """Count the structural pieces that grow the compiled program (escapes/classes excluded)."""
    weight = 0
    escaped = False
    in_class = False
    for char in pattern:
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if in_class:
            if char == "]":
                in_class = False
            continue
        if char == "[":
            in_class = True
            weight += 1
        elif char in "()[]{}*+?|":
            weight += 1
    return weight


def compile_matcher(pattern: str, what: str) -> re.Pattern[str]:
    """Compile a rule regex under the size caps, with a clear error when it is too big."""
    if len(pattern) > MAX_REGEX_CHARS:
        raise RuleError(f"{what}: regex is too long ({len(pattern)} > {MAX_REGEX_CHARS} characters)")
    weight = _regex_weight(pattern)
    if weight > MAX_REGEX_WEIGHT:
        raise RuleError(f"{what}: regex is too complex for the compiled-size cap ({weight} > {MAX_REGEX_WEIGHT})")
    if _NESTED_REPEAT_RE.search(pattern):
        raise RuleError(f"{what}: nested repetition like '(a+)+' is not allowed (it can backtrack forever)")
    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        raise RuleError(f"{what}: regex is not valid ({exc})") from exc
    if compiled.groups > MAX_REGEX_GROUPS:
        raise RuleError(f"{what}: regex has too many groups ({compiled.groups} > {MAX_REGEX_GROUPS})")
    return compiled


def _normalise_matcher(field_name: str, spec: object) -> _Matcher:
    where = f"when field {field_name!r}"
    if isinstance(spec, Mapping):
        unknown = set(spec) - set(_MATCHER_KEYS)
        if unknown:
            raise RuleError(f"{where}: unknown matcher {', '.join(sorted(map(str, unknown)))}; use equals, contains or regex")
        if len(spec) != 1:
            raise RuleError(f"{where}: give exactly one of equals, contains or regex")
        op, value = next(iter(spec.items()))
    else:
        op, value = "equals", spec

    if op == "equals":
        if isinstance(value, (Mapping, list, tuple, set)):
            raise RuleError(f"{where}: equals needs a plain value (string, number, true/false or null)")
        return _Matcher("equals", value)
    if op == "contains":
        text = _text(value, f"{where}: contains", limit=MAX_TEXT)
        return _Matcher("contains", text)
    # op == "regex": Mapping keys are validated above, so anything else is "regex".
    text = _text(value, f"{where}: regex", limit=MAX_REGEX_CHARS)
    return _Matcher("regex", text, compile_matcher(text, f"{where}: regex"))


def _lookup(payload: Mapping, field_name: str) -> tuple[bool, object]:
    """Field value from a payload; ``"a.b"`` walks nested mappings, a literal ``"a.b"`` key wins."""
    if field_name in payload:
        return True, payload[field_name]
    value: object = payload
    for part in field_name.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return False, None
        value = value[part]
    return True, value


def _equals(value: object, expected: object) -> bool:
    if isinstance(value, bool) or isinstance(expected, bool):
        return isinstance(value, bool) and isinstance(expected, bool) and value is expected
    if isinstance(value, (int, float)) and isinstance(expected, (int, float)):
        return value == expected
    if isinstance(value, str) and isinstance(expected, str):
        return value == expected
    return value is None and expected is None


def _contains(value: object, needle: str) -> bool:
    if value is None:
        return False
    if isinstance(value, (list, tuple, set)):
        return any(_equals(item, needle) for item in value)
    return needle in (value if isinstance(value, str) else str(value))


def _match_value(matcher: _Matcher, value: object) -> bool:
    if matcher.op == "equals":
        return _equals(value, matcher.value)
    if matcher.op == "contains":
        return _contains(value, str(matcher.value))
    if isinstance(value, (Mapping, list, tuple, set)) or value is None:
        return False
    text = value if isinstance(value, str) else str(value)
    return bool(matcher.compiled and matcher.compiled.search(text))


# --------------------------------------------------------------------------- action


def _params(raw: object, kind: str, allowed: tuple[str, ...], where: str) -> dict:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise RuleError(f"{where}: action.params must be an object, got {type(raw).__name__}")
    unknown = set(raw) - set(allowed)
    if unknown:
        raise RuleError(f"{where}: unknown {kind} parameter(s) {', '.join(sorted(map(str, unknown)))}; allowed: {', '.join(allowed)}")
    return dict(raw)


def _validate_action(raw: object, where: str) -> dict:
    if not isinstance(raw, Mapping):
        raise RuleError(f"{where}: action must be an object with type and params")
    unknown = set(raw) - {"type", "params"}
    if unknown:
        raise RuleError(f"{where}: unknown action key(s) {', '.join(sorted(map(str, unknown)))}; use type and params")
    kind = raw.get("type")
    if not isinstance(kind, str) or not kind.strip():
        raise RuleError(f"{where}: action.type is required")
    kind = kind.strip()
    if kind not in ALLOWED_ACTION_TYPES:
        raise RuleError(
            f"{where}: unknown action type {kind!r}; allowed: {', '.join(ALLOWED_ACTION_TYPES)}"
        )

    if kind == "notify":
        params = _params(raw.get("params"), kind, ("title", "text"), where)
        return {
            "type": kind,
            "params": {
                "title": _text(params.get("title"), f"{where}: notify.title", limit=MAX_TITLE),
                "text": _text(params.get("text"), f"{where}: notify.text", limit=MAX_TEXT),
            },
        }
    if kind == "task_create":
        params = _params(raw.get("params"), kind, ("title", "note"), where)
        return {
            "type": kind,
            "params": {
                "title": _text(params.get("title"), f"{where}: task_create.title", limit=MAX_TITLE),
                "note": _text(params.get("note"), f"{where}: task_create.note", required=False, limit=MAX_TEXT),
            },
        }
    if kind == "reminder_create":
        params = _params(raw.get("params"), kind, ("text", "when"), where)
        return {
            "type": kind,
            "params": {
                "text": _text(params.get("text"), f"{where}: reminder_create.text", limit=MAX_TEXT),
                "when": _text(params.get("when"), f"{where}: reminder_create.when", limit=MAX_WHEN_TEXT),
            },
        }
    params = _params(raw.get("params"), kind, ("name",), where)
    return {
        "type": kind,
        "params": {"name": _text(params.get("name"), f"{where}: preset_run.name", limit=64)},
    }


def describe_action(action: Mapping) -> str:
    """Short, log-safe rendering: ``notify(title='Build failed', text='...')``."""
    params = action.get("params") if isinstance(action, Mapping) else None
    bits = ""
    if isinstance(params, Mapping):
        bits = ", ".join(f"{key}={str(value)[:60]!r}" for key, value in params.items())
    return f"{action.get('type') if isinstance(action, Mapping) else '?'}({bits})"


# --------------------------------------------------------------------------- rules


@dataclass(frozen=True)
class TriggerRule:
    """One event -> condition -> action rule. Build with :meth:`from_dict` to validate."""

    id: str
    name: str
    event: str
    when: dict
    action: dict
    cooldown_s: float = 0.0
    enabled: bool = True
    _matchers: tuple = field(default=(), repr=False, compare=False)

    @classmethod
    def from_dict(cls, raw: object, *, index: int | None = None) -> TriggerRule:
        where = f"rule #{index}" if index is not None else "rule"
        if not isinstance(raw, Mapping):
            raise RuleError(f"{where}: must be an object, got {type(raw).__name__}")
        allowed_keys = {"id", "name", "event", "when", "action", "cooldown_s", "enabled"}
        unknown = set(raw) - allowed_keys
        if unknown:
            raise RuleError(f"{where}: unknown key(s) {', '.join(sorted(map(str, unknown)))}; allowed: {', '.join(sorted(allowed_keys))}")

        rule_id = _text(raw.get("id"), f"{where}: id", limit=64)
        if not _ID_RE.fullmatch(rule_id):
            raise RuleError(f"rule {rule_id!r}: id must be 1-64 characters of letters, digits, '_', '.', ':' or '-'")
        where = f"rule {rule_id!r}"

        name = _text(raw.get("name"), f"{where}: name", limit=MAX_TITLE)
        event = _text(raw.get("event"), f"{where}: event", limit=64)
        if not _EVENT_RE.fullmatch(event):
            raise RuleError(f"{where}: event must be 1-64 characters of letters, digits, '_', '.', ':' or '-'")

        when_raw = raw.get("when")
        if when_raw is None:
            when_raw = {}
        if not isinstance(when_raw, Mapping):
            raise RuleError(f"{where}: when must be an object of field -> matcher")
        matchers: list[tuple[str, _Matcher]] = []
        when: dict = {}
        for field_name, spec in when_raw.items():
            if not isinstance(field_name, str) or not _FIELD_RE.fullmatch(field_name):
                raise RuleError(f"{where}: when field {field_name!r} must be 1-64 characters of letters, digits, '_', '.', ':' or '-'")
            matchers.append((field_name, _normalise_matcher(field_name, spec)))
            when[field_name] = spec

        action = _validate_action(raw.get("action"), where)
        cooldown_s = _number(raw.get("cooldown_s", 0.0), f"{where}: cooldown_s")
        enabled = _strict_bool(raw.get("enabled", True), f"{where}: enabled")
        return cls(
            id=rule_id,
            name=name,
            event=event,
            when=when,
            action=action,
            cooldown_s=cooldown_s,
            enabled=enabled,
            _matchers=tuple(matchers),
        )

    def matches(self, payload: Mapping) -> bool:
        """True when every ``when`` field is present and matches; an empty ``when`` always matches."""
        for field_name, matcher in self._matchers:
            found, value = _lookup(payload, field_name)
            if not found or not _match_value(matcher, value):
                return False
        return True

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "event": self.event,
            "when": dict(self.when),
            "action": {"type": self.action["type"], "params": dict(self.action["params"])},
            "cooldown_s": self.cooldown_s,
            "enabled": self.enabled,
        }


def load_rules(path: str | Path) -> list[TriggerRule]:
    """Read and validate a rules file. Missing/empty file -> ``[]``; anything invalid -> ``RuleError``."""
    p = Path(path).expanduser()
    try:
        text = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise RuleError(f"cannot read rules file {p}: {exc}") from exc
    if not text.strip():
        return []
    try:
        raw = json.loads(text)
    except ValueError as exc:
        raise RuleError(f"{p} is not valid JSON: {exc}") from exc

    if isinstance(raw, Mapping):
        unknown = set(raw) - {"rules", "version"}
        if unknown:
            raise RuleError(f"{p}: unknown top-level key(s) {', '.join(sorted(map(str, unknown)))}; use 'rules'")
        items = raw.get("rules", [])
    elif isinstance(raw, list):
        items = raw
    else:
        raise RuleError(f"{p}: expected an object with a 'rules' list")
    if not isinstance(items, list):
        raise RuleError(f"{p}: 'rules' must be a list")
    if len(items) > MAX_RULES:
        raise RuleError(f"{p}: {len(items)} rules; the maximum is {MAX_RULES}")

    rules: list[TriggerRule] = []
    seen: dict[str, int] = {}
    for index, item in enumerate(items, 1):
        rule = TriggerRule.from_dict(item, index=index)
        if rule.id in seen:
            raise RuleError(f"rule {rule.id!r}: duplicate id (also rule #{seen[rule.id]})")
        seen[rule.id] = index
        rules.append(rule)
    return rules


# --------------------------------------------------------------------------- results


@dataclass(frozen=True)
class RunResult:
    """Outcome for one rule. ``rule`` is the rule id; ``skipped_reason`` says why nothing ran."""

    rule: str
    ok: bool
    detail: str = ""
    skipped_reason: str | None = None


@dataclass(frozen=True)
class HistoryEntry:
    time: str
    rule: str
    event: str
    ok: bool
    detail: str


# --------------------------------------------------------------------------- runners


@dataclass(frozen=True)
class ActionRunners:
    """The only callables an action may reach. Everything is injected; nothing is imported here.

    Each runner takes the action's params as keywords (``notify(title=..., text=...)``)
    and may return ``None``, a short detail string, or ``(ok, detail)``. Raising is a
    failure, never a crash of the engine.

    ``presets`` is the allowlist for ``preset_run``; pass ``presets.PRESET_NAMES`` or
    whatever the app actually offers.
    """

    notify: Callable[..., object] | None = None
    task_create: Callable[..., object] | None = None
    reminder_create: Callable[..., object] | None = None
    preset_run: Callable[..., object] | None = None
    presets: Iterable[str] = ()

    def __post_init__(self) -> None:
        names = []
        for name in self.presets or ():
            if not isinstance(name, str) or not name.strip():
                raise TriggerError(f"preset allowlist entries must be non-empty strings, got {name!r}")
            if name.strip() not in names:
                names.append(name.strip())
        object.__setattr__(self, "presets", tuple(names))

    @property
    def allowed_presets(self) -> frozenset[str]:
        return frozenset(self.presets)

    @property
    def preset_names(self) -> tuple[str, ...]:
        return tuple(self.presets)

    @classmethod
    def from_mapping(cls, mapping: Mapping) -> ActionRunners:
        """Build from ``{"notify": fn, ..., "presets": [...]}``; unknown keys are a clear error."""
        unknown = set(mapping) - set(ALLOWED_ACTION_TYPES) - {"presets"}
        if unknown:
            raise TriggerError(
                f"unknown runner key(s) {', '.join(sorted(map(str, unknown)))}; allowed: "
                f"{', '.join(ALLOWED_ACTION_TYPES)}, presets"
            )
        values = {kind: mapping.get(kind) for kind in ALLOWED_ACTION_TYPES}
        for kind, value in values.items():
            if value is not None and not callable(value):
                raise TriggerError(f"runner {kind!r} must be callable, got {type(value).__name__}")
        return cls(presets=mapping.get("presets") or (), **values)

    def get(self, kind: str) -> Callable[..., object] | None:
        return getattr(self, kind, None) if kind in ALLOWED_ACTION_TYPES else None


# --------------------------------------------------------------------------- state


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)


def _write_json_atomic(path: Path, data: Mapping) -> None:
    """Temp file in the same folder, fsync, ``os.replace``; 0600 like the other Jarvis state files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".triggers-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(data), handle, ensure_ascii=False, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass  # best-effort cleanup; the original error is re-raised
        raise


# --------------------------------------------------------------------------- engine


class TriggerEngine:
    """Evaluate events against the rules in ``rules_path`` and run allowlisted actions.

    ``evaluate`` is the only entry point at run time. It returns one ``RunResult`` per
    rule that matched the event and its condition (plus a synthetic ``"<engine>"``
    result for a bad event/payload or an internal error). Cooldown-blocked rules are
    reported with ``skipped_reason="cooldown"``; in dry-run mode actions are described
    but never run and no state is written.
    """

    def __init__(
        self,
        rules_path: str | Path,
        runners: ActionRunners | Mapping | None = None,
        *,
        dry_run: bool = False,
        state_path: str | Path | None = None,
        clock: Callable[[], datetime] | None = None,
    ):
        self.rules_path = Path(rules_path).expanduser()
        state = Path(state_path).expanduser() if state_path is not None else self.rules_path.with_name(
            self.rules_path.stem + ".state.json"
        )
        self.state_path = state
        if runners is None:
            self.runners = ActionRunners()
        elif isinstance(runners, ActionRunners):
            self.runners = runners
        elif isinstance(runners, Mapping):
            self.runners = ActionRunners.from_mapping(runners)
        else:
            raise TriggerError(f"runners must be ActionRunners or a mapping, got {type(runners).__name__}")
        self.dry_run = bool(dry_run)
        self._clock = clock or _utcnow
        self._lock = threading.RLock()
        self._rules: tuple[TriggerRule, ...] = ()
        self._cooldowns: dict[str, str] = {}
        self._history: list[dict] = []
        self.reload()  # validates + checks runner availability; raises RuleError
        self._load_state()

    # -- rules ---------------------------------------------------------

    @property
    def rules(self) -> tuple[TriggerRule, ...]:
        return self._rules

    def reload(self) -> tuple[TriggerRule, ...]:
        """Re-read the rules file. On a bad file the previous rules stay in place and ``RuleError`` is raised."""
        rules = load_rules(self.rules_path)
        self._check_runners(rules)
        with self._lock:
            self._rules = tuple(rules)
        return self._rules

    def _check_runners(self, rules: list[TriggerRule]) -> None:
        allowed = self.runners.allowed_presets
        for rule in rules:
            if rule.action["type"] != "preset_run":
                continue
            name = rule.action["params"]["name"]
            if name not in allowed:
                offered = ", ".join(sorted(allowed)) or "none"
                raise RuleError(
                    f"rule {rule.id!r}: preset {name!r} is not offered by the runner (allowed: {offered})"
                )

    # -- state ---------------------------------------------------------

    def _load_state(self) -> None:
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, Mapping):
            return
        cooldowns = raw.get("cooldowns")
        if isinstance(cooldowns, Mapping):
            self._cooldowns = {str(key): str(value) for key, value in cooldowns.items() if isinstance(value, str)}
        history = raw.get("history")
        if isinstance(history, list):
            entries = []
            for item in history:
                entry = self._clean_history_entry(item)
                if entry is not None:
                    entries.append(entry)
            self._history = entries[-MAX_HISTORY:]

    @staticmethod
    def _clean_history_entry(item: object) -> dict | None:
        if not isinstance(item, Mapping):
            return None
        try:
            return {
                "time": str(item["time"]),
                "rule": str(item["rule"]),
                "event": str(item["event"]),
                "ok": bool(item["ok"]),
                "detail": str(item.get("detail", "")),
            }
        except KeyError:
            return None

    def save_state(self) -> None:
        """Persist cooldowns + history now (called automatically after a run)."""
        with self._lock:
            payload = {"version": 1, "cooldowns": dict(self._cooldowns), "history": list(self._history[-MAX_HISTORY:])}
            _write_json_atomic(self.state_path, payload)

    def _save_state_quietly(self) -> None:
        try:
            self.save_state()
        except Exception:  # noqa: BLE001 - read-only home: cooldowns/history stay in memory, the run still counts
            pass

    def history(self) -> tuple[HistoryEntry, ...]:
        """Read-only view of the last ``MAX_HISTORY`` real runs, oldest first."""
        with self._lock:
            return tuple(HistoryEntry(**entry) for entry in self._history)

    # -- evaluation ----------------------------------------------------

    def evaluate(self, event: object, payload: Mapping | None = None) -> list[RunResult]:
        """Run every matching rule for ``event``. Never raises.

        Cooldown-blocked rules come back with ``skipped_reason="cooldown"``; in
        dry-run mode nothing runs and results carry ``skipped_reason="dry_run"``.
        """
        try:
            results, changed = self._evaluate(event, payload)
        except Exception as exc:  # noqa: BLE001 - a trigger engine must never take the app down
            return [
                RunResult(
                    rule="<engine>",
                    ok=False,
                    detail=f"{type(exc).__name__}: {exc}",
                    skipped_reason="engine_error",
                )
            ]
        if changed:
            self._save_state_quietly()
        return results

    def _evaluate(self, event: object, payload: Mapping | None) -> tuple[list[RunResult], bool]:
        if not isinstance(event, str) or not event.strip():
            return [RunResult("<engine>", False, "event must be a non-empty string", "bad_event")], False
        event_name = event.strip()
        if payload is None:
            data: Mapping = {}
        elif isinstance(payload, Mapping):
            data = payload
        else:
            return [RunResult("<engine>", False, f"payload must be an object, got {type(payload).__name__}", "bad_payload")], False

        results: list[RunResult] = []
        changed = False
        now = _as_utc(self._clock())
        with self._lock:
            for rule in self._rules:
                if not rule.enabled or rule.event != event_name:
                    continue
                if not rule.matches(data):
                    continue
                remaining = self._cooldown_remaining(rule, now)
                if remaining > 0:
                    results.append(
                        RunResult(
                            rule.id,
                            False,
                            f"cooldown: {remaining:.0f}s of {rule.cooldown_s:.0f}s remaining",
                            "cooldown",
                        )
                    )
                    continue
                if self.dry_run:
                    results.append(
                        RunResult(rule.id, False, f"would run {describe_action(rule.action)}", "dry_run")
                    )
                    continue
                try:
                    ok, detail = self._run_action(rule)
                except Exception as exc:  # noqa: BLE001 - one malformed rule must not hide the rest
                    ok, detail = False, f"rule failed: {type(exc).__name__}: {exc}"
                self._record(rule, event_name, ok, detail, now)
                changed = True
                results.append(RunResult(rule.id, ok, detail, None if ok else "action_failed"))
        return results, changed

    def _cooldown_remaining(self, rule: TriggerRule, now: datetime) -> float:
        if rule.cooldown_s <= 0:
            return 0.0
        stored = self._cooldowns.get(rule.id)
        if not stored:
            return 0.0
        try:
            last = _as_utc(datetime.fromisoformat(stored))
        except ValueError:
            return 0.0
        elapsed = (now - last).total_seconds()
        if elapsed < 0:
            return 0.0  # clock moved backwards: do not block for weeks
        return max(0.0, rule.cooldown_s - elapsed)

    def _run_action(self, rule: TriggerRule) -> tuple[bool, str]:
        action = rule.action
        kind = action.get("type")
        params = action.get("params") or {}
        if kind not in ALLOWED_ACTION_TYPES:
            return False, f"refused unknown action type {kind!r}"
        if kind == "preset_run" and params.get("name") not in self.runners.allowed_presets:
            return False, f"refused preset {params.get('name')!r}: not offered by the runner"
        runner = self.runners.get(kind)
        if runner is None:
            return False, f"no runner wired for action type {kind!r}"
        try:
            value = runner(**params)
        except Exception as exc:  # noqa: BLE001 - a runner failure is a result, not a crash
            return False, f"runner failed: {type(exc).__name__}: {exc}"
        if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], bool):
            return value[0], str(value[1])
        if isinstance(value, str):
            return True, value
        if value is False:
            return False, "runner reported failure"
        return True, describe_action(action)

    def _record(self, rule: TriggerRule, event: str, ok: bool, detail: str, now: datetime) -> None:
        # The cooldown starts on any real attempt (success or failure) so a broken action cannot loop.
        self._cooldowns[rule.id] = now.isoformat()
        self._history.append(
            {
                "time": now.isoformat(timespec="seconds"),
                "rule": rule.id,
                "event": event,
                "ok": bool(ok),
                "detail": detail,
            }
        )
        if len(self._history) > MAX_HISTORY:
            del self._history[: len(self._history) - MAX_HISTORY]
