"""Tier 0 reads and the small tier 1 OS-state helpers of system access (row 2401, lane K5).

Every function takes the same injectable ``runner(argv, timeout) -> CommandResult`` as ``desktop_control``,
so tests never touch the real machine, and returns a ``ControlResult`` in the shared vocabulary:
``verified`` (every field was read), ``unverified`` (some field could not be read: it is left empty and the
detail says so), ``failed``. Nothing here changes the machine except ``dark_mode_set`` and ``lock_screen``
(tier 1, reversible or confirmed by the caller).

Processes are reported by name and pid only: a command line can hold a password, so it is never read.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
from typing import Callable

from .desktop_control import (
    ControlResult,
    CommandResult,
    _fail,
    _is_helper_name,
    _ok,
    run_command,
)

Runner = Callable[[list[str], float], CommandResult]
MAX_PROCESSES = 20
DEFAULT_PROCESSES = 5
FIELD_TIMEOUT_S = 8.0
MAX_TEXT = 4000


def _run(runner: Runner, argv: list[str], timeout: float = FIELD_TIMEOUT_S) -> CommandResult:
    try:
        return runner(list(argv), timeout)
    except Exception as exc:  # noqa: BLE001 - a runner failure is one missing field
        return CommandResult(list(argv), 126, error=f"{type(exc).__name__}")


def _out(res: CommandResult) -> str:
    return (res.stdout or "")[:MAX_TEXT] if res.ok else ""


def _num(text: str, default=None):
    """A percentage read from a probe: finite and non-negative, or the default.

    ``float("nan")``/``float("inf")`` are valid Python numbers but invalid JSON, and a negative share of a
    CPU or a memory is never real, so a damaged ``ps`` line leaves the field at the default.
    """
    try:
        value = float(text)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value) or value < 0:
        return default
    return value


def _uptime_text(seconds: int) -> str:
    days, rest = divmod(max(0, int(seconds)), 86400)
    hours, rest = divmod(rest, 3600)
    minutes = rest // 60
    parts = []
    if days:
        parts.append(f"{days} day{'s' if days != 1 else ''}")
    if hours or days:
        parts.append(f"{hours} hour{'s' if hours != 1 else ''}")
    if not days:
        parts.append(f"{minutes} min")
    return ", ".join(parts)


def _read_os(runner: Runner) -> str | None:
    text = _out(_run(runner, ["sw_vers"]))
    name = re.search(r"ProductName:\s*(.{1,40})", text)
    ver = re.search(r"ProductVersion:\s*([\d.]{1,20})", text)
    build = re.search(r"BuildVersion:\s*(\w{1,20})", text)
    if not (name and ver):
        return None
    return f"{name.group(1).strip()} {ver.group(1)}" + (f" ({build.group(1)})" if build else "")


def _read_uptime(runner: Runner, clock: Callable[[], float]) -> tuple[int | None, str | None]:
    match = re.search(r"sec\s*=\s*(\d{1,12})", _out(_run(runner, ["sysctl", "-n", "kern.boottime"])))
    if not match:
        return None, None
    seconds = int(clock()) - int(match.group(1))
    if seconds < 0:
        return None, None
    return seconds, _uptime_text(seconds)


def _read_memory(runner: Runner) -> dict | None:
    total_text = _out(_run(runner, ["sysctl", "-n", "hw.memsize"])).strip()
    total = int(total_text) if total_text.isdigit() else 0
    vm = _out(_run(runner, ["vm_stat"]))
    page = re.search(r"page size of (\d+) bytes", vm)
    if not total or not page:
        return None
    size = int(page.group(1))

    def pages(label: str) -> int:
        match = re.search(rf"{label}:\s+(\d+)", vm)
        return int(match.group(1)) if match else 0

    used = (pages("Pages active") + pages("Pages wired down") + pages("Pages occupied by compressor")) * size
    used = min(used, total)
    return {"total_gb": round(total / 1024**3, 1), "used_gb": round(used / 1024**3, 1),
            "used_percent": round(100 * used / total, 1)}


def _read_battery(runner: Runner) -> dict | None:
    text = _out(_run(runner, ["pmset", "-g", "batt"]))
    source = re.search(r"Now drawing from '([^']{1,40})'", text)
    if not source:
        return None
    percent = re.search(r"(\d{1,3})%", text)
    value = int(percent.group(1)) if percent else None
    if value is not None and not 0 <= value <= 100:
        value = None  # a charge outside 0-100 is a bad read, not a reading
    charging = None
    if percent:
        charging = "Battery" not in source.group(1) and "discharging" not in text
    return {"percent": value, "charging": charging, "source": source.group(1)}


def _read_network(runner: Runner) -> dict | None:
    route = _run(runner, ["route", "-n", "get", "default"])
    if route.error and route.returncode in (126, 127):
        return None
    up = route.ok and "interface:" in (route.stdout or "")
    device = "en0"
    listing = _out(_run(runner, ["networksetup", "-listallhardwareports"]))
    found = re.search(r"Hardware Port:\s*(?:Wi-?Fi|AirPort)\s*\n\s*Device:\s*(\w{1,10})", listing, re.I)
    if found:
        device = found.group(1)
    result = {"up": bool(up), "ssid": None, "interface": device}
    if not up:
        return result
    raw = _out(_run(runner, ["networksetup", "-getairportnetwork", device]))
    match = re.search(r"Current (?:Wi-?Fi|AirPort) Network:\s*(.{1,64})", raw)
    if match:
        ssid = match.group(1).strip()
        if ssid.casefold() in ("<redacted>", "redacted"):
            result["ssid_hidden"] = True  # macOS hides the name without Location permission
        else:
            result["ssid"] = "".join(ch for ch in ssid if ch.isprintable())
    return result


def system_info(
    runner: Runner | None = None,
    *,
    clock: Callable[[], float] = time.time,
    load_avg: Callable[[], tuple] = os.getloadavg,
    disk_usage: Callable[[str], tuple] = shutil.disk_usage,
    cpu_count: Callable[[], int | None] = os.cpu_count,
) -> ControlResult:
    """CPU, memory, disk, battery, uptime, network (up/down + Wi-Fi name) and OS version. Read-only."""
    runner = runner or run_command
    data: dict = {}
    missing: list[str] = []
    data["os"] = _read_os(runner)
    seconds, uptime = _read_uptime(runner, clock)
    data["uptime_seconds"], data["uptime"] = seconds, uptime
    try:
        la = load_avg()
        cores = int(cpu_count() or 0) or None
        data["cpu"] = {"cores": cores, "load_1m": round(float(la[0]), 2)}
        ps = _out(_run(runner, ["ps", "-Ao", "pid=,pcpu=,pmem=,comm="]))
        busy = sum(_num(line.split(None, 3)[1], 0.0) for line in ps.splitlines() if len(line.split(None, 3)) >= 4)
        if cores and ps:
            data["cpu"]["busy_percent"] = round(min(100.0, busy / cores), 1)
    except Exception:  # noqa: BLE001
        data["cpu"] = None
    data["memory"] = _read_memory(runner)
    try:
        total, used, free = disk_usage("/")[:3]
        data["disk"] = {"total_gb": round(total / 1e9, 1), "free_gb": round(free / 1e9, 1),
                        "used_percent": round(100 * (total - free) / total, 1) if total else None}
    except Exception:  # noqa: BLE001
        data["disk"] = None
    data["battery"] = _read_battery(runner)
    data["network"] = _read_network(runner)
    for key in ("os", "uptime", "cpu", "memory", "disk", "battery", "network"):
        if not data.get(key):
            missing.append(key)
    if len(missing) == 7:
        return _fail("system_info", "could not read anything about this Mac")
    bits = []
    if data["os"]:
        bits.append(data["os"])
    if data["uptime"]:
        bits.append(f"up {data['uptime']}")
    cpu = data["cpu"]
    if cpu and cpu.get("busy_percent") is not None:
        bits.append(f"CPU about {cpu['busy_percent']}% busy")
    if data["memory"]:
        bits.append(f"memory {data['memory']['used_percent']}% used")
    if data["disk"]:
        bits.append(f"disk {data['disk']['free_gb']} GB free")
    if data["battery"] and data["battery"].get("percent") is not None:
        bits.append(f"battery {data['battery']['percent']}%" + (" charging" if data["battery"]["charging"] else ""))
    net = data["network"]
    if net:
        bits.append("network up" + (f" ({net['ssid']})" if net.get("ssid") else "") if net["up"] else "network down")
    detail = "; ".join(bits)
    if missing:
        detail += f" (could not read: {', '.join(missing)})"
    # a Mac with no battery or no Wi-Fi is normal: only a probe that failed outright counts as missing
    res = _ok("system_info", detail, verified=not missing, data=data)
    return res


def _procs(runner: Runner) -> list[dict] | None:
    res = _run(runner, ["ps", "-Ao", "pid=,pcpu=,pmem=,comm="])
    if not res.ok:
        return None
    rows = []
    for line in (res.stdout or "").splitlines()[:5000]:
        parts = line.split(None, 3)
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        name = os.path.basename(parts[3].strip()) or parts[3].strip()
        rows.append({"pid": int(parts[0]), "name": "".join(ch for ch in name if ch.isprintable())[:60],
                     "cpu_percent": _num(parts[1], 0.0), "mem_percent": _num(parts[2], 0.0)})
    return rows


def top_processes(runner: Runner | None = None, by="cpu", limit=DEFAULT_PROCESSES) -> ControlResult:
    """The busiest processes by cpu or memory: name + pid + percentages only (never the command line)."""
    runner = runner or run_command
    if by not in ("cpu", "mem"):
        return _fail("top_processes", "sort by 'cpu' or 'mem'")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        return _fail("top_processes", f"limit must be a whole number from 1 to {MAX_PROCESSES}")
    limit = min(limit, MAX_PROCESSES)
    rows = _procs(runner)
    if rows is None:
        return _fail("top_processes", "could not read the process list")
    key = "cpu_percent" if by == "cpu" else "mem_percent"
    rows.sort(key=lambda r: (-r[key], r["pid"]))
    top = rows[:limit]
    detail = f"top {len(top)} by {by}: " + ", ".join(f"{r['name']} ({r[key]}%)" for r in top)
    return _ok("top_processes", detail, verified=True, data={"processes": top, "sorted_by": by})


def running_apps(runner: Runner | None = None) -> ControlResult:
    """Apps the person can see running (not background helpers)."""
    runner = runner or run_command
    res = _run(runner, ["osascript", "-e",
                        ('tell application "System Events" to get name of every application process '
                        "whose background only is false")], 15.0)
    if not res.ok:
        why = (res.stderr or res.error or "unknown error").strip()[:160]
        return _fail("running_apps", f"cannot list apps (Automation permission for System Events may be missing): {why}")
    names = []
    for raw in (res.stdout or "").strip().split(", "):
        name = "".join(ch for ch in raw.strip() if ch.isprintable())[:80]
        if name and not _is_helper_name(name) and name not in names:
            names.append(name)
    names.sort(key=str.casefold)
    return _ok("running_apps", f"{len(names)} app(s) open: " + ", ".join(names), verified=True, data={"apps": names})


# ---- tier 1 helpers ---------------------------------------------------------------------------

_DARK_GET = 'tell application "System Events" to tell appearance preferences to get dark mode'
_DARK_SET = 'tell application "System Events" to tell appearance preferences to set dark mode to {}'


def _dark_get(runner: Runner) -> bool | None:
    res = _run(runner, ["osascript", "-e", _DARK_GET], 10.0)
    word = (res.stdout or "").strip().casefold() if res.ok else ""
    return True if word == "true" else False if word == "false" else None


def dark_mode_get(runner: Runner | None = None) -> ControlResult:
    state = _dark_get(runner or run_command)
    if state is None:
        return _fail("dark_mode_get", "cannot read dark mode (Automation permission for System Events may be missing)")
    return _ok("dark_mode_get", f"dark mode is {'on' if state else 'off'}", verified=True, data={"dark": state})


def dark_mode_set(runner: Runner | None, on) -> ControlResult:
    """Switch dark mode on/off (``None`` flips it). Reads before and after; ``data['before']`` feeds the undo."""
    runner = runner or run_command
    if on is not None and not isinstance(on, bool):
        return _fail("dark_mode_set", f"dark mode must be true, false or toggle; got {on!r}")
    before = _dark_get(runner)
    if before is None:
        return _fail("dark_mode_set", "cannot read dark mode first (Automation permission for System Events may be missing); nothing changed")
    target = (not before) if on is None else on
    res = _run(runner, ["osascript", "-e", _DARK_SET.format("true" if target else "false")], 10.0)
    if not res.ok:
        return _fail("dark_mode_set", f"could not change dark mode: {(res.stderr or res.error or '').strip()[:160]}",
                     command=list(res.argv))
    after = _dark_get(runner)
    if after != target:
        return _fail("dark_mode_set", f"asked for dark mode {'on' if target else 'off'} but re-read {after}",
                     command=list(res.argv))
    out = _ok("dark_mode_set", f"dark mode {'on' if target else 'off'} (verified)", verified=True,
              command=list(res.argv), data={"before": before, "after": after})
    return out


def focus_status(home: str | None = None) -> ControlResult:
    """Whether a Focus / Do Not Disturb mode is on, read from the file macOS keeps. Never guesses."""
    home = home or os.path.expanduser("~")
    path = os.path.join(home, "Library", "DoNotDisturb", "DB", "Assertions.json")
    unknown = ControlResult("focus_status", True, False,
                            "I could not read the Focus state (macOS keeps it private); check Control Centre",
                            data={"active": None, "mode": None})
    try:
        with open(path, "rb") as handle:
            raw = json.loads(handle.read(500_000).decode("utf-8", errors="replace"))
        records = raw["data"][0]["storeAssertionRecords"]
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return unknown
    if not isinstance(records, list):
        return unknown
    if not records:
        return _ok("focus_status", "no Focus mode is on", verified=True, data={"active": False, "mode": None})
    ident = ""
    try:
        ident = str(records[0]["assertionDetails"]["assertionDetailsModeIdentifier"])
    except (KeyError, TypeError):
        pass  # no focus mode identifier in the record
    mode = "Do Not Disturb" if "donotdisturb" in ident.casefold() else (ident.rsplit(".", 1)[-1] or "a Focus mode")
    return _ok("focus_status", f"Focus is on: {mode}", verified=True, data={"active": True, "mode": mode})


def lock_screen(runner: Runner | None = None) -> ControlResult:
    """Put the display to sleep, which locks the Mac when it asks for the password straight away."""
    runner = runner or run_command
    delay = _run(runner, ["sysadminctl", "-screenLock", "status"], 5.0)
    text = ((delay.stdout or "") + (delay.stderr or "")).casefold()
    immediate = "immediate" in text
    res = _run(runner, ["pmset", "displaysleepnow"], 10.0)
    if not res.ok:
        return _fail("lock_screen", f"could not sleep the display: {(res.stderr or res.error or '').strip()[:160]}",
                     command=list(res.argv))
    note = ("the Mac asks for the password straight away, so it is locked" if immediate else
            "it locks only if your Mac asks for the password when the display wakes (System Settings > Lock Screen)")
    return _ok("lock_screen", f"display put to sleep; {note}", verified=False, command=list(res.argv),
               data={"locks_immediately": immediate if text.strip() else None})
