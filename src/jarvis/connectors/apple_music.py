"""Apple Music now-playing (read-only, osascript).

The script checks ``application "Music" is running`` first, so reading the
state never launches the app. Permission problems close a PermissionGate
(no prompt loop).
"""

from __future__ import annotations

from .common import (
    ConnectorError, PermissionGate, clean_text, looks_like_permission_problem, mark_untrusted, run_osascript,
)

_SCRIPT = '''if application "Music" is running then
  tell application "Music"
    set st to player state as text
    if st is "stopped" then return "stopped"
    set tr to current track
    return st & (ASCII character 31) & (name of tr) & (ASCII character 31) & (artist of tr) & (ASCII character 31) & (album of tr)
  end tell
else
  return "not running"
end if'''


class MusicConnector:
    def __init__(self, runner=None, gate: PermissionGate | None = None, timeout_s: float = 10.0):
        self.runner = runner
        self.gate = gate or PermissionGate("Music")
        self.timeout_s = float(timeout_s)

    def now_playing(self) -> str:
        if not self.gate.allowed():
            return self.gate.status_text()
        code, out, err = run_osascript(["osascript", "-e", _SCRIPT], self.runner, self.timeout_s)
        if code != 0:
            if looks_like_permission_problem(code, err):
                self.gate.deny(err)
                return self.gate.status_text()
            raise ConnectorError(f"Music could not be read: {clean_text(err, 160) or 'osascript failed'}")
        text = out.strip()
        if text == "not running":
            return "Apple Music is not running."
        if text == "stopped" or not text:
            return "Apple Music is stopped (nothing playing)."
        state, _, rest = text.partition("\x1f")
        parts = (rest.split("\x1f") + ["", "", ""])[:3]
        name, artist, album = parts
        return mark_untrusted("Apple Music", f"{state}: {name} by {artist} (album: {album})")
