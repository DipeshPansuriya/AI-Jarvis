"""AI-OS native desktop app: Tkinter only, no HTTP server, no browser.

    jarvis desktop [--config config/jarvis.yaml] [--voice-log out/voice.log]

What it does in one process:

  * a real window (dark theme, left rail, panels: Overview, Chat, Memory,
    Reminders, Calendar, Media, Browser, Settings);
  * Chat talks to the configured LLM stage directly, off the UI thread, and a
    Mic button records with sounddevice -> STT -> LLM -> TTS -> afplay;
  * the wake word runs in a background thread on the same VoicePipeline, so
    "hey jarvis" answers without a shell loop;
  * Settings edits the user override (`~/.jarvis/config.yaml`) with validation
    before write - the tracked config file is never touched;
  * audio replies are written to `~/.jarvis/voice/reply.wav` (never the repo,
    which may sit behind a macOS TCC Desktop gate) and played with afplay;
  * a first-run microphone check asks macOS once, logs exactly which binary is
    responsible, and tells the user what to do if access was denied.

Every panel reads the shared collectors in `dashboard_data.py`, the same ones
the optional web dashboard uses, so the two surfaces cannot drift apart.
"""

from __future__ import annotations

import argparse
import queue
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import tkinter as tk
from tkinter import messagebox, ttk

from . import doctor
from .dashboard_data import DashboardData
from .desktop_control import ControlResult, DesktopController
from .stages.reasoning import public_reply_text
from .native_common import (
    VOICE_DIR_ENV,  # noqa: F401 - re-exported for `desktop.VOICE_DIR_ENV`
    AppLog,
    LevelMeter,
    has_override,
    path_name,  # noqa: F401 - re-exported, used by the voice log line
    play_wav,
    record_clip,
    reply_path,
    voice_dir,
)
from .settings import Field, SettingsStore, get_path, tts_model_value
from .settings import (  # noqa: F401 - aliases keep the UI methods terse
    calendar_choices as st_calendar_choices,
    mail_accounts_view as st_mail_accounts_view,
    remove_mail_account as st_remove_mail_account,
    save_calendar_selection as st_save_calendar_selection,
    save_mail_account as st_save_mail_account,
    set_default_mail_account as st_set_default_mail_account,
    test_mail_account as st_test_mail_account,
)

__all__ = ["DesktopApp", "main", "play_wav", "reply_path", "voice_dir"]

BG = "#0f1116"
BG_ALT = "#161a22"
BG_RAIL = "#0b0d12"
FG = "#e7ecf3"
FG_MUTED = "#8b97a8"
ACCENT = "#4f9cf9"
OK = "#3ecf8e"
BAD = "#f2757a"
BORDER = "#232a36"

VOICE_DIR_ENV = "JARVIS_VOICE_DIR"  # re-exported from native_common above


class DesktopApp:
    """The whole native app. One window, one process, no network listener."""

    def __init__(self, root: tk.Tk, config_path: str, voice_log: str | None = None,
                 app_log: str | None = None, enable_wake: bool = True):
        self.root = root
        self.config_path = str(config_path)
        self.store = SettingsStore(config_path)
        self.data = DashboardData(config_path)
        self.log = AppLog(app_log)
        self.voice_log_path = Path(voice_log).expanduser() if voice_log else None
        if self.voice_log_path is not None:
            self.voice_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.enable_wake = enable_wake

        self.events: queue.Queue = queue.Queue()
        self.history: list[dict] = []
        self._pipeline = None
        self._pipeline_error: str | None = None
        self._pipeline_lock = threading.Lock()
        self._running = True
        self._wake_thread: threading.Thread | None = None
        self._wake_paused = False
        self._recording = False
        self._panel_builders: dict[str, Callable[[], None]] = {}
        self._panel_refresh: dict[str, Callable[[], None]] = {}
        self._slider_labels: dict[str, tk.Label] = {}
        self._input_device = self._configured_device()
        self.meter = LevelMeter(device=self._input_device)
        self._meter_after: str | None = None
        # One input client at a time: the mic check runs first, then the wake
        # loop and the level meter. Opening two PortAudio input streams while
        # the permission probe is running can block, so both wait for it.
        self._mic_ready = False
        # Peak of the most recent wake-window capture. The wake loop owns the
        # one input stream; the meter displays what that stream heard instead
        # of opening a second client (two PortAudio inputs block each other).
        self._last_capture_peak = 0.0
        self._current_panel = "overview"
        self._config_widgets: dict[str, tuple[Field, object, object]] = {}
        self._config_original: dict[str, object] = {}
        self._config_groups: list = []
        self._llm_profile_shown = ""
        self.controller = DesktopController()

        self.root.title("AI-OS")
        self.root.geometry("1180x760")
        self.root.minsize(940, 620)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

        self._build_theme()
        self._build_shell()
        self._show_panel("overview")

        self.log.write(f"desktop app started (config={self.config_path})")
        self.log.write(f"voice dir={voice_dir()} reply={reply_path()}")

        self.root.after(100, self._drain_events)
        self._start_mic_check()

    # -- shell ------------------------------------------------------------

    def _build_theme(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:  # pragma: no cover - unusual Tk builds
            pass
        style.configure("TFrame", background=BG)
        style.configure("Rail.TFrame", background=BG_RAIL)
        style.configure("Card.TFrame", background=BG_ALT)
        style.configure("TLabel", background=BG, foreground=FG, font=("Helvetica", 12))
        style.configure("Muted.TLabel", background=BG, foreground=FG_MUTED, font=("Helvetica", 11))
        style.configure("Title.TLabel", background=BG, foreground=FG, font=("Helvetica", 20, "bold"))
        style.configure("H2.TLabel", background=BG_ALT, foreground=FG, font=("Helvetica", 13, "bold"))
        style.configure("TButton", background=BG_ALT, foreground=FG, borderwidth=0, padding=7)
        style.map("TButton", background=[("active", "#22304a")])
        style.configure("Accent.TButton", background=ACCENT, foreground="#08131f")
        style.map("Accent.TButton", background=[("active", "#6fb1ff")])
        style.configure("TEntry", fieldbackground=BG_ALT, foreground=FG, insertcolor=FG)
        style.configure("TCombobox", fieldbackground=BG_ALT, foreground=FG, background=BG_ALT)
        style.configure("TCheckbutton", background=BG, foreground=FG)
        style.configure("TRadiobutton", background=BG, foreground=FG)
        style.configure("TLabelframe", background=BG, bordercolor=BORDER)
        style.configure("TLabelframe.Label", background=BG, foreground=FG_MUTED)
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("Vertical.TScrollbar", background=BG_ALT, troughcolor=BG)

    def _build_shell(self) -> None:
        rail = tk.Frame(self.root, bg=BG_RAIL, width=190)
        rail.pack(side="left", fill="y")
        rail.pack_propagate(False)

        brand = tk.Label(rail, text="AI-OS", bg=BG_RAIL, fg=FG,
                         font=("Helvetica", 19, "bold"), anchor="w")
        brand.pack(fill="x", padx=18, pady=(20, 2))
        tk.Label(rail, text="local · on this Mac", bg=BG_RAIL, fg=FG_MUTED,
                 font=("Helvetica", 10), anchor="w").pack(fill="x", padx=18, pady=(0, 16))

        self._nav_buttons: dict[str, tk.Button] = {}
        for key, label in (
            ("overview", "Overview"),
            ("chat", "Chat"),
            ("memory", "Memory"),
            ("reminders", "Reminders"),
            ("calendar", "Calendar"),
            ("media", "Media"),
            ("browser", "Browser"),
            ("accounts", "Mail & calendars"),
            ("control", "Desktop control"),
            ("config", "Settings"),
        ):
            button = tk.Button(
                rail, text=label, anchor="w", bd=0, relief="flat",
                bg=BG_RAIL, fg=FG_MUTED, activebackground=BG_ALT,
                activeforeground=FG, font=("Helvetica", 12), padx=18, pady=8,
                command=lambda k=key: self._show_panel(k),
            )
            button.pack(fill="x")
            self._nav_buttons[key] = button

        self.status_var = tk.StringVar(value="starting…")
        self.status_label = tk.Label(rail, textvariable=self.status_var, bg=BG_RAIL,
                                     fg=FG_MUTED, font=("Helvetica", 10), anchor="w",
                                     wraplength=160, justify="left")
        self.status_label.pack(side="bottom", fill="x", padx=18, pady=14)

        self.body = tk.Frame(self.root, bg=BG)
        self.body.pack(side="left", fill="both", expand=True)

        self.header = tk.Frame(self.body, bg=BG)
        self.header.pack(fill="x", padx=24, pady=(18, 6))
        self.title_var = tk.StringVar(value="Overview")
        tk.Label(self.header, textvariable=self.title_var, bg=BG, fg=FG,
                 font=("Helvetica", 21, "bold"), anchor="w").pack(side="left")

        # In-window banner: permission state and one-action hints. Never modal,
        # so a launch can never hang waiting for a click.
        self.banner_var = tk.StringVar(value="")
        self.banner = tk.Label(
            self.body, textvariable=self.banner_var, bg="#2a2118", fg="#f0c987",
            font=("Helvetica", 11), anchor="w", justify="left", wraplength=930,
            padx=14, pady=8,
        )

        self.content = tk.Frame(self.body, bg=BG)
        self.content.pack(fill="both", expand=True, padx=24, pady=(0, 18))

        self._panels: dict[str, tk.Frame] = {}
        for key, builder in (
            ("overview", self._build_overview),
            ("chat", self._build_chat),
            ("memory", self._build_memory),
            ("reminders", self._build_reminders),
            ("calendar", self._build_calendar),
            ("media", self._build_media),
            ("browser", self._build_browser),
            ("accounts", self._build_accounts),
            ("control", self._build_control),
            ("config", self._build_config),
        ):
            frame = tk.Frame(self.content, bg=BG)
            self._panels[key] = frame
            self._panel_builders[key] = lambda f=frame, b=builder: b(f)

    # -- panel plumbing ---------------------------------------------------

    def _show_panel(self, key: str) -> None:
        if key not in self._panels:
            key = "overview"
        for name, frame in self._panels.items():
            frame.pack_forget()
        panel = self._panels[key]
        panel.pack(fill="both", expand=True)
        if key not in self._panel_refresh:
            self._panel_builders[key]()
        self._panel_refresh[key]()
        self._current_panel = key
        titles = {
            "overview": "Overview", "chat": "Chat", "memory": "Memory",
            "reminders": "Reminders", "calendar": "Calendar", "media": "Media",
            "browser": "Browser", "accounts": "Mail & calendars",
            "control": "Desktop control", "config": "Settings",
        }
        self.title_var.set(titles[key])
        for name, button in self._nav_buttons.items():
            active = name == key
            button.configure(bg=BG_ALT if active else BG_RAIL,
                             fg=FG if active else FG_MUTED,
                             font=("Helvetica", 12, "bold") if active else ("Helvetica", 12))

    def _run_bg(self, work, done=None, label: str | None = None) -> None:
        """Run `work()` off the UI thread; `done(result)` on the UI thread."""
        def runner() -> None:
            try:
                result = work()
            except Exception as exc:  # noqa: BLE001 - surfaces in the window, never crashes
                self.events.put(("error", label or "task", f"{type(exc).__name__}: {exc}"))
                return
            if done is not None:
                self.events.put(("call", done, result))

        threading.Thread(target=runner, daemon=True).start()

    def _drain_events(self) -> None:
        try:
            while True:
                kind, *payload = self.events.get_nowait()
                if kind == "call":
                    fn, arg = payload
                    fn(arg)
                elif kind == "status":
                    self.status_var.set(str(payload[0]))
                elif kind == "error":
                    where, message = payload
                    self.status_var.set(f"{where}: {message}")
                    self.log.write(f"error in {where}: {message}")
                elif kind == "voice":
                    self._write_voice_log(str(payload[0]))
                elif kind == "chat":
                    role, text = payload
                    self._append_chat(role, text)
        except queue.Empty:
            pass
        if self._running:
            self.root.after(100, self._drain_events)

    def _write_voice_log(self, message: str) -> None:
        self.status_var.set(message)
        if self.voice_log_path is None:
            return
        try:
            with self.voice_log_path.open("a", encoding="utf-8") as handle:
                stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                handle.write(f"[{stamp}] {message}\n")
        except OSError:
            pass  # logging is best effort

    # -- banners -----------------------------------------------------------

    def _show_banner(self, text: str, bad: bool = False) -> None:
        try:
            self.banner_var.set(text)
            self.banner.configure(bg="#2a1618" if bad else "#2a2118",
                                  fg="#f2a2a6" if bad else "#f0c987")
            self.banner.pack(fill="x", padx=24, pady=(0, 8), before=self.content)
        except tk.TclError:  # pragma: no cover - window already gone
            pass

    def _hide_banner(self) -> None:
        try:
            self.banner.pack_forget()
        except tk.TclError:  # pragma: no cover
            pass

    # -- overview ---------------------------------------------------------

    def _build_overview(self, parent: tk.Frame) -> None:
        grid = tk.Frame(parent, bg=BG)
        grid.pack(fill="both", expand=True)
        self._overview_vars: dict[str, tk.StringVar] = {}
        cards = [
            ("llm", "Model"), ("voice", "Voice"), ("memory", "Memory"),
            ("reminders", "Reminders"), ("calendar", "Calendar"), ("media", "Media"),
        ]
        for index, (key, label) in enumerate(cards):
            card = tk.Frame(grid, bg=BG_ALT, highlightthickness=1, highlightbackground=BORDER)
            card.grid(row=index // 3, column=index % 3, sticky="nsew", padx=(0, 12), pady=(0, 12))
            tk.Label(card, text=label.upper(), bg=BG_ALT, fg=FG_MUTED,
                     font=("Helvetica", 10, "bold"), anchor="w").pack(fill="x", padx=16, pady=(14, 2))
            var = tk.StringVar(value="…")
            tk.Label(card, textvariable=var, bg=BG_ALT, fg=FG, font=("Helvetica", 15, "bold"),
                     anchor="w", justify="left", wraplength=260).pack(fill="x", padx=16, pady=(0, 4))
            detail = tk.StringVar(value="")
            tk.Label(card, textvariable=detail, bg=BG_ALT, fg=FG_MUTED, font=("Helvetica", 10),
                     anchor="w", justify="left", wraplength=260).pack(fill="x", padx=16, pady=(0, 14))
            self._overview_vars[key] = var
            self._overview_vars[key + "_detail"] = detail
        for column in range(3):
            grid.columnconfigure(column, weight=1, uniform="cards")
        for row in range(2):
            grid.rowconfigure(row, weight=1)

        mic_row = tk.Frame(parent, bg=BG_ALT, highlightthickness=1, highlightbackground=BORDER)
        mic_row.pack(fill="x", pady=(0, 10))
        tk.Label(mic_row, text="MICROPHONE", bg=BG_ALT, fg=FG_MUTED,
                 font=("Helvetica", 10, "bold")).pack(side="left", padx=(14, 10), pady=10)
        self.meter_canvas = tk.Canvas(mic_row, height=12, bg="#0a0c11", highlightthickness=0, bd=0)
        self.meter_canvas.pack(side="left", fill="x", expand=True, pady=10)
        self.meter_bar = self.meter_canvas.create_rectangle(0, 0, 0, 12, fill=OK, width=0)
        self.meter_var = tk.StringVar(value="—")
        tk.Label(mic_row, textvariable=self.meter_var, bg=BG_ALT, fg=FG_MUTED,
                 font=("Menlo", 10), width=22, anchor="e").pack(side="left", padx=(10, 14))

        bar = tk.Frame(parent, bg=BG)
        bar.pack(fill="x", pady=(6, 0))
        self._overview_note = tk.StringVar(value="")
        tk.Label(bar, textvariable=self._overview_note, bg=BG, fg=FG_MUTED,
                 font=("Helvetica", 10), anchor="w").pack(side="left")
        ttk.Button(bar, text="Refresh", command=self._refresh_overview).pack(side="right")

        self._panel_refresh["overview"] = self._refresh_overview
        if self._meter_after is None and self._running:
            self._meter_after = self.root.after(200, self._update_meter)

    def _update_meter(self) -> None:
        self._meter_after = None
        if not self._running:
            return
        wake_active = bool(self._wake_thread and self._wake_thread.is_alive())
        if (not wake_active and self._mic_ready and self._current_panel == "overview"
                and not self.meter.running and not self.meter.error):
            self.meter.start()
        if wake_active:
            import math

            peak = max(0.0, min(1.0, float(self._last_capture_peak)))
            db = 20.0 * math.log10(peak) if peak > 1e-6 else -120.0
        else:
            peak, db = self.meter.level()
        try:
            width = max(1, self.meter_canvas.winfo_width())
            filled = int(width * min(1.0, peak / 0.2))  # 0.2 peak = full bar
            self.meter_canvas.coords(self.meter_bar, 0, 0, filled, 12)
            colour = BAD if peak < 0.01 else (OK if peak > 0.05 else "#e0b052")
            self.meter_canvas.itemconfigure(self.meter_bar, fill=colour)
            state = "silent" if peak < 0.01 else "hearing you"
            if self.meter.error:
                self.meter_var.set("mic unavailable")
            else:
                window = " (5 s window)" if wake_active else ""
                self.meter_var.set(f"peak {peak:.4f} · {db:6.1f} dB · {state}{window}")
        except tk.TclError:  # pragma: no cover - window closing
            return
        if self._running:
            self._meter_after = self.root.after(200, self._update_meter)

    def _refresh_overview(self) -> None:
        def work() -> dict:
            status = self.data.status()
            memory = self.data.memory(k=1)
            reminders = self.data.reminders()
            calendar = self.data.calendar(days=1)
            media = self.data.media()
            return {"status": status, "memory": memory, "reminders": reminders,
                    "calendar": calendar, "media": media}

        def done(payload: dict) -> None:
            status = payload["status"]
            llm = status["llm"]
            self._overview_vars["llm"].set(llm["profile"])
            self._overview_vars["llm_detail"].set(f"{llm['model']}\n{llm['base_url']}")
            wake = status.get("wake_word")
            self._overview_vars["voice"].set("wake word on" if wake else "push-to-talk")
            self._overview_vars["voice_detail"].set(
                f"STT {status['stages']['stt']} · TTS {status['stages']['tts']}\n"
                f"replies: {reply_path()}"
            )
            memory = payload["memory"]
            self._overview_vars["memory"].set(
                f"{memory.get('chunks', 0)} chunks" if not memory.get("error") else "unavailable"
            )
            self._overview_vars["memory_detail"].set(memory.get("error") or memory.get("db", ""))
            reminders = payload["reminders"]
            self._overview_vars["reminders"].set(
                f"{reminders.get('pending', 0)} pending" if not reminders.get("error") else "unavailable"
            )
            self._overview_vars["reminders_detail"].set(
                reminders.get("error") or f"{reminders.get('total', 0)} total"
            )
            calendar = payload["calendar"]
            self._overview_vars["calendar"].set(
                f"{calendar.get('today_count', 0)} today" if not calendar.get("error") else "unavailable"
            )
            self._overview_vars["calendar_detail"].set(
                calendar.get("error") or f"backend {calendar.get('backend')}"
            )
            media = payload["media"]
            self._overview_vars["media"].set(f"${media.get('used_usd', 0):.2f} used")
            self._overview_vars["media_detail"].set(
                f"cap ${media.get('cap_usd', 0):.2f}/mo · {media.get('count', 0)} calls"
            )
            self._overview_note.set(f"config {status['config']}")

        self._run_bg(work, done, label="overview")

    # -- chat -------------------------------------------------------------

    def _build_chat(self, parent: tk.Frame) -> None:
        frame = tk.Frame(parent, bg=BG)
        frame.pack(fill="both", expand=True)

        self.chat_text = tk.Text(frame, bg=BG_ALT, fg=FG, insertbackground=FG, wrap="word",
                                 bd=0, padx=16, pady=14, font=("Helvetica", 12),
                                 state="disabled", highlightthickness=1,
                                 highlightbackground=BORDER)
        self.chat_text.pack(fill="both", expand=True)
        self.chat_text.tag_configure("user", foreground=ACCENT, font=("Helvetica", 12, "bold"))
        self.chat_text.tag_configure("assistant", foreground=FG)
        self.chat_text.tag_configure("system", foreground=FG_MUTED, font=("Helvetica", 10))

        entry_row = tk.Frame(frame, bg=BG)
        entry_row.pack(fill="x", pady=(10, 0))
        self.chat_entry = tk.Entry(entry_row, bg=BG_ALT, fg=FG, insertbackground=FG, bd=0,
                                   font=("Helvetica", 13), highlightthickness=1,
                                   highlightbackground=BORDER)
        self.chat_entry.pack(side="left", fill="x", expand=True, ipady=9, padx=(0, 8))
        self.chat_entry.bind("<Return>", lambda _e: self._send_chat())
        self.send_button = ttk.Button(entry_row, text="Send", style="Accent.TButton",
                                      command=self._send_chat)
        self.send_button.pack(side="left", padx=(0, 8))
        self.mic_button = ttk.Button(entry_row, text="Mic", command=self._mic_turn)
        self.mic_button.pack(side="left")

        self.chat_status = tk.StringVar(value="")
        tk.Label(frame, textvariable=self.chat_status, bg=BG, fg=FG_MUTED,
                 font=("Helvetica", 10), anchor="w").pack(fill="x", pady=(6, 0))

        self._append_chat("system", "Chat with your local model. Enter sends; Mic records a spoken turn.")
        self._panel_refresh["chat"] = lambda: self.chat_entry.focus_set()

    def _append_chat(self, role: str, text: str) -> None:
        self.chat_text.configure(state="normal")
        if role == "assistant":
            # Never render reasoning/thinking (row 2327).
            text = public_reply_text(text)
            if not text.strip():
                self.chat_text.configure(state="disabled")
                return
        prefix = {"user": "You", "assistant": "AI-OS", "system": "·"}.get(role, role)
        self.chat_text.insert("end", f"{prefix}\n", (role,))
        self.chat_text.insert("end", f"{text.strip()}\n\n")
        self.chat_text.configure(state="disabled")
        self.chat_text.see("end")

    def _send_chat(self) -> None:
        text = self.chat_entry.get().strip()
        if not text:
            return
        self.chat_entry.delete(0, "end")
        self._append_chat("user", text)
        self.history.append({"role": "user", "content": text})
        self.chat_status.set("thinking…")
        self.send_button.state(["disabled"])

        def work():
            return self.data.chat(text, history=self.history[:-1])

        def done(payload: dict) -> None:
            self.send_button.state(["!disabled"])
            if not payload.get("ok"):
                message = payload.get("error") or "chat failed"
                hint = payload.get("hint") or ""
                self.chat_status.set(message + (f" — {hint}" if hint else ""))
                self._append_chat("system", f"error: {message}")
                return
            reply = public_reply_text(payload["data"].get("reply", ""))
            if not reply.strip():
                self.chat_status.set("no answer")
                return
            elapsed = payload["data"].get("elapsed_ms", 0)
            self.history.append({"role": "assistant", "content": reply})
            self._append_chat("assistant", reply)
            self.chat_status.set(f"{payload['data'].get('profile')} · {elapsed} ms")

        self._run_bg(work, done, label="chat")

    def _configured_device(self):
        """`wake.push_to_talk.device` (name or index), None = system default."""
        try:
            value = self.data.cfg().raw.get("wake", {}).get("push_to_talk", {}).get("device")
        except Exception:  # noqa: BLE001 - a broken config still gets the default mic
            return None
        if value in (None, "", "default"):
            return None
        if isinstance(value, str) and value.isdigit():
            return int(value)
        return value

    # -- microphone turns --------------------------------------------------

    def _mic_turn(self) -> None:
        if self._recording:
            return
        seconds = self._push_to_talk_seconds()
        self._recording = True
        self.mic_button.state(["disabled"])
        self.chat_status.set(f"recording {seconds:.0f}s…")
        self._write_voice_log(f"recording {seconds:.0f}s from the microphone")

        def work():
            clip = record_clip(seconds, device=self._input_device)
            pipe = self._get_pipeline()
            return pipe.run_clip(clip, reply_path())

        def done(result) -> None:
            self._recording = False
            self.mic_button.state(["!disabled"])
            if isinstance(result, Exception):
                self.chat_status.set(f"mic failed: {result}")
                self._append_chat("system", f"mic error: {result}")
                return
            self._append_chat("user", result.transcript_text)
            reply = public_reply_text(result.reply_text)
            if not reply.strip():
                self._append_chat("system", "no answer")
                return
            self._append_chat("assistant", reply)
            self.history.append({"role": "user", "content": result.transcript_text})
            self.history.append({"role": "assistant", "content": reply})
            self.chat_status.set(f"reply saved to {result.output_path}")
            self._play_reply()

        self._run_bg(work, done, label="mic")

    def _push_to_talk_seconds(self) -> float:
        try:
            cfg = self.data.cfg()
            ptt = ((cfg.raw.get("wake") or {}).get("push_to_talk") or {})
            return float(ptt.get("duration_s") or 5.0)
        except Exception:  # noqa: BLE001 - a broken config still gets a mic
            return 5.0

    def _play_reply(self) -> None:
        path = reply_path()
        if not path.is_file():
            return
        self._run_bg(lambda: play_wav(path), self._played, label="afplay")

    def _played(self, result) -> None:
        code, detail = result
        if code == 0:
            self._write_voice_log(f"played reply ({path_name(reply_path())}, afplay exit 0)")
        else:
            self._write_voice_log(f"afplay failed (exit {code}): {detail}")

    # -- voice pipeline + wake word ---------------------------------------

    def _get_pipeline(self):
        with self._pipeline_lock:
            if self._pipeline is not None:
                return self._pipeline
            if self._pipeline_error:
                raise RuntimeError(self._pipeline_error)
            from .pipeline import VoicePipeline

            try:
                self._pipeline = VoicePipeline.from_config(self.data.cfg())
            except Exception as exc:  # noqa: BLE001 - shown in the window
                self._pipeline_error = f"{type(exc).__name__}: {exc}"
                raise
            return self._pipeline

    def _start_wake_thread(self) -> None:
        def loop() -> None:
            try:
                pipe = self._get_pipeline()
            except Exception as exc:  # noqa: BLE001
                self.events.put(("error", "wake", f"voice pipeline unavailable: {exc}"))
                self.events.put(("status", "wake word off (pipeline unavailable)"))
                return
            self.events.put(("status", 'listening for "hey jarvis"'))
            while self._running:
                if self._wake_paused:
                    time.sleep(0.2)
                    continue
                self.events.put(("voice", 'Listening for "hey jarvis"…'))
                try:
                    clip = pipe.wake.capture_utterance(mode="mic")
                    try:
                        import numpy as np

                        samples = np.asarray(getattr(clip, "samples", []), dtype="float32")
                        if samples.size:
                            self._last_capture_peak = float(
                                min(1.0, np.max(np.abs(np.nan_to_num(samples))))
                            )
                    except Exception:  # noqa: BLE001 - the meter is optional
                        pass
                except Exception as exc:  # noqa: BLE001 - WakeError and friends
                    self.events.put(("voice", f"no wake word or voice error; listening again ({exc})"))
                    time.sleep(1.0)
                    continue
                event = getattr(pipe.wake, "last_event", None)
                if event is not None:
                    self.events.put(("voice", f"wake detected (score {event.score:.2f}); transcribing…"))
                else:
                    self.events.put(("voice", "wake detected; transcribing…"))
                started = time.monotonic()
                try:
                    self.events.put(("status", "heard you - thinking…"))
                    result = pipe.run_clip(clip, reply_path())
                except Exception as exc:  # noqa: BLE001 - stage errors are normal here
                    self.events.put(("voice", f"voice error: {exc}"))
                    time.sleep(0.5)
                    continue
                # voice.log never holds what was said, only how much (review 2, M2).
                self.events.put(("voice", f"transcript: {len(result.transcript_text)} characters"))
                self.events.put(("voice", f"reply ({result.llm_profile}): {len(result.reply_text)} characters"))
                self.events.put(("voice", f"reply ready ({time.monotonic() - started:.1f}s)"))
                self.events.put(("chat", ("user", result.transcript_text)))
                self.events.put(("chat", ("assistant", result.reply_text)))
                code, detail = play_wav(result.output_path)
                if code == 0:
                    self.events.put(("voice", "played reply (afplay exit 0)"))
                else:
                    self.events.put(("voice", f"afplay failed (exit {code}): {detail}"))
                self.events.put(("status", 'listening for "hey jarvis"'))

        self._wake_thread = threading.Thread(target=loop, name="wake", daemon=True)
        self._wake_thread.start()

    # -- microphone permission (TCC) --------------------------------------

    def _start_mic_check(self) -> None:
        """One guided microphone step: explain, then let macOS ask.

        Not modal: the explanation is an in-window banner and the real request
        runs off the UI thread, so a launch never hangs waiting for a click.
        The request happens once (marker file) and only while the decision is
        notDetermined.
        """
        marker = Path("~/.jarvis/.mic-asked").expanduser()
        first_run = not marker.exists()

        def work() -> dict:
            return doctor.run_mic_check(request=False, timeout_s=30.0,
                                        device=self._input_device)

        def after_initial(payload: dict) -> None:
            granted = payload.get("granted")
            peak = payload.get("peak")
            peak_text = f"{peak:.4f}" if isinstance(peak, (int, float)) else "n/a"
            self.log.write(f"mic binary: {payload['venv_python']}")
            self.log.write(f"mic venv python3.12: {payload.get('venv_python_312')}")
            self.log.write(f"mic responsible binary: {payload['responsible_binary']}")
            if payload.get("device_ok"):
                self.log.write(f"mic device: {payload.get('device') or 'default input'}")
            elif payload.get("device_error"):
                self.log.write(f"mic device: open failed - {payload['device_error']}")
            # Measured, not guessed: this is the line to tune from.
            self.log.write(f"mic tcc status: {payload.get('status')}")
            self.log.write(f"mic check: peak={peak_text} granted={granted}")
            self._mic_ready = True
            if self.enable_wake and self._wake_thread is None:
                self._start_wake_thread()
            if granted:
                self._hide_banner()
                return
            if payload.get("device_error"):
                self._mic_blocked_banner("device open failed", detail=str(payload["device_error"]))
                return
            if not first_run:
                self._mic_silent_banner(peak_text)
                return
            self._show_banner(
                "Microphone: AI-OS listens for \"hey jarvis\" and answers out loud. "
                "macOS will ask once in a moment — click Allow. macOS never lets an "
                "app grant this itself."
            )
            self.root.after(1200, lambda: self._request_mic_once(marker))

        self._run_bg(work, after_initial, label="mic check")

    def _request_mic_once(self, marker: Path) -> None:
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(datetime.now().isoformat(timespec="seconds") + "\n")
        except OSError:
            pass  # without the marker the step is only offered again

        def work() -> dict:
            return doctor.run_mic_check(request=True, timeout_s=60.0,
                                        device=self._input_device)

        def done(result: dict) -> None:
            peak = result.get("peak")
            peak_text = f"{peak:.4f}" if isinstance(peak, (int, float)) else "n/a"
            granted = result.get("granted")
            self.log.write(f"mic check: peak={peak_text} granted={granted}")
            if result.get("status_detail"):
                self.log.write(f"mic status detail: {result.get('status_detail')}")
            if granted:
                self._hide_banner()
                self.status_var.set("microphone granted")
                return
            self._mic_blocked_banner("silent capture", detail=result.get("device_error"),
                                     peak_text=peak_text)

        self._run_bg(work, done, label="mic permission")

    def _mic_silent_banner(self, peak_text: str) -> None:
        """Silence has two causes: the wrong input device, or a mic switch off."""
        self.log.write(f"mic device: {self._input_device or 'system default'}")
        self._show_banner(
            f"Microphone is silent (peak {peak_text}). First check the input device in "
            "Settings → Voice: Bluetooth headphones report silence when they are not "
            "being worn. If the device is right, open System Settings → Privacy & "
            "Security → Microphone and turn python3.12 on — there is no separate "
            "AI-OS entry.",
            bad=True,
        )
        self.status_var.set("microphone silent - check the input device, then python3.12 in Privacy & Security")

    def _mic_blocked_banner(self, status: str | None = None, detail: str | None = None,
                            peak_text: str = "n/a") -> None:
        """One accurate instruction: the entry is python3.12, never "AI-OS"."""
        binary = doctor.responsible_binary()
        self.log.write(f"mic check: silent ({status or 'blocked'}) - the entry is {binary}")
        if detail:
            self.log.write(f"mic device error: {detail}")
        self._mic_silent_banner(peak_text)

    # -- read-only panels --------------------------------------------------

    def _text_panel(self, parent: tk.Frame) -> tk.Text:
        holder = tk.Frame(parent, bg=BG)
        holder.pack(fill="both", expand=True)
        text = tk.Text(holder, bg=BG_ALT, fg=FG, bd=0, padx=16, pady=14, wrap="word",
                       font=("Menlo", 11), highlightthickness=1, highlightbackground=BORDER)
        scroll = ttk.Scrollbar(holder, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        return text

    def _fill_text(self, text: tk.Text, body: str) -> None:
        text.configure(state="normal")
        text.delete("1.0", "end")
        text.insert("1.0", body)
        text.configure(state="disabled")

    def _build_memory(self, parent: tk.Frame) -> None:
        query_row = tk.Frame(parent, bg=BG)
        query_row.pack(fill="x", pady=(0, 8))
        self.memory_query = tk.StringVar(value="")
        entry = tk.Entry(query_row, textvariable=self.memory_query, bg=BG_ALT, fg=FG,
                         insertbackground=FG, bd=0, highlightthickness=1,
                         highlightbackground=BORDER)
        entry.pack(side="left", fill="x", expand=True, ipady=7, padx=(0, 8))
        entry.bind("<Return>", lambda _e: self._panel_refresh["memory"]())
        ttk.Button(query_row, text="Search",
                   command=lambda: self._panel_refresh["memory"]()).pack(side="left")
        text = self._text_panel(parent)

        def refresh() -> None:
            query = self.memory_query.get().strip()

            def done(payload: dict) -> None:
                if payload.get("error"):
                    self._fill_text(text, f"Memory unavailable\n\n{payload['error']}")
                    return
                lines = [f"{payload['chunks']} chunks · {payload['db']}", ""]
                for hit in payload.get("hits", []):
                    lines.append(f"[{hit['score']:.3f}] {hit['text'][:400]}")
                    lines.append(f"    source: {hit['source']}")
                    lines.append("")
                self._fill_text(text, "\n".join(lines) or "No memory chunks yet.")

            self._run_bg(lambda: self.data.memory(query=query, k=20), done, label="memory")

        self._panel_refresh["memory"] = refresh

    def _build_control(self, parent: tk.Frame) -> None:
        tk.Label(
            parent,
            text="Desktop control — reads are immediate; changes ask first and verify when observable.",
            bg=BG, fg=FG_MUTED, font=("Helvetica", 11), anchor="w",
        ).pack(fill="x", pady=(0, 8))
        text = self._text_panel(parent)
        self._control_text = text
        self._control_entries: dict[str, tk.Entry] = {}
        self._control_status = tk.StringVar(value="ready")

        def row(label: str, key: str, width: int = 22) -> None:
            f = tk.Frame(parent, bg=BG)
            f.pack(fill="x", pady=3)
            tk.Label(f, text=label, width=width, anchor="w").pack(side="left")
            entry = tk.Entry(f, bg=BG_ALT, fg=FG, insertbackground=FG, bd=0,
                             highlightthickness=1, highlightbackground=BORDER)
            entry.pack(side="left", fill="x", expand=True, ipady=5)
            self._control_entries[key] = entry

        def read(action: str, *args, **kwargs) -> None:
            self._run_bg(
                lambda: getattr(self.controller, action)(*args, **kwargs),
                self._control_show,
                label="desktop control",
            )

        row("App (focus/close)", "app")
        row("Window title (close)", "window")
        bar = tk.Frame(parent, bg=BG)
        bar.pack(fill="x", pady=(8, 4))
        ttk.Button(bar, text="Refresh all", command=self._control_refresh_all).pack(side="left", padx=(0, 6))
        ttk.Button(bar, text="Focus window", command=self._control_focus).pack(side="left", padx=(0, 6))
        ttk.Button(bar, text="Close window…", command=self._control_close).pack(side="left")

        row("Volume 0-100", "volume")
        row("Brightness 0-100", "brightness")
        bar2 = tk.Frame(parent, bg=BG)
        bar2.pack(fill="x", pady=4)
        ttk.Button(bar2, text="Set volume", command=self._control_volume_set).pack(side="left", padx=(0, 6))
        ttk.Button(bar2, text="Volume −5", command=lambda: read("volume_step", -5)).pack(side="left", padx=(0, 6))
        ttk.Button(bar2, text="Volume +5", command=lambda: read("volume_step", 5)).pack(side="left")

        bar3 = tk.Frame(parent, bg=BG)
        bar3.pack(fill="x", pady=(8, 4))
        ttk.Button(bar3, text="Wi-Fi status", command=lambda: read("wifi_status")).pack(side="left", padx=(0, 6))
        ttk.Button(
            bar3, text="Wi-Fi on",
            command=lambda: self._mutate_control(
                "wifi_power", "Turn Wi-Fi on",
                lambda: self.controller.wifi_power(True, confirmed=True),
            ),
        ).pack(side="left", padx=(0, 6))
        ttk.Button(
            bar3, text="Wi-Fi off…",
            command=lambda: self._mutate_control(
                "wifi_power", "Turn Wi-Fi off",
                lambda: self.controller.wifi_power(False, confirmed=True),
            ),
        ).pack(side="left")

        bar4 = tk.Frame(parent, bg=BG)
        bar4.pack(fill="x", pady=(8, 4))
        ttk.Button(bar4, text="Undo last action", command=self._control_undo).pack(side="left", padx=(0, 6))
        ttk.Button(bar4, text="Power status", command=lambda: read("power_status")).pack(side="left", padx=(0, 6))
        ttk.Button(
            bar4, text="Sleep…",
            command=lambda: self._mutate_control(
                "sleep", "Put the Mac to sleep",
                lambda: self.controller.sleep(confirmed=True),
            ),
        ).pack(side="left")

        row("Hotkey (e.g. cmd+c)", "hotkey", width=20)
        row("Target app (optional)", "hotkey_app")
        ttk.Button(parent, text="Send hotkey…", command=self._control_hotkey).pack(fill="x", pady=(4, 8))
        tk.Label(parent, textvariable=self._control_status, bg=BG, fg=FG_MUTED,
                 anchor="w", wraplength=900, justify="left").pack(fill="x")
        self._panel_refresh["control"] = self._control_refresh_all

    def _confirm_control(self, action: str, target: str) -> bool:
        # Say up front whether Undo can reverse this (UNDO_POLICY), not after.
        _reversible, undo_note = DesktopController.undo_policy(action)
        return bool(
            messagebox.askyesno(
                "Confirm desktop action",
                f"{action}\n\n{target}\n\n{undo_note}\n\nContinue?".replace("\n\n\n\n", "\n\n"),
                parent=self.root,
            )
        )

    def _control_show(self, result: ControlResult) -> None:
        if not hasattr(self, "_control_text"):
            return
        state = "OK" if result.ok else ("CANCELLED" if result.cancelled else "FAILED")
        lines = [f"[{state}] {result.action}: {result.detail}"]
        lines.append(f"{result.plain}  (confirmed={result.confirmed})")
        if result.undo_note:
            lines.append(f"  undo: {result.undo_note}")
        lines.extend(f"  · {evidence}" for evidence in result.evidence[:6])
        self._control_text.configure(state="normal")
        self._control_text.insert("end", "\n".join(lines) + "\n\n")
        self._control_text.see("end")
        self._control_status.set(
            f"{time.strftime('%H:%M:%S')} · {state} · {result.action}"
        )

    def _control_undo(self) -> None:
        """Undo the last reversible action; one that needs a yes asks here, never the model."""
        entry = getattr(self.controller, "peek_undo", lambda: None)()
        confirmed = None
        if entry is not None and entry.needs_confirm:
            if not self._confirm_control("undo_last", entry.description):
                self._control_show(
                    ControlResult("undo_last", False, False, "cancelled by user", cancelled=True)
                )
                return
            confirmed = True
        self._run_bg(
            lambda: self.controller.undo_last(confirmed=confirmed),
            self._control_show,
            label="desktop control",
        )

    def _control_refresh_all(self) -> None:
        steps = (
            ("list_windows", ()),
            ("volume_get", ()),
            ("brightness_get", ()),
            ("wifi_status", ()),
            ("power_status", ()),
        )

        def run(index: int = 0) -> None:
            if index >= len(steps):
                return
            action, args = steps[index]
            self._run_bg(
                lambda a=action, x=args: getattr(self.controller, a)(*x),
                lambda result: (self._control_show(result), run(index + 1)),
                label="desktop control",
            )

        run()

    def _control_focus(self) -> None:
        app = self._control_entries["app"].get().strip()
        title = self._control_entries["window"].get().strip()
        if not app:
            self._control_show(
                ControlResult("focus_window", False, False, "enter an app name")
            )
            return
        self._run_bg(
            lambda: self.controller.focus_window(app, title or None),
            self._control_show,
            label="desktop control",
        )

    def _control_close(self) -> None:
        app = self._control_entries["app"].get().strip()
        title = self._control_entries["window"].get().strip()
        if not app or not title:
            self._control_show(
                ControlResult("close_window", False, False,
                              "app and window title are required")
            )
            return
        self._mutate_control(
            "close_window",
            f"Close the window {app} / {title}",
            lambda: self.controller.close_window(app, title, confirmed=True),
        )

    def _control_volume_set(self) -> None:
        raw = self._control_entries["volume"].get().strip()
        try:
            level = int(raw)
        except ValueError:
            self._control_show(
                ControlResult("volume_set", False, False, f"volume must be an integer, got {raw!r}")
            )
            return
        self._run_bg(
            lambda: self.controller.volume_set(level),
            self._control_show,
            label="desktop control",
        )

    def _control_hotkey(self) -> None:
        combo = self._control_entries["hotkey"].get().strip()
        app = self._control_entries["hotkey_app"].get().strip() or None
        if not combo:
            self._control_show(
                ControlResult("send_hotkey", False, False, "enter a hotkey such as cmd+c")
            )
            return
        self._mutate_control(
            "send_hotkey",
            f"Send {combo}" + (f" to {app}" if app else ""),
            lambda: self.controller.send_hotkey(combo, app=app, confirmed=True),
        )

    def _mutate_control(self, action: str, target: str, call) -> None:
        if not self._confirm_control(action, target):
            self._control_show(
                ControlResult(action=action, ok=False, verified=False,
                              detail="cancelled by user", cancelled=True)
            )
            return
        self._run_bg(call, self._control_show, label="desktop control")

    def _build_reminders(self, parent: tk.Frame) -> None:
        text = self._text_panel(parent)

        def refresh() -> None:
            def done(payload: dict) -> None:
                if payload.get("error"):
                    self._fill_text(text, f"Reminders unavailable\n\n{payload['error']}")
                    return
                lines = [f"{payload['pending']} pending · {payload['total']} total", ""]
                for item in payload.get("items", []):
                    lines.append(f"{item['status']:<8} {item['fire_at']}  {item['text']}")
                self._fill_text(text, "\n".join(lines))

            self._run_bg(self.data.reminders, done, label="reminders")

        self._panel_refresh["reminders"] = refresh

    def _build_calendar(self, parent: tk.Frame) -> None:
        text = self._text_panel(parent)

        def refresh() -> None:
            def done(payload: dict) -> None:
                if payload.get("error"):
                    self._fill_text(text, f"Calendar unavailable\n\n{payload['error']}")
                    return
                lines = [f"backend {payload['backend']} · {payload['count']} event(s) · next 7 days", ""]
                if payload.get("note"):
                    lines += [payload["note"], ""]
                for event in payload.get("events", []):
                    lines.append(
                        f"{str(event.get('start', ''))[:16]}  {event.get('title', '')}"
                        f"  [{event.get('calendar', '')}]"
                    )
                self._fill_text(text, "\n".join(lines))

            self._run_bg(lambda: self.data.calendar(days=7), done, label="calendar")

        self._panel_refresh["calendar"] = refresh

    def _build_media(self, parent: tk.Frame) -> None:
        text = self._text_panel(parent)

        def refresh() -> None:
            def done(payload: dict) -> None:
                lines = [
                    f"${payload['used_usd']:.4f} used of ${payload['cap_usd']:.2f} this month"
                    f" · {payload['count']} call(s)",
                    f"log: {payload['log']}",
                    "",
                ]
                for entry in payload.get("entries", []):
                    lines.append(str(entry))
                self._fill_text(text, "\n".join(lines))

            self._run_bg(self.data.media, done, label="media")

        self._panel_refresh["media"] = refresh

    def _build_browser(self, parent: tk.Frame) -> None:
        text = self._text_panel(parent)

        def refresh() -> None:
            def done(payload: dict) -> None:
                lines = [
                    f"backend {payload['backend']} · dry_run={payload['dry_run']}"
                    f" · {payload['count']} audit entr(ies) · {len(payload.get('shots', []))} screenshot(s)",
                    f"audit: {payload['audit_log']}",
                    "",
                ]
                for entry in payload.get("entries", []):
                    lines.append(str(entry))
                self._fill_text(text, "\n".join(lines))

            self._run_bg(self.data.browser, done, label="browser")

        self._panel_refresh["browser"] = refresh

    # -- mail accounts + calendars management -----------------------------------

    def _build_accounts(self, parent: tk.Frame) -> None:
        shell = tk.Frame(parent, bg=BG)
        shell.pack(fill="both", expand=True)

        header = tk.Frame(shell, bg=BG)
        header.pack(fill="x", padx=14, pady=(14, 4))
        tk.Label(header, text="Mail accounts & calendars", bg=BG, fg=FG,
                 font=("Helvetica", 16, "bold"), anchor="w").pack(side="left")
        ttk.Button(header, text="Refresh", command=self._refresh_accounts).pack(side="right")

        self._mail_status = tk.StringVar(value="")
        tk.Label(shell, textvariable=self._mail_status, bg=BG, fg=FG_MUTED,
                 font=("Helvetica", 10), anchor="w", justify="left", wraplength=980
                 ).pack(fill="x", padx=14, pady=(0, 6))

        mail_box = tk.LabelFrame(shell, text=" Mail accounts (read-only) ", bg=BG, fg=FG_MUTED,
                                bd=1, relief="groove", labelanchor="nw", highlightthickness=0)
        mail_box.pack(fill="x", padx=14, pady=(0, 10))
        list_row = tk.Frame(mail_box, bg=BG)
        list_row.pack(fill="both", expand=True, padx=10, pady=(8, 0))
        self._mail_list = tk.Listbox(list_row, height=5, bg=BG_ALT, fg=FG, bd=0,
                                    highlightthickness=0, activestyle="none")
        self._mail_list.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(list_row, orient="vertical", command=self._mail_list.yview)
        scroll.pack(side="right", fill="y")
        self._mail_list.configure(yscrollcommand=scroll.set)
        buttons = tk.Frame(mail_box, bg=BG)
        buttons.pack(fill="x", padx=10, pady=8)
        for text, command in (
            ("Add mail account…", self._add_mail_account),
            ("Test", self._test_mail_account),
            ("Set default", self._set_default_mail),
            ("Edit…", self._edit_mail_account),
            ("Remove", self._remove_mail_account),
        ):
            ttk.Button(buttons, text=text, command=command).pack(side="left", padx=(0, 6))

        self._cal_status = tk.StringVar(value="")
        tk.Label(shell, textvariable=self._cal_status, bg=BG, fg=FG_MUTED,
                 font=("Helvetica", 10), anchor="w", justify="left", wraplength=980
                 ).pack(fill="x", padx=14, pady=(0, 6))

        cal_box = tk.LabelFrame(shell, text=" Calendars (read-only) ", bg=BG, fg=FG_MUTED,
                               bd=1, relief="groove", labelanchor="nw", highlightthickness=0)
        cal_box.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        cal_row = tk.Frame(cal_box, bg=BG)
        cal_row.pack(fill="both", expand=True, padx=10, pady=(8, 0))
        self._cal_list = tk.Listbox(cal_row, height=6, bg=BG_ALT, fg=FG, bd=0,
                                   highlightthickness=0, activestyle="none")
        self._cal_list.pack(side="left", fill="both", expand=True)
        cal_scroll = ttk.Scrollbar(cal_row, orient="vertical", command=self._cal_list.yview)
        cal_scroll.pack(side="right", fill="y")
        self._cal_list.configure(yscrollcommand=cal_scroll.set)
        cal_buttons = tk.Frame(cal_box, bg=BG)
        cal_buttons.pack(fill="x", padx=10, pady=8)
        for text, command in (
            ("Refresh calendars", self._refresh_calendars),
            ("Set default", self._set_default_calendar),
            ("Add calendar…", self._add_calendar),
            ("Remove from allowlist", self._remove_calendar),
        ):
            ttk.Button(cal_buttons, text=text, command=command).pack(side="left", padx=(0, 6))
        tk.Label(cal_box, text="Read-only: EventKit calendars are listed and selected, never written. "
                  "Grant Calendar access in System Settings > Privacy & Security > Calendars.",
                 bg=BG, fg=FG_MUTED, font=("Helvetica", 10), anchor="w", justify="left",
                 wraplength=980).pack(fill="x", padx=10, pady=(0, 8))

        self._mail_rows: list[dict] = []
        self._cal_rows: list[dict] = []
        self._refresh_accounts()

    def _refresh_accounts(self) -> None:
        self._refresh_mail_accounts()
        self._refresh_calendars()

    def _refresh_mail_accounts(self) -> None:
        try:
            rows = st_mail_accounts_view(self.store.merged().get("email") or {})
        except Exception as exc:  # noqa: BLE001 - a panel must not crash
            self._mail_list.delete(0, "end")
            self._mail_rows = []
            self._mail_status.set(f"cannot read mail accounts: {exc}", )
            return
        self._mail_rows = rows
        self._mail_list.delete(0, "end")
        for row in rows:
            marker = "  (default)" if row.get("is_default") else ""
            if row["backend"] == "imap":
                detail = (
                    f"imap {row['host']}:{row['port']} as {row['username']} "
                    f"[{row['mailbox']}] · env {row['password_env']}"
                )
            else:
                detail = f"fake · {row['fixtures']} fixture(s)"
            self._mail_list.insert(
                "end", f"{row['name']} — {row['label']}{marker} | {detail}"
            )
        default = next((row["name"] for row in rows if row.get("is_default")), "(none)")
        self._mail_status.set(f"{len(rows)} mail account(s) · default: {default}")

    def _refresh_calendars(self) -> None:
        info = st_calendar_choices(self.store.merged())
        rows = info.get("calendars") or [
            {"id": item, "title": item} for item in (info.get("configured") or [])
        ]
        self._cal_rows = rows
        self._cal_list.delete(0, "end")
        for row in rows:
            is_default = (
                row.get("is_default")
                or row.get("title") == info.get("default")
                or row.get("id") == info.get("default")
            )
            marker = "  (default)" if is_default else ""
            self._cal_list.insert(
                "end", f"{row.get('title')} (id {row.get('id')}){marker}"
            )
        default = info.get("default") or "(none)"
        if info.get("error"):
            self._cal_status.set(
                f"{len(rows)} calendar(s) visible · default: {default} · "
                f"enumeration: {info['error']}"
            )
        else:
            self._cal_status.set(f"{len(rows)} calendar(s) visible · default: {default}")

    def _selected_mail(self) -> str | None:
        selection = self._mail_list.curselection()
        if not selection:
            return None
        index = selection[0]
        if 0 <= index < len(self._mail_rows):
            return self._mail_rows[index]["name"]
        return None

    def _selected_calendar(self) -> str | None:
        selection = self._cal_list.curselection()
        if not selection:
            return None
        index = selection[0]
        if 0 <= index < len(self._cal_rows):
            row = self._cal_rows[index]
            return row.get("id") or row.get("title")
        return None

    def _cal_allowlist(self) -> list[str]:
        info = st_calendar_choices(self.store.merged())
        return [str(item) for item in (info.get("configured") or [])]

    def _mail_dialog(self, row: dict | None) -> None:
        edit = row is not None
        window = tk.Toplevel(self.root)
        window.title("Edit mail account" if edit else "Add mail account")
        window.transient(self.root)
        window.grab_set()
        body = tk.Frame(window, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=12)
        body.columnconfigure(1, weight=1)

        variables: dict[str, tk.Variable] = {}

        def add_row(label: str, key: str, value: str = "", kind: str = "entry",
                   choices: tuple[str, ...] = ()) -> None:
            tk.Label(body, text=label, bg=BG, fg=FG, anchor="w", width=22).grid(
                row=len(variables), column=0, sticky="w", pady=3, padx=(0, 8)
            )
            if kind == "combo":
                variable = tk.StringVar(value=str(value))
                widget = ttk.Combobox(body, textvariable=variable, values=list(choices),
                                     state="readonly", width=34)
            elif kind == "check":
                variable = tk.BooleanVar(value=bool(value))
                widget = ttk.Checkbutton(body, variable=variable, text="on")
            else:
                variable = tk.StringVar(value=str(value or ""))
                widget = ttk.Entry(body, textvariable=variable, width=44)
            widget.grid(row=len(variables), column=1, sticky="ew", pady=3)
            if edit and key == "name":
                widget.configure(state="disabled")
            variables[key] = variable

        add_row("Account name", "name", row.get("name", "") if edit else "")
        add_row("Label", "label", row.get("label", "") if edit else "")
        add_row("Backend", "backend", row.get("backend", "imap"), "combo", ("imap", "fake"))
        add_row("IMAP host", "host", row.get("host", ""))
        add_row("Port", "port", str(row.get("port", 993)))
        add_row("Username", "username", row.get("username", ""))
        add_row("Password env var NAME", "password_env", row.get("password_env", ""))
        add_row("Mailbox", "mailbox", row.get("mailbox", "INBOX"))
        add_row("Enabled", "enabled", "1" if (row is None or row.get("enabled", True)) else "0", "check")
        add_row("Limit", "limit", str(row.get("limit", 10)))
        add_row("Body char limit", "body_char_limit", str(row.get("body_char_limit", 4000)))

        status = tk.StringVar(value="")
        tk.Label(body, textvariable=status, bg=BG, fg=BAD, anchor="w", justify="left",
                 wraplength=520).grid(row=len(variables) + 1, column=0, columnspan=2,
                                     sticky="w", pady=(8, 0))

        def collect() -> dict:
            return {
                "name": variables["name"].get().strip(),
                "label": variables["label"].get().strip(),
                "backend": variables["backend"].get(),
                "host": variables["host"].get().strip(),
                "port": variables["port"].get().strip(),
                "username": variables["username"].get().strip(),
                "password_env": variables["password_env"].get().strip(),
                "mailbox": variables["mailbox"].get().strip(),
                "enabled": bool(variables["enabled"].get()),
                "limit": int(variables["limit"].get() or 10),
                "body_char_limit": int(variables["body_char_limit"].get() or 4000),
            }

        def save() -> None:
            try:
                result = st_save_mail_account(self.store, collect(), set_default=True)
            except Exception as exc:  # noqa: BLE001 - surface a clean dialog error
                status.set(f"error: {exc}")
                return
            if not result.get("ok"):
                status.set(f"not saved: {result.get('error')}")
                return
            window.destroy()
            self._refresh_accounts()
            self._mail_status.set(
                f"mail account {collect()['name']!r} saved · default: "
                f"{next((r['name'] for r in self._mail_rows if r.get('is_default')), '(none)')}"
            )

        buttons = tk.Frame(body, bg=BG)
        buttons.grid(row=len(variables) + 2, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(buttons, text="Cancel", command=window.destroy).pack(side="right", padx=(6, 0))
        ttk.Button(buttons, text="Save", style="Accent.TButton", command=save).pack(side="right")

    def _add_mail_account(self) -> None:
        self._mail_dialog(None)

    def _edit_mail_account(self) -> None:
        name = self._selected_mail()
        if not name:
            self._mail_status.set("Select a mail account first.")
            return
        row = next((item for item in self._mail_rows if item["name"] == name), None)
        if row is not None:
            self._mail_dialog(row)

    def _remove_mail_account(self) -> None:
        name = self._selected_mail()
        if not name:
            self._mail_status.set("Select a mail account first.")
            return
        if not messagebox.askyesno("Remove mail account", f"Remove account {name!r}?"):
            return
        result = st_remove_mail_account(self.store, name)
        if result.get("ok"):
            self._refresh_accounts()
            self._mail_status.set(f"removed {name!r}")
        else:
            self._mail_status.set(f"not removed: {result.get('error')}")

    def _set_default_mail(self) -> None:
        name = self._selected_mail()
        if not name:
            self._mail_status.set("Select a mail account first.")
            return
        result = st_set_default_mail_account(self.store, name)
        if result.get("ok"):
            self._refresh_accounts()
            self._mail_status.set(f"{name!r} is now the default mail account")
        else:
            self._mail_status.set(f"not saved: {result.get('error')}")

    def _test_mail_account(self) -> None:
        name = self._selected_mail()
        if not name:
            self._mail_status.set("Select a mail account first.")
            return
        email_cfg = self.store.merged().get("email") or {}

        def work() -> tuple[bool, str]:
            return st_test_mail_account(email_cfg, name)

        def done(result: tuple[bool, str]) -> None:
            ok, message = result
            self._mail_status.set(f"Test {name}: {'ok' if ok else 'failed'} — {message}")

        self._run_bg(work, done, label="test mail account")

    def _add_calendar(self) -> None:
        current = self._cal_allowlist()
        window = tk.Toplevel(self.root)
        window.title("Add calendar to allowlist")
        window.transient(self.root)
        window.grab_set()
        body = tk.Frame(window, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=12)
        tk.Label(body, text="Calendar name or EventKit calendar identifier:",
                 bg=BG, fg=FG, anchor="w").pack(fill="x")
        entry = ttk.Entry(body, width=50)
        entry.pack(fill="x", pady=(6, 8))
        entry.focus_set()
        status = tk.StringVar(value="")
        tk.Label(body, textvariable=status, bg=BG, fg=BAD, anchor="w", justify="left",
                 wraplength=520).pack(fill="x")

        def save() -> None:
            value = entry.get().strip()
            if not value:
                status.set("enter a calendar name or identifier")
                return
            if value in current:
                status.set(f"{value!r} is already allowed")
                return
            result = st_save_calendar_selection(self.store, calendars=current + [value])
            if not result.get("ok"):
                status.set(f"not saved: {result.get('error')}")
                return
            window.destroy()
            self._refresh_accounts()

        buttons = tk.Frame(body, bg=BG)
        buttons.pack(fill="x", pady=(10, 0))
        ttk.Button(buttons, text="Cancel", command=window.destroy).pack(side="right", padx=(6, 0))
        ttk.Button(buttons, text="Add", style="Accent.TButton", command=save).pack(side="right")

    def _set_default_calendar(self) -> None:
        value = self._selected_calendar()
        if not value:
            self._cal_status.set("Select a calendar first.")
            return
        result = st_save_calendar_selection(self.store, default=value)
        if result.get("ok"):
            self._refresh_accounts()
            self._cal_status.set(f"{value!r} is now the default calendar")
        else:
            self._cal_status.set(f"not saved: {result.get('error')}")

    def _remove_calendar(self) -> None:
        value = self._selected_calendar()
        if not value:
            self._cal_status.set("Select a calendar first.")
            return
        current = self._cal_allowlist()
        if value not in current:
            self._cal_status.set(f"{value!r} is not in calendar.calendars")
            return
        remaining = [item for item in current if item != value]
        if not remaining:
            self._cal_status.set("cannot remove the last calendar from the allowlist")
            return
        default = (self.store.merged().get("calendar") or {}).get("default_calendar")
        if default == value:
            default = remaining[0]
        result = st_save_calendar_selection(self.store, default=default, calendars=remaining)
        if result.get("ok"):
            self._refresh_accounts()
        else:
            self._cal_status.set(f"not saved: {result.get('error')}")

    def _build_config(self, parent: tk.Frame) -> None:
        self._config_parent = parent
        shell = tk.Frame(parent, bg=BG)
        shell.pack(fill="both", expand=True)

        bar = tk.Frame(shell, bg=BG)
        bar.pack(fill="x", pady=(0, 8))
        ttk.Button(bar, text="Save", style="Accent.TButton",
                   command=self._save_config).pack(side="left", padx=(0, 8))
        ttk.Button(bar, text="Reload", command=self._reload_config).pack(side="left", padx=(0, 8))
        ttk.Button(bar, text="Open file location",
                   command=self._reveal_config).pack(side="left", padx=(0, 8))
        self.config_file_var = tk.StringVar(value="")
        tk.Label(bar, textvariable=self.config_file_var, bg=BG, fg=FG_MUTED,
                 font=("Menlo", 10), anchor="w").pack(side="right")

        self.config_status = tk.StringVar(value="")
        self.config_status_label = tk.Label(shell, textvariable=self.config_status, bg=BG,
                                            fg=FG_MUTED, font=("Helvetica", 11), anchor="w",
                                            justify="left", wraplength=980)
        self.config_status_label.pack(fill="x", pady=(0, 8))

        canvas = tk.Canvas(shell, bg=BG, highlightthickness=0, bd=0)
        scroll = ttk.Scrollbar(shell, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(canvas, bg=BG)
        window = canvas.create_window((0, 0), window=inner, anchor="nw")

        def on_configure(_event=None) -> None:
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.itemconfigure(window, width=canvas.winfo_width())

        inner.bind("<Configure>", on_configure)
        canvas.bind("<Configure>", on_configure)
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 60), "units"))
        self._config_inner = inner
        self._render_config_sections()
        self._panel_refresh["config"] = lambda: None

    def _render_config_sections(self) -> None:
        for child in list(self._config_inner.children.values()):
            child.destroy()
        self._config_widgets.clear()
        self._config_original.clear()
        self._slider_labels.clear()
        try:
            merged = self.store.merged()
            override = self.store.override()
        except Exception as exc:  # noqa: BLE001 - never crash the window
            self._set_config_status(f"cannot read config: {exc}", bad=True)
            return
        self._config_merged = merged
        self._config_override = override
        self.config_file_var.set(str(self.store.user_path))
        self._llm_profile_shown = str(get_path(merged, "llm.active_profile") or "")

        from .settings import field_groups

        self._config_groups = field_groups(merged)
        for group in self._config_groups:
            box = tk.LabelFrame(self._config_inner, text=f" {group.title} ", bg=BG,
                                fg=FG_MUTED, bd=1, relief="groove", labelanchor="nw",
                                highlightthickness=0, font=("Helvetica", 11, "bold"))
            box.pack(fill="x", expand=False, pady=(0, 12), padx=(0, 8))
            if group.note:
                tk.Label(box, text=group.note, bg=BG, fg=FG_MUTED, font=("Helvetica", 10),
                         anchor="w", justify="left", wraplength=900).pack(fill="x", padx=14, pady=(6, 2))
            for spec in group.fields:
                self._render_field(box, spec, merged)
            if group.test:
                row = tk.Frame(box, bg=BG)
                row.pack(fill="x", padx=14, pady=(2, 10))
                ttk.Button(row, text="Test connection",
                           command=lambda g=group: self._test_connection(g)).pack(side="left")
                ttk.Button(row, text=f"Reset {group.title} to defaults",
                           command=lambda g=group: self._reset_group(g)).pack(side="left", padx=(8, 0))
        self._set_config_status(
            f"Editing the override file · base config {self.store.config_path}", bad=False
        )

    def _render_field(self, parent: tk.Frame, spec: Field, merged: dict) -> None:
        row = tk.Frame(parent, bg=BG)
        row.pack(fill="x", padx=14, pady=4)
        overridden = has_override(self._config_override, spec.key)
        label_text = f"{spec.label}{' *' if overridden else ''}"
        tk.Label(row, text=label_text, bg=BG, fg=FG, font=("Helvetica", 11),
                 width=26, anchor="w").pack(side="left")

        if spec.kind == "model":
            # The schema key is a UI alias; the value lives under the active
            # provider's key, so prefill from that. The store maps the alias
            # back to the provider key on save.
            current = tts_model_value(merged)
        else:
            current = get_path(merged, spec.key)
        self._config_original[spec.key] = current

        if spec.kind == "bool":
            var = tk.BooleanVar(value=bool(current))
            widget = ttk.Checkbutton(row, variable=var, text="on")
            widget.pack(side="left")
            self._config_widgets[spec.key] = (spec, var, widget)
        elif spec.kind == "choice":
            var = tk.StringVar(value=str(current if current is not None else ""))
            widget = ttk.Combobox(row, textvariable=var, values=list(spec.choices),
                                  state="readonly", width=24)
            widget.pack(side="left")
            self._config_widgets[spec.key] = (spec, var, widget)
        elif spec.kind in ("float", "int") and spec.minimum is not None and spec.maximum is not None \
                and spec.step is not None:
            var = tk.DoubleVar(value=float(current if current is not None else spec.minimum))
            widget = ttk.Scale(row, from_=spec.minimum, to=spec.maximum, variable=var,
                               orient="horizontal", length=200)
            widget.pack(side="left")
            value_label = tk.Label(row, text=f"{float(var.get()):g}", bg=BG, fg=FG_MUTED,
                                   font=("Menlo", 10), width=6, anchor="w")
            value_label.pack(side="left", padx=(6, 0))
            self._slider_labels[spec.key] = value_label

            def _sync(*_args, variable=var, label=value_label) -> None:
                try:
                    label.configure(text=f"{float(variable.get()):g}")
                except (tk.TclError, ValueError):
                    pass  # half-typed value: keep the old label

            var.trace_add("write", _sync)
            widget.configure(command=_sync)
            self._config_widgets[spec.key] = (spec, var, widget)
        elif spec.kind == "list":
            text = ", ".join(str(item) for item in (current or [])) if isinstance(current, list) else str(current or "")
            var = tk.StringVar(value=text)
            widget = tk.Entry(row, textvariable=var, bg=BG_ALT, fg=FG, insertbackground=FG,
                              bd=0, highlightthickness=1, highlightbackground=BORDER, width=44)
            widget.pack(side="left", ipady=4)
            self._config_widgets[spec.key] = (spec, var, widget)
        else:
            var = tk.StringVar(value="" if current is None else str(current))
            widget = tk.Entry(row, textvariable=var, bg=BG_ALT, fg=FG, insertbackground=FG,
                              bd=0, highlightthickness=1, highlightbackground=BORDER, width=46)
            widget.pack(side="left", ipady=4)
            self._config_widgets[spec.key] = (spec, var, widget)

        if spec.help:
            tk.Label(parent, text=spec.help, bg=BG, fg=FG_MUTED, font=("Helvetica", 10),
                     anchor="w", justify="left", wraplength=880).pack(fill="x", padx=(14 + 190, 14))

    def _collect_changes(self) -> tuple[dict, str | None]:
        changes: dict[str, object] = {}
        for key, (spec, var, _widget) in self._config_widgets.items():
            if spec.kind == "bool":
                value = bool(var.get())
            elif spec.kind in ("float", "int"):
                raw = var.get()
                try:
                    value = int(raw) if spec.kind == "int" else float(raw)
                except (TypeError, ValueError):
                    return {}, f"{spec.label}: expected a number, got {raw!r}"
            elif spec.kind == "list":
                value = [part.strip() for part in str(var.get()).split(",") if part.strip()]
            else:
                value = str(var.get()).strip()
            original = self._config_original.get(key)
            if isinstance(original, list) and isinstance(value, list):
                if value == original:
                    continue
            elif value == original:
                continue
            changes[key] = value
        return changes, None

    def _save_config(self) -> None:
        changes, error = self._collect_changes()
        if error:
            self._set_config_status(error, bad=True)
            return
        if not changes:
            self._set_config_status("nothing changed", bad=False)
            return
        result = self.store.save(changes)
        if not result.get("ok"):
            self._set_config_status(f"not saved: {result.get('error')}", bad=True)
            return
        warnings = result.get("warnings") or []
        where = result.get("written") or str(self.store.user_path)
        text = f"saved to {where}"
        if warnings:
            text += " · " + " · ".join(warnings)
        self._set_config_status(text, bad=False)
        self.log.write(f"settings saved: {', '.join(sorted(changes))} -> {where}")
        self._reload_config(keep_status=text)

    def _reload_config(self, keep_status: str | None = None) -> None:
        self.store = SettingsStore(self.config_path)
        self.data = DashboardData(self.config_path)
        self._render_config_sections()
        for key, refresh in self._panel_refresh.items():
            if key != "config":
                try:
                    refresh()
                except Exception:  # noqa: BLE001 - a panel must not block a reload
                    pass
        self._set_config_status(keep_status or "reloaded from disk", bad=False)
        self.log.write("settings reloaded")

    def _reset_group(self, group) -> None:
        keys = [spec.key for spec in group.fields if has_override(self._config_override, spec.key)]
        if not keys:
            self._set_config_status(f"{group.title}: nothing to reset", bad=False)
            return
        result = self.store.reset(keys)
        if not result.get("ok"):
            self._set_config_status(f"reset failed: {result.get('error')}", bad=True)
            return
        self._set_config_status(f"{group.title}: reset to defaults ({len(keys)} key(s))", bad=False)
        self._reload_config(keep_status=f"{group.title}: reset to defaults")

    def _test_connection(self, group) -> None:
        merged = dict(self._config_merged)
        self._set_config_status(f"testing {group.test}…", bad=False)

        if group.test == "wake":
            self._test_wake_word()
            return

        def work() -> tuple[bool, str]:
            from . import settings as st

            if group.test == "imap":
                imap = ((merged.get("email") or {}).get("imap") or {})
                return st.test_imap(imap.get("host", ""), imap.get("port", 993),
                                    imap.get("username", ""), imap.get("password_env", ""))
            if group.test == "calendar":
                return st.test_calendar(merged)
            profile = str(get_path(merged, "llm.active_profile") or "splash")
            prof = dict((get_path(merged, f"llm.profiles.{profile}") or {}))
            base = prof.get("base_url", "")
            if prof.get("stage") == "ollama_native":
                return st.test_ollama(base)
            return st.test_llm(base)

        def done(result) -> None:
            ok, message = result
            self._set_config_status(
                f"{group.title} test: {'ok' if ok else 'failed'} — {message}", bad=not ok
            )

        self._run_bg(work, done, label=f"test {group.test}")

    def _test_wake_word(self) -> None:
        """Record 5 s, score it with the wake model, print pass/fail + score."""
        seconds = 5.0
        threshold = float(st_get(self._config_merged, "wake.wake_word.threshold", 0.4))
        self._set_config_status(f"recording {seconds:.0f}s — say \"hey jarvis\" now…", bad=False)
        self._wake_paused = True

        def work() -> tuple[float, float, str | None]:
            pipe = self._get_pipeline()
            clip = record_clip(seconds, device=self._input_device)
            wake = pipe.wake
            if hasattr(wake, "max_score"):
                return float(wake.max_score(clip)), threshold, None
            return 0.0, threshold, "this wake stage does not expose a score"

        def done(result) -> None:
            self._wake_paused = False
            score, limit, error = result
            if error:
                self._set_config_status(error, bad=True)
                return
            passed = score >= limit
            self._set_config_status(
                f"wake score {score:.2f} · threshold {limit:.2f} → "
                f"{'PASS' if passed else 'FAIL'} "
                f"({'detected' if passed else 'not detected: say it closer, or lower the threshold'})",
                bad=not passed,
            )
            self.log.write(f"wake test: score={score:.2f} threshold={limit:.2f} pass={passed}")

        self._run_bg(work, done, label="wake test")

    def _reveal_config(self) -> None:
        path = self.store.user_path
        try:
            subprocess.run(["/usr/bin/open", "-R", str(path)], check=False)
        except OSError:
            pass  # revealing the file is a convenience; the path is shown anyway
        self._set_config_status(f"override file: {path}", bad=False)

    def _set_config_status(self, message: str, bad: bool = False) -> None:
        try:
            self.config_status.set(message)
            self.config_status_label.configure(fg=BAD if bad else OK)
        except AttributeError:
            pass  # the settings tab is not built

    # -- lifecycle ---------------------------------------------------------

    def quit(self) -> None:
        self._running = False
        try:
            self.meter.stop()
        except Exception:  # noqa: BLE001 - best effort on shutdown
            pass
        self.log.write("desktop app quitting")
        try:
            self.root.destroy()
        except tk.TclError:  # pragma: no cover
            pass


def st_get(tree: dict, dotted: str, default=None):
    return get_path(tree or {}, dotted, default)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jarvis desktop", description="AI-OS native desktop app")
    parser.add_argument("--config", default="config/jarvis.yaml")
    parser.add_argument("--voice-log", default=None,
                        help="append voice-loop lines here (default: <cwd>/out/voice.log)")
    parser.add_argument("--app-log", default=None,
                        help="append app lifecycle lines here (default: <cwd>/out/app.log)")
    parser.add_argument("--no-wake", action="store_true", help="do not run the wake-word thread")
    args = parser.parse_args(argv)

    voice_log = args.voice_log or str(Path("out/voice.log"))
    app_log = args.app_log or str(Path("out/app.log"))

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"error: cannot open a window ({exc}); this app needs a logged-in desktop session",
              file=sys.stderr)
        return 1

    try:
        DesktopApp(root, config_path=args.config, voice_log=voice_log, app_log=app_log,
                   enable_wake=not args.no_wake)
    except Exception:  # noqa: BLE001 - report the crash in the log, then exit
        traceback.print_exc()
        AppLog(app_log).write("desktop app failed to start:\n" + traceback.format_exc())
        try:
            root.destroy()
        except tk.TclError:
            pass  # the window is already gone
        return 1

    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass  # Ctrl-C is a normal way to quit
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
