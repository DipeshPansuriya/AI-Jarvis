"""Starter configs ("presets") for `jarvis init --preset` and the web UI.

A preset is a named overlay on top of the shipped ``config/jarvis.yaml`` plus a
small description (what it covers, which skills/jobs it expects). Applying one
deep-merges the overlay, validates the result with the normal config loader, and
writes a standalone YAML - so a preset can never produce a config the app
would reject.

The seven shipped presets:

* ``morning-digest-mac`` - email + calendar + health + news digest, spoken
  (TTS) at 07:30. Email/calendar use the read-only fake fixtures so the demo
  runs with no accounts; swap in ``imap``/``apple`` for real data.
* ``deep-research`` - research-oriented prompt, tools + memory on, a daily
  job that saves findings to memory.
* ``code-assistant`` - coding prompt, sandboxed file tools, a daily review job.
* ``scheduled-monitor`` - lightweight, TTS on, two recurring monitor jobs.
* ``chat-simple`` - minimal chat: no tools, short prompt, TTS on.
* ``personal`` - the shipped config as-is: today's behavior, every remote
  surface off by its own switch, capability checks opt-in.
* ``shared`` - security profile for a shared machine: channels and teams are
  default-deny, capability checks are on, the phone dashboard stays loopback
  only and no wildcard bind address is accepted.

Presets never contain secrets. Email passwords, API keys and tokens stay in
the environment/keychain; the generated config only names the env var.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import ConfigError, JarvisConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
SHIPPED_CONFIG = REPO_ROOT / "config" / "jarvis.yaml"
DEFAULT_PRESET_DIR = Path("config/presets")


class PresetError(RuntimeError):
    """Unknown preset, unwritable output, or a preset that does not validate."""


@dataclass(frozen=True)
class Preset:
    name: str
    title: str
    summary: str
    channels: tuple[str, ...]
    jobs: tuple[str, ...] = ()
    skills: tuple[str, ...] = ()
    overlay: dict = field(default_factory=dict)
    notes: tuple[str, ...] = ()


def _email_fixture(uid: str, sender: str, subject: str, body: str) -> dict:
    return {"uid": uid, "sender": sender, "subject": subject, "date": "2026-12-16T08:00:00", "body": body}


def _calendar_fixture(uid: str, title: str, start: str, end: str) -> dict:
    return {
        "id": uid,
        "title": title,
        "start": start,
        "end": end,
        "calendar": "Work",
        "location": "",
        "notes": "",
        "all_day": False,
    }


_DIGEST_PROMPT = (
    "Build the morning digest from the data you have: unread/recent email, "
    "upcoming calendar events, the health note and the news note. Keep it to "
    "a short spoken brief: what changed, what needs attention, what is next. "
    "Do not invent anything that is not in the data."
)

_DIGEST_JOB = {
    "name": "morning-digest",
    "schedule": "daily 07:30",
    "runner": "digest",
    "channels": ["console", "file", "memory", "tts"],
    "prompt": _DIGEST_PROMPT,
}

PRESETS: dict[str, Preset] = {
    "morning-digest-mac": Preset(
        name="morning-digest-mac",
        title="Morning digest (Mac)",
        summary=(
            "A spoken 07:30 digest: recent email, upcoming calendar events, a "
            "health note and a news note. Email/calendar use read-only fake "
            "fixtures by default; swap in imap/apple for real accounts."
        ),
        channels=("email", "calendar", "health", "news"),
        jobs=("morning-digest",),
        overlay={
            "app": {"speak_replies": True, "hands_free": False},
            "llm": {
                "system_prompt": (
                    "You are Jarvis, a calm morning-digest assistant. Answer in "
                    "short spoken sentences. Use the email and calendar tools for "
                    "read-only checks and never invent events or messages."
                )
            },
            "email": {
                "enabled": True,
                "backend": "fake",
                "limit": 10,
                "fake": {
                    "fixtures": [
                        _email_fixture("m1", "alice@example.com", "Q3 notes attached", "Please review the attached notes before tomorrow."),
                        _email_fixture("m2", "bob@example.com", "Lunch Thursday", "Are we still on for lunch at 12:30?"),
                    ]
                },
            },
            "calendar": {
                "enabled": True,
                "backend": "fake",
                "read_only": True,
                "fake": {
                    "fixtures": [
                        _calendar_fixture(
                            "c1",
                            "Design review",
                            "2026-12-16T10:00:00",
                            "2026-12-16T10:30:00",
                        )
                    ]
                },
            },
            "digest": {
                "enabled": True,
                "time": "07:30",
                "channels": ["email", "calendar", "health", "news"],
                "tts": True,
                "health_file": "~/.jarvis/digest/health.txt",
                "news_file": "~/.jarvis/digest/news.txt",
                "prompt": _DIGEST_PROMPT,
            },
            "schedules": {"enabled": True, "jobs": [_DIGEST_JOB]},
            "skills": {"enabled": True, "dir": "~/.jarvis/skills", "extra_dirs": []},
        },
        notes=(
            "Health/news are local text files (digest.health_file / "
            "digest.news_file); missing files are reported as 'not configured'.",
            "The digest job reads the read-only email/calendar backends; it "
            "never sends mail or writes calendars.",
        ),
    ),
    "deep-research": Preset(
        name="deep-research",
        title="Deep research",
        summary="Research-oriented assistant with tools and memory, and a daily job that saves findings to memory.",
        channels=("memory", "file"),
        jobs=("daily-research",),
        overlay={
            "llm": {
                "system_prompt": (
                    "You are Jarvis in research mode. Clarify ambiguous questions, "
                    "use tools for retrieval, distinguish what you verified from "
                    "what you inferred, and write durable findings to memory."
                )
            },
            "tools": {"enabled": True, "max_iterations": 6},
            "memory": {"enabled": True},
            "schedules": {
                "enabled": True,
                "jobs": [
                    {
                        "name": "daily-research",
                        "schedule": "daily 06:00",
                        "runner": "llm",
                        "channels": ["memory", "file"],
                        "prompt": "Research the user's current interest and save a concise, sourced summary to memory.",
                    }
                ],
            },
        },
        notes=(
            "The daily job uses the configured LLM profile; no live paid model "
            "is contacted unless the user configures one.",
        ),
    ),
    "code-assistant": Preset(
        name="code-assistant",
        title="Code assistant",
        summary="Coding prompt with sandboxed file tools and a daily review job.",
        channels=("memory", "file"),
        jobs=("daily-review",),
        overlay={
            "llm": {
                "system_prompt": (
                    "You are Jarvis, a careful coding assistant. Read before "
                    "editing, make the smallest correct change, and verify with "
                    "tests or a concrete check when possible."
                )
            },
            "tools": {"enabled": True, "max_iterations": 8, "sandbox_dir": "~/.jarvis/sandbox"},
            "schedules": {
                "enabled": True,
                "jobs": [
                    {
                        "name": "daily-review",
                        "schedule": "daily 18:00",
                        "runner": "llm",
                        "channels": ["file", "memory"],
                        "prompt": "Review the working tree for clear, low-risk issues and save the summary to memory.",
                    }
                ],
            },
        },
        notes=("File tools stay inside tools.sandbox_dir; no shell or network tool is enabled.",),
    ),
    "scheduled-monitor": Preset(
        name="scheduled-monitor",
        title="Scheduled monitor",
        summary="Lightweight assistant with TTS and two recurring monitor jobs (disk/inbox checks).",
        channels=("console", "file", "tts"),
        jobs=("disk-check", "inbox-check"),
        overlay={
            "app": {"speak_replies": True},
            "tts": {"kokoro": {"speed": 1.0}},
            "schedules": {
                "enabled": True,
                "jobs": [
                    {
                        "name": "disk-check",
                        "schedule": "every 6 hours",
                        "runner": "llm",
                        "channels": ["console", "file", "tts"],
                        "prompt": "Check free disk space and report anything below 15% free.",
                    },
                    {
                        "name": "inbox-check",
                        "schedule": "every 30 minutes",
                        "runner": "llm",
                        "channels": ["console", "file"],
                        "prompt": "Check the inbox unread count and report only if it changed materially.",
                    },
                ],
            },
        },
        notes=(
            "Monitor jobs are read-only checks; the inbox job uses the email "
            "backend only when email.enabled is true.",
        ),
    ),
    "chat-simple": Preset(
        name="chat-simple",
        title="Chat simple",
        summary="Minimal chat: no tools, a short system prompt, TTS on, no scheduled jobs.",
        channels=("console",),
        jobs=(),
        overlay={
            "llm": {
                "system_prompt": (
                    "You are Jarvis. Answer briefly and directly in one or two sentences."
                )
            },
            "tools": {"enabled": False},
            "memory": {"enabled": False},
            "schedules": {"enabled": False, "jobs": []},
        },
        notes=("A pure chat starter: add tools or schedules deliberately later.",),
    ),
    "personal": Preset(
        name="personal",
        title="Personal security profile",
        summary=(
            "Today's shipped defaults as a standalone config: channels and the "
            "phone dashboard keep their own off switches, capability checks stay "
            "opt-in."
        ),
        channels=("console",),
        overlay={},
        notes=(
            "Identical to the shipped config; nothing is tightened or loosened.",
            "This is the default profile: every remote surface stays off until "
            "its own section (channels.*, phone.enabled) is enabled.",
        ),
    ),
    "shared": Preset(
        name="shared",
        title="Shared security profile",
        summary=(
            "For a machine other people use: channels and teams are default-deny, "
            "the phone dashboard stays loopback only, and no wildcard bind "
            "(0.0.0.0 / :: / *) is accepted."
        ),
        channels=("console",),
        overlay={
            "security": {
                "profile": "shared",
                "capabilities": {"enabled": True, "default_deny": True, "allow": []},
            },
            "channels": {
                "telegram": {
                    "enabled": False,
                    "allowed_chat_ids": [],
                    "allowed_sender_ids": [],
                    "tools": [],
                }
            },
            "teams": {"enabled": False},
            "phone": {"enabled": False, "allow_lan": False},
        },
        notes=(
            "Channels stay off. Enabling one requires 'channels' under "
            "security.capabilities.allow plus a non-empty allowed_chat_ids list.",
            "Teams stay off. Enabling team tasks requires 'teams' under "
            "security.capabilities.allow; the default team action scope still applies.",
            "phone.allow_lan must stay false in this profile, and a wildcard "
            "bind_host/advertise_host is rejected at config load.",
        ),
    ),
}


PRESET_NAMES: tuple[str, ...] = tuple(PRESETS)


def _deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_shipped_raw() -> dict:
    try:
        return yaml.safe_load(SHIPPED_CONFIG.read_text()) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise PresetError(f"cannot read shipped config {SHIPPED_CONFIG}: {exc}") from exc


def merged_raw(name: str) -> dict:
    """The full config for a preset: shipped config deep-merged with the overlay."""
    try:
        preset = PRESETS[name]
    except KeyError:
        raise PresetError(f"unknown preset {name!r}; known: {', '.join(PRESET_NAMES)}") from None
    return _deep_merge(load_shipped_raw(), preset.overlay)


def build_config(name: str) -> JarvisConfig:
    """Validate a preset end-to-end (raises ConfigError/PresetError)."""
    raw = merged_raw(name)
    try:
        return JarvisConfig.from_dict(raw, None)
    except ConfigError as exc:
        raise PresetError(f"preset {name!r} does not produce a valid config: {exc}") from exc


def default_preset_path(name: str, base: str | Path = ".") -> Path:
    return Path(base).expanduser() / DEFAULT_PRESET_DIR / f"{name}.yaml"


def install_preset(
    name: str,
    out_path: str | Path | None = None,
    *,
    force: bool = False,
    base: str | Path = ".",
    confine_to: str | Path | None = None,
) -> Path:
    """Write a validated preset config and return the path.

    Refuses to overwrite unless ``force``. The written file carries a header
    naming the preset so it is obvious it was generated. With ``confine_to``
    (the web UI sets it) the target must resolve inside that directory and be a
    ``.yaml``/``.yml`` file, so a caller-chosen path can never reach elsewhere.
    """
    build_config(name)  # validate before touching disk
    target = Path(out_path).expanduser() if out_path else default_preset_path(name, base)
    if confine_to is not None:
        root = Path(confine_to).expanduser().resolve()
        resolved = (target if target.is_absolute() else root / target).resolve()
        if root != resolved and root not in resolved.parents:
            raise PresetError(f"preset path must stay inside {root}")
        if resolved.suffix.lower() not in (".yaml", ".yml"):
            raise PresetError("preset path must end in .yaml or .yml")
        target = resolved
    if target.exists() and not force:
        raise PresetError(f"{target} already exists (use --force to overwrite)")
    target.parent.mkdir(parents=True, exist_ok=True)
    preset = PRESETS[name]
    header = (
        f"# Generated by `jarvis init --preset {name}` ({preset.title}).\n"
        f"# {preset.summary}\n"
        "# This is a standalone config; merge/edit freely. Secrets stay in env/keychain.\n"
    )
    target.write_text(header + yaml.safe_dump(merged_raw(name), sort_keys=False, allow_unicode=True))
    return target


def describe(name: str) -> dict:
    """A JSON-safe summary for `jarvis presets list/show` and the UI."""
    try:
        preset = PRESETS[name]
    except KeyError:
        raise PresetError(f"unknown preset {name!r}; known: {', '.join(PRESET_NAMES)}") from None
    cfg = build_config(name)  # fail loudly if a preset ever stops validating
    return {
        "name": preset.name,
        "title": preset.title,
        "summary": preset.summary,
        "channels": list(preset.channels),
        "jobs": list(preset.jobs),
        "skills": list(preset.skills),
        "notes": list(preset.notes),
        "security": cfg.security_cfg(),
        "valid": True,
    }


def list_presets() -> list[dict]:
    return [describe(name) for name in PRESET_NAMES]