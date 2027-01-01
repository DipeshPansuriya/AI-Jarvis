"""Settings: what an everyday user sees (Basic) and what waits behind Advanced.

Pure data and two tiny functions, so the rule is testable without Qt. Group
titles and field keys come from ``settings.field_groups``.
"""

from __future__ import annotations

# Shown by default. Every other group (email, calendar, browser, memory, media,
# reminders, tools) is Advanced.
BASIC_GROUPS: tuple[str, ...] = (
    "Helpful extras", "Appearance", "General", "LLM", "Wake word", "Voice", "Calendar",
)

# Inside a basic group only these fields are basic; None means all of them.
BASIC_FIELDS: dict[str, frozenset[str] | None] = {
    "Appearance": None,
    "General": None,
    "LLM": frozenset({"llm.active_profile"}),
    "Wake word": frozenset({"wake.mode", "wake.wake_word.enabled", "wake.name.always_listen"}),
    "Voice": frozenset({"app.language", "voice_selection.provider", "tts.kokoro.speed",
                        "wake.push_to_talk.device"}),
    "Calendar": frozenset({"calendar.enabled"}),
}


def field_is_basic(group_title: str, key: str) -> bool:
    if group_title not in BASIC_GROUPS:
        return False
    keys = BASIC_FIELDS.get(group_title)
    return keys is None or key in keys


def group_is_basic(group_title: str) -> bool:
    return group_title in BASIC_GROUPS
