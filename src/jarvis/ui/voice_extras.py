"""Settings > Voice extras: Hindi voice routing, listening language, voice character.

Only config keys, no audio code. The keys are the ones Lane V (row 2366) and V2 (row 2372)
read: ``tts.kokoro.routing.*`` (incl. ``run_level``), ``stt.faster_whisper.language_candidates``,
``stt.faster_whisper.hinglish_prompt``, ``app.reply_script``, ``voice.preset`` and
``voice.preset_english_only``. This view writes them through the settings store; it never
plays or loads a voice.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import QCheckBox, QComboBox, QGroupBox, QHBoxLayout, QLabel, QVBoxLayout

from .. import i18n
from . import a11y

HINDI_VOICES = ("hf_alpha", "hf_beta", "hm_omega", "hm_psi")
PRESETS = ("none", "calm", "crisp", "deep", "jarvis")
REPLY_SCRIPTS = ("auto", "devanagari", "latin")
STT_CHOICES = ("auto", "hi_en", "hindi", "english")
# Whisper only uses candidates when `language` is None; "english" pins it.
STT_VALUES: dict[str, dict] = {
    "auto": {"stt.faster_whisper.language_candidates": [], "stt.faster_whisper.language": None},
    "hi_en": {"stt.faster_whisper.language_candidates": ["hi", "en"], "stt.faster_whisper.language": None},
    "hindi": {"stt.faster_whisper.language_candidates": ["hi"], "stt.faster_whisper.language": None},
    "english": {"stt.faster_whisper.language_candidates": ["en"], "stt.faster_whisper.language": "en"},
}


def cached_voices(root: str | None = None) -> set[str]:
    """Kokoro voices already in the local Hugging Face cache (offline check only)."""
    base = root or os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    pattern = str(Path(base) / "hub" / "models--hexgrad--Kokoro-82M" / "snapshots" / "*" / "voices" / "*.pt")
    return {Path(p).stem for p in glob.glob(pattern)}


def stt_choice_of(candidates, language) -> str:
    cands = [str(c) for c in (candidates or [])]
    if cands == ["hi", "en"] or cands == ["en", "hi"]:
        return "hi_en"
    if cands == ["hi"]:
        return "hindi"
    if cands == ["en"] or language == "en":
        return "english"
    return "auto"


class VoiceExtrasGroup(QGroupBox):
    changed = Signal(dict)  # {dotted key: value}, one or several keys

    def __init__(self, merged: dict, parent=None, language: str | None = None,
                 voices_available=cached_voices):
        super().__init__(parent)
        self.setObjectName("voiceExtras")
        self.language = i18n.normalize(language)
        self._voices_available = voices_available
        self._english_only: list[str] = []
        self._loading = True
        box = QVBoxLayout(self)
        box.setContentsMargins(12, 16, 12, 10)
        box.setSpacing(6)

        self.hindi_box = QCheckBox()
        self.hindi_box.toggled.connect(lambda on: self._emit({"tts.kokoro.routing.enabled": bool(on)}))
        box.addWidget(self.hindi_box)
        row = QHBoxLayout()
        self.voice_label = QLabel()
        self.voice_combo = QComboBox()
        self.voice_combo.setObjectName("hindiVoice")
        self.voice_combo.currentIndexChanged.connect(
            lambda _i: self._emit({"tts.kokoro.routing.hindi_voice": self.voice_combo.currentData()}))
        row.addWidget(self.voice_label)
        row.addWidget(self.voice_combo, 1)
        box.addLayout(row)
        self.romanized_box = QCheckBox()
        self.romanized_box.toggled.connect(lambda on: self._emit({"tts.kokoro.routing.romanized": bool(on)}))
        box.addWidget(self.romanized_box)
        self.normalize_box = QCheckBox()
        self.normalize_box.toggled.connect(lambda on: self._emit({"tts.kokoro.routing.normalize": bool(on)}))
        box.addWidget(self.normalize_box)
        self.run_level_box = QCheckBox()
        self.run_level_box.toggled.connect(lambda on: self._emit({"tts.kokoro.routing.run_level": bool(on)}))
        box.addWidget(self.run_level_box)

        row = QHBoxLayout()
        self.reply_script_label = QLabel()
        self.reply_script_combo = QComboBox()
        self.reply_script_combo.setObjectName("replyScript")
        self.reply_script_combo.currentIndexChanged.connect(
            lambda _i: self._emit({"app.reply_script": self.reply_script_combo.currentData()}))
        row.addWidget(self.reply_script_label)
        row.addWidget(self.reply_script_combo, 1)
        box.addLayout(row)
        self.reply_script_note = QLabel()
        self.reply_script_note.setObjectName("muted")
        self.reply_script_note.setWordWrap(True)
        box.addWidget(self.reply_script_note)

        row = QHBoxLayout()
        self.stt_label = QLabel()
        self.stt_combo = QComboBox()
        self.stt_combo.setObjectName("sttLanguage")
        self.stt_combo.currentIndexChanged.connect(
            lambda _i: self._emit(dict(STT_VALUES[self.stt_combo.currentData() or "auto"])))
        row.addWidget(self.stt_label)
        row.addWidget(self.stt_combo, 1)
        box.addLayout(row)
        self.stt_note = QLabel()
        self.stt_note.setObjectName("muted")
        self.stt_note.setWordWrap(True)
        box.addWidget(self.stt_note)
        self.hinglish_prompt_box = QCheckBox()
        self.hinglish_prompt_box.toggled.connect(
            lambda on: self._emit({"stt.faster_whisper.hinglish_prompt": bool(on)}))
        box.addWidget(self.hinglish_prompt_box)
        self.hinglish_prompt_note = QLabel()
        self.hinglish_prompt_note.setObjectName("muted")
        self.hinglish_prompt_note.setWordWrap(True)
        box.addWidget(self.hinglish_prompt_note)

        row = QHBoxLayout()
        self.preset_label = QLabel()
        self.preset_combo = QComboBox()
        self.preset_combo.setObjectName("voicePreset")
        self.preset_combo.currentIndexChanged.connect(self._on_preset)
        row.addWidget(self.preset_label)
        row.addWidget(self.preset_combo, 1)
        box.addLayout(row)
        self.preset_note = QLabel()
        self.preset_note.setObjectName("muted")
        self.preset_note.setWordWrap(True)
        box.addWidget(self.preset_note)
        self.english_only_box = QCheckBox()
        self.english_only_box.toggled.connect(self._on_english_only)
        box.addWidget(self.english_only_box)

        self.set_merged(merged)
        self._loading = False

    def _on_preset(self, _i: int) -> None:
        self._emit({"voice.preset": self.preset_combo.currentData()})
        self._sync_english_only()

    def _on_english_only(self, on: bool) -> None:
        """Add or remove only the chosen preset; names the user listed by hand stay."""
        preset = str(self.preset_combo.currentData() or "none")
        if self._loading or preset == "none":
            return
        names = [n for n in self._english_only if n.lower() != preset]
        if on:
            names.append(preset)
        self._english_only = names
        self._emit({"voice.preset_english_only": list(names)})

    def _sync_english_only(self) -> None:
        preset = str(self.preset_combo.currentData() or "none")
        was, self._loading = self._loading, True
        self.english_only_box.setEnabled(preset != "none")
        self.english_only_box.setChecked(preset != "none" and preset in [n.lower() for n in self._english_only])
        self._loading = was

    def _t(self, name: str) -> str:
        return i18n.t(name, self.language)

    def _emit(self, changes: dict) -> None:
        if not self._loading:
            self.changed.emit(changes)

    def set_language(self, language: str | None, merged: dict | None = None) -> None:
        self.language = i18n.normalize(language)
        self.set_merged(merged if merged is not None else self._merged)

    def set_merged(self, merged: dict) -> None:
        self._merged = merged or {}
        was, self._loading = self._loading, True
        kokoro = ((self._merged.get("tts") or {}).get("kokoro") or {})
        routing = kokoro.get("routing") or {}
        fw = ((self._merged.get("stt") or {}).get("faster_whisper") or {})
        voice = self._merged.get("voice") or {}

        self.setTitle(self._t("voice.extras.title").upper())
        self.hindi_box.setText(self._t("voice.extras.hindi_on"))
        self.hindi_box.setChecked(bool(routing.get("enabled", False)))
        self.voice_label.setText(self._t("voice.extras.hindi_voice"))
        self.romanized_box.setText(self._t("voice.extras.romanized"))
        self.romanized_box.setChecked(bool(routing.get("romanized", True)))
        self.normalize_box.setText(self._t("voice.extras.normalize"))
        self.normalize_box.setChecked(bool(routing.get("normalize", True)))
        self.run_level_box.setText(self._t("voice.extras.run_level"))
        self.run_level_box.setChecked(bool(routing.get("run_level", False)))
        self.reply_script_label.setText(self._t("voice.extras.reply_script"))
        self.reply_script_note.setText(self._t("voice.extras.reply_script_note"))
        self.reply_script_combo.clear()
        for choice in REPLY_SCRIPTS:
            self.reply_script_combo.addItem(self._t(f"voice.extras.reply_script.{choice}"), choice)
        want_script = str((self._merged.get("app") or {}).get("reply_script") or "auto").strip().lower()
        self.reply_script_combo.setCurrentIndex(max(0, self.reply_script_combo.findData(want_script)))
        self.hinglish_prompt_box.setText(self._t("voice.extras.hinglish_prompt"))
        self.hinglish_prompt_note.setText(self._t("voice.extras.hinglish_prompt_note"))
        self.hinglish_prompt_box.setChecked(bool(fw.get("hinglish_prompt", False)))
        self.english_only_box.setText(self._t("voice.extras.english_only"))
        self.stt_label.setText(self._t("voice.extras.stt"))
        self.stt_note.setText(self._t("voice.extras.stt_note"))
        self.preset_label.setText(self._t("voice.extras.preset"))
        self.preset_note.setText(self._t("voice.extras.preset_note"))

        have = self._voices_available()
        current = str(routing.get("hindi_voice") or HINDI_VOICES[0])
        self.voice_combo.clear()
        for name in HINDI_VOICES:
            ready = name in have or name == current
            label = name if ready else f"{name} ({self._t('voice.extras.need_download')})"
            self.voice_combo.addItem(label, name)
            if not ready:  # not selectable until it is downloaded
                model = self.voice_combo.model()
                if isinstance(model, QStandardItemModel):
                    model.item(self.voice_combo.count() - 1).setEnabled(False)
        if current not in HINDI_VOICES:  # a voice set by hand: show it as it is, never as hf_alpha
            self.voice_combo.addItem(f"{current} ({self._t('voice.extras.unknown_voice')})", current)
            model = self.voice_combo.model()
            if isinstance(model, QStandardItemModel):
                model.item(self.voice_combo.count() - 1).setEnabled(False)
        self.voice_combo.setCurrentIndex(max(0, self.voice_combo.findData(current)))

        self.stt_combo.clear()
        for choice in STT_CHOICES:
            self.stt_combo.addItem(self._t(f"voice.extras.stt.{choice}"), choice)
        self.stt_combo.setCurrentIndex(
            self.stt_combo.findData(stt_choice_of(fw.get("language_candidates"), fw.get("language"))))

        self.preset_combo.clear()
        for preset in PRESETS:
            self.preset_combo.addItem(self._t(f"voice.extras.preset.{preset}"), preset)
        want = str(voice.get("preset") or "none")
        self.preset_combo.setCurrentIndex(max(0, self.preset_combo.findData(want)))
        self._english_only = [str(n) for n in (voice.get("preset_english_only") or [])]
        self._sync_english_only()

        for widget, name in (
            (self.hindi_box, "voice.extras.hindi_on"), (self.voice_combo, "voice.extras.hindi_voice"),
            (self.romanized_box, "voice.extras.romanized"), (self.normalize_box, "voice.extras.normalize"),
            (self.stt_combo, "voice.extras.stt"), (self.preset_combo, "voice.extras.preset"),
            (self.reply_script_combo, "voice.extras.reply_script"), (self.run_level_box, "voice.extras.run_level"),
            (self.hinglish_prompt_box, "voice.extras.hinglish_prompt"), (self.english_only_box, "voice.extras.english_only"),
        ):
            a11y.describe(widget, self._t(name))
        self._loading = was
