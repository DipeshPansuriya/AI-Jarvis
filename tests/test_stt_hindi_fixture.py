"""P2-04: fixture hooks for real Hindi/Hinglish recordings (D-05).

Drop wavs in ``tests/fixtures/hindi/``. Each added file gets one STT check
against a fake Whisper model, so the hook never downloads a model, never opens
a mic and never plays audio. While the folder has no ``*.wav`` the checks skip
cleanly with the instructions below.

File convention
---------------
* Name: ``hi-01.wav`` ... ``hi-20.wav`` (``docs/VERIFY-ON-DEVICE.md`` section 3)
  or ``hi-mixed-01.wav`` ... (``docs/research/hindi-prompts.md``). Any
  ``*.wav`` is picked up; ``room-tone.wav`` and names starting with ``_`` or
  ``.`` are ignored.
* Format: PCM wav, mono preferred. 8/16/32-bit PCM is read and resampled to
  16 kHz by ``jarvis.io.read_wav``. A 24-bit wav is not readable by the
  stdlib ``wave`` loader, so export 16-bit before dropping it in, e.g.
  ``afconvert -f WAVE -d LEI16@16000 in.wav hi-01.wav``.
* One sentence per file, 0.3-60 s. A silent or too-short take fails with the
  file name instead of scoring zero.
* Sidecar (optional): ``hi-01.json`` next to ``hi-01.wav`` (``hi-01.wav.json``
  is also accepted)::

      {
        "text": "मुझे कल सुबह आठ बजे याद दिला दो।",
        "refs": ["Mujhe kal subah aath baje yaad dila do."],
        "language": "hi",
        "id": "hi-02"
      }

  ``text`` is required and is the primary reference transcript. ``refs`` is an
  optional list of other acceptable spellings (e.g. Latin for a Devanagari
  loanword); ``scripts/voice_eval_hindi.py`` keeps the best score over them.
  ``language`` is a free-form label for the take (``hi``, ``hi_en``,
  ``hinglish_roman``, ...). ``id`` defaults to the file stem and must be unique
  in the folder. Unknown keys are ignored, so the sidecar can grow without
  breaking this hook.
* References are validated with the same normalisation the eval uses (digits
  spoken, punctuation dropped): a sidecar whose reference normalises to
  nothing fails loudly instead of silently scoring 0.

What each added wav exercises
-----------------------------
* both Hindi listening modes from ``src/jarvis/ui/voice_extras.py``: ``hi_en``
  (candidates ``[hi, en]``; detection must land on Hindi in this fake) and
  ``hindi`` (pinned ``[hi]``, no detection call);
* a read/format/duration/level sanity check on the real audio;
* sidecar schema, uniqueness and scoreability checks when a sidecar exists.

Accuracy is NOT asserted here: the model is a fake and the transcript is
fixed. Real accuracy is the device run in ``docs/VERIFY-ON-DEVICE.md`` (B-05).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from jarvis.io import read_wav, write_wav
from jarvis.stages.base import AudioClip
from jarvis.stages.stt import FasterWhisperStt

pytestmark = pytest.mark.hindi_fixture

REPO = Path(__file__).resolve().parents[1]
HINDI_DIR = REPO / "tests" / "fixtures" / "hindi"
EVAL_SCRIPT = REPO / "scripts" / "voice_eval_hindi.py"

IGNORED_NAMES = {"room-tone.wav"}
MIN_SECONDS = 0.3
MAX_SECONDS = 60.0
SILENT_PEAK = 0.01
DEFAULT_FAKE_TEXT = "नमस्ते, आज मौसम कैसा है"
HINDI_PROMPT = "नमस्ते, आज मौसम कैसा है? कृपया हिंदी में बोलिए।"


class HindiFixtureError(AssertionError):
    """A wav or sidecar in tests/fixtures/hindi/ does not follow the convention."""


@dataclass(frozen=True)
class HindiCase:
    wav: Path
    reference: str | None = None
    refs: tuple[str, ...] = ()
    language: str | None = None
    case_id: str = ""

    @property
    def references(self) -> tuple[str, ...]:
        """Every acceptable transcript, primary first."""
        if self.reference is None:
            return ()
        return (self.reference, *self.refs)


@dataclass(frozen=True)
class SttMode:
    """One Hindi listening mode; cfg mirrors ui/voice_extras.MODE_PRESETS."""

    name: str
    cfg: dict
    detects: bool  # True: candidates > 1, so _pick_language calls detect_language


MODES = (
    pytest.param(SttMode("hi_en", {"language": None, "language_candidates": ["hi", "en"]}, True), id="hi_en"),
    pytest.param(SttMode("hindi", {"language": None, "language_candidates": ["hi"]}, False), id="hindi"),
)


def _wavs_in(folder: Path) -> list[Path]:
    """Recordings in `folder`, in filename order (room tone and scratch files out)."""
    if not folder.is_dir():
        return []
    found = [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() == ".wav"
        and p.name.lower() not in IGNORED_NAMES
        and not p.name.startswith(("_", "."))
    ]
    return sorted(found, key=lambda p: p.name)


#: Wavs present at collection time. Adding a file creates tests; the folder is
#: empty in the repo until Dipesh records (D-05), so every audio test skips.
WAVS = _wavs_in(HINDI_DIR)


def sidecar_for(wav: Path) -> Path | None:
    """`hi-01.json` next to `hi-01.wav`; `hi-01.wav.json` is accepted too."""
    for candidate in (wav.with_suffix(".json"), wav.with_name(wav.name + ".json")):
        if candidate.is_file():
            return candidate
    return None


def _read_sidecar(wav: Path, path: Path) -> tuple[str, tuple[str, ...], str | None, str]:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise HindiFixtureError(f"{path.name}: cannot read sidecar ({exc})") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HindiFixtureError(
            f"{path.name}: sidecar is not valid JSON ({exc.msg}, line {exc.lineno})"
        ) from exc

    if not isinstance(data, dict):
        raise HindiFixtureError(f'{path.name}: sidecar must be a JSON object with a "text" key')

    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        raise HindiFixtureError(
            f'{path.name}: "text" must be a non-empty string, the reference transcript for {wav.name}'
        )
    if "\n" in text.strip():
        raise HindiFixtureError(f'{path.name}: "text" must be one line (one sentence per file)')

    refs_raw = data.get("refs", [])
    if not isinstance(refs_raw, list):
        raise HindiFixtureError(
            f'{path.name}: "refs" must be a list of strings, not {type(refs_raw).__name__}'
        )
    refs = []
    for i, ref in enumerate(refs_raw):
        if not isinstance(ref, str) or not ref.strip():
            raise HindiFixtureError(f'{path.name}: "refs[{i}]" must be a non-empty string')
        if "\n" in ref.strip():
            raise HindiFixtureError(f'{path.name}: "refs[{i}]" must be one line')
        refs.append(ref.strip())

    language = data.get("language")
    if language is not None and (not isinstance(language, str) or not language.strip()):
        raise HindiFixtureError(f'{path.name}: "language" must be a non-empty string when present')

    case_id = data.get("id", wav.stem)
    if not isinstance(case_id, str) or not case_id.strip():
        raise HindiFixtureError(f'{path.name}: "id" must be a non-empty string when present')

    return text.strip(), tuple(refs), (language.strip() if language else None), case_id.strip()


def load_case(wav: Path) -> HindiCase:
    """One recording plus its optional sidecar metadata."""
    side = sidecar_for(wav)
    if side is None:
        return HindiCase(wav=wav, case_id=wav.stem)
    text, refs, language, case_id = _read_sidecar(wav, side)
    return HindiCase(wav=wav, reference=text, refs=refs, language=language, case_id=case_id)


def discover(folder: Path = HINDI_DIR) -> list[HindiCase]:
    """All cases in `folder`; duplicate sidecar ids are a convention error."""
    cases = [load_case(wav) for wav in _wavs_in(folder)]
    seen: dict[str, Path] = {}
    for case in cases:
        if case.case_id in seen:
            raise HindiFixtureError(
                f"id {case.case_id!r} is used by both {seen[case.case_id].name} and "
                f'{case.wav.name}; the sidecar "id" must be unique in the folder'
            )
        seen[case.case_id] = case.wav
    return cases


def _read_clip(path: Path) -> AudioClip:
    """read_wav with a conversion hint when a recorder wrote an unsupported wav."""
    try:
        return read_wav(path)
    except (wave.Error, ValueError, EOFError) as exc:
        raise HindiFixtureError(
            f"{path.name}: cannot decode as PCM wav ({exc}). Export 16-bit PCM mono, e.g. "
            f"`afconvert -f WAVE -d LEI16@16000 {path.name} {path.stem}-16k.wav`."
        ) from exc


def _assert_plausible(path: Path, clip: AudioClip) -> None:
    if clip.sample_rate != 16000:
        raise HindiFixtureError(f"{path.name}: read_wav must resample to 16 kHz, got {clip.sample_rate}")
    if not MIN_SECONDS <= clip.duration_s <= MAX_SECONDS:
        raise HindiFixtureError(
            f"{path.name}: {clip.duration_s:.2f}s is outside {MIN_SECONDS}-{MAX_SECONDS}s; "
            "one sentence per file (room tone belongs in room-tone.wav)"
        )
    if not np.isfinite(clip.samples).all():
        raise HindiFixtureError(f"{path.name}: samples contain NaN or Inf")
    peak = float(np.max(np.abs(clip.samples)))
    if peak <= SILENT_PEAK:
        raise HindiFixtureError(
            f"{path.name}: peak {peak:.4f} looks silent; a spoken take peaks well above {SILENT_PEAK}"
        )


class _FakeWhisper:
    """Same shape as faster_whisper.WhisperModel for the two calls STT makes."""

    def __init__(self, text: str, probs=(("ur", 0.5), ("hi", 0.3), ("en", 0.2))):
        self.text = text
        self.probs = list(probs)
        self.detect_calls = 0
        self.transcribe_calls: list[dict] = []
        self.audio: np.ndarray | None = None

    def detect_language(self, audio=None, **kw):
        self.detect_calls += 1
        best = max(self.probs, key=lambda p: p[1])
        return best[0], best[1], self.probs

    def transcribe(self, audio, **kw):
        self.audio = np.asarray(audio)
        self.transcribe_calls.append(kw)
        return [SimpleNamespace(text=f" {self.text} ")], SimpleNamespace(language=kw.get("language"))


def _write_silence(path: Path, seconds: float = 0.5, rate: int = 16000) -> None:
    clip = AudioClip(samples=np.zeros(int(rate * seconds), dtype=np.float32), sample_rate=rate)
    write_wav(path, clip)


def _eval_module():
    """Import P2-03's scoring helpers so references match the real judge."""
    spec = importlib.util.spec_from_file_location("voice_eval_hindi_for_fixture_hook", EVAL_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- the hook itself


def test_fixture_folder_is_committed_and_reports_how_to_add_recordings():
    assert HINDI_DIR.is_dir(), f"{HINDI_DIR} must exist (kept by .gitkeep) even with no recordings"
    assert (HINDI_DIR / ".gitkeep").is_file(), "tests/fixtures/hindi/.gitkeep must stay committed"
    if not WAVS:
        pytest.skip(
            "no Hindi recordings yet (D-05): drop hi-01.wav ... hi-20.wav into "
            "tests/fixtures/hindi/; names, format and the optional sidecar json are in "
            "tests/test_stt_hindi_fixture.py's docstring"
        )
    for wav in WAVS:
        assert wav.stat().st_size > 0, f"{wav.name} is empty"


# ---------------------------------------------------------------- convention unit tests


def test_discovery_ignores_room_tone_and_scratch_files(tmp_path):
    assert _wavs_in(tmp_path) == []
    assert _wavs_in(tmp_path / "missing") == []

    _write_silence(tmp_path / "room-tone.wav")
    _write_silence(tmp_path / "room-tone.WAV")
    _write_silence(tmp_path / "_scratch.wav")
    _write_silence(tmp_path / ".hidden.wav")
    _write_silence(tmp_path / "hi-04.wav")
    _write_silence(tmp_path / "hi-02.wav")

    assert [p.name for p in _wavs_in(tmp_path)] == ["hi-02.wav", "hi-04.wav"]


def test_sidecar_convention_is_documented_and_enforced(tmp_path):
    wav = tmp_path / "hi-02.wav"
    _write_silence(wav)
    assert load_case(wav).reference is None  # a wav without a sidecar is valid

    (tmp_path / "hi-02.json").write_text(
        json.dumps(
            {
                "text": "मुझे कल सुबह आठ बजे याद दिला दो।",
                "refs": ["Mujhe kal subah aath baje yaad dila do."],
                "language": "hi",
                "id": "hi-02",
                "future_key": "ignored",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    case = load_case(wav)
    assert case.reference == "मुझे कल सुबह आठ बजे याद दिला दो।"
    assert case.refs == ("Mujhe kal subah aath baje yaad dila do.",)
    assert case.language == "hi"
    assert case.case_id == "hi-02"
    assert case.references == (case.reference, *case.refs)
    assert [c.wav.name for c in discover(tmp_path)] == ["hi-02.wav"]

    # `hi-03.wav.json` is the same convention with the extension doubled.
    wav3 = tmp_path / "hi-03.wav"
    _write_silence(wav3)
    (tmp_path / "hi-03.wav.json").write_text(
        json.dumps({"text": "नमस्ते"}, ensure_ascii=False), encoding="utf-8"
    )
    assert load_case(wav3).reference == "नमस्ते"

    bad_cases = {
        "missing text": json.dumps({"refs": []}),
        "text as a number": json.dumps({"text": 5}),
        "refs as a bare string": json.dumps({"text": "ok", "refs": "not a list"}),
        "empty ref": json.dumps({"text": "ok", "refs": [""]}),
        "language as a number": json.dumps({"text": "ok", "language": 3}),
        "id as a number": json.dumps({"text": "ok", "id": 3}),
        "not valid json": "{",
        "not an object": "[]",
        "text on two lines": json.dumps({"text": "one\ntwo"}),
    }
    for label, payload in bad_cases.items():
        (tmp_path / "hi-02.json").write_text(payload, encoding="utf-8")
        with pytest.raises(HindiFixtureError, match="hi-02"):
            load_case(wav)

    # A sidecar id shared by two files is a convention error, not a silent overwrite.
    (tmp_path / "hi-02.json").write_text(
        json.dumps({"text": "ok", "id": "hi-02"}), encoding="utf-8"
    )
    wav_dup = tmp_path / "hi-05.wav"
    _write_silence(wav_dup)
    (tmp_path / "hi-05.json").write_text(
        json.dumps({"text": "ok", "id": "hi-02"}), encoding="utf-8"
    )
    with pytest.raises(HindiFixtureError, match="unique"):
        discover(tmp_path)


def test_unreadable_wav_and_silent_take_fail_with_the_file_name(tmp_path):
    # A 24-bit wav is a normal recorder export and the stdlib loader rejects it;
    # the hook must say how to convert, not show a bare "sample width: 3".
    path = tmp_path / "hi-24.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)
        w.setframerate(48000)
        w.writeframes(b"\x00\x00\x00" * 48000)
    with pytest.raises(HindiFixtureError, match="16-bit"):
        _read_clip(path)

    silent = tmp_path / "hi-silent.wav"
    _write_silence(silent)
    with pytest.raises(HindiFixtureError, match="hi-silent.wav.*silent"):
        _assert_plausible(silent, read_wav(silent))

    short = tmp_path / "hi-short.wav"
    _write_silence(short, seconds=0.1)
    with pytest.raises(HindiFixtureError, match="hi-short.wav"):
        _assert_plausible(short, read_wav(short))


# ---------------------------------------------------------------- real wavs (run once added)


@pytest.mark.parametrize("mode", MODES, ids=[m.id for m in MODES])
@pytest.mark.parametrize("wav", WAVS, ids=[p.name for p in WAVS])
def test_recorded_wav_reaches_the_stt_stage(wav, mode, monkeypatch):
    # With `_model` installed below, _load() must never import faster-whisper; a real
    # import or model download would hit this poisoned module and fail the test.
    monkeypatch.setitem(sys.modules, "faster_whisper", None)

    case = load_case(wav)
    clip = _read_clip(wav)
    _assert_plausible(wav, clip)

    expected_text = case.reference or DEFAULT_FAKE_TEXT
    fake = _FakeWhisper(expected_text)
    stt = FasterWhisperStt(
        {
            "model": "small",
            "compute_type": "int8",
            "beam_size": 5,
            "initial_prompt_by_language": {"hi": HINDI_PROMPT},
            **mode.cfg,
        }
    )
    stt._model = fake

    tr = stt.transcribe(clip)

    assert len(fake.transcribe_calls) == 1
    kw = fake.transcribe_calls[0]
    assert kw["language"] == "hi", f"{wav.name}: {mode.name} must transcribe as Hindi, got {kw['language']!r}"
    assert kw["initial_prompt"] == HINDI_PROMPT
    assert kw["beam_size"] == 5
    assert kw["vad_filter"] is False  # the pipeline's own VAD stage already ran
    assert fake.detect_calls == (1 if mode.detects else 0)
    assert fake.audio is not None
    assert fake.audio.shape == clip.samples.shape, "the full wav must reach the model"
    assert fake.audio.dtype == np.float32

    assert tr.text == expected_text  # fake output is stripped, not mangled
    assert tr.language == "hi"
    assert tr.duration_s == pytest.approx(clip.duration_s)


@pytest.mark.parametrize("wav", WAVS, ids=[p.name for p in WAVS])
def test_sidecar_reference_is_scoreable(wav):
    case = load_case(wav)
    if case.reference is None:
        pytest.skip(f"{wav.name}: no sidecar; add {wav.stem}.json to score this take")

    ev = _eval_module()
    normalised = ev.norm_text(case.reference)
    assert normalised, f"{wav.name}: reference normalises to nothing: {case.reference!r}"
    for ref in case.references:
        assert ev.norm_text(ref), f"{wav.name}: ref normalises to nothing: {ref!r}"
    # The reference set contains the primary transcript, so the real judge scores it 0.0.
    assert ev.best_over_refs(list(case.references), case.reference)["cer"] == 0.0
    assert ev.best_over_refs(list(case.references), case.reference)["wer"] == 0.0
