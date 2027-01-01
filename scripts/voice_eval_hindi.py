#!/usr/bin/env python
"""Hindi + English voice eval with objective proxies (row 2366, Lane V).

    .venv/bin/python scripts/voice_eval_hindi.py all [--judge small]
    .venv/bin/python scripts/voice_eval_hindi.py tts --backend kokoro_routed
    .venv/bin/python scripts/voice_eval_hindi.py asr --judge small
    .venv/bin/python scripts/voice_eval_hindi.py stt --model small
    .venv/bin/python scripts/voice_eval_hindi.py textcer
    .venv/bin/python scripts/voice_eval_hindi.py report
    .venv/bin/python scripts/voice_eval_hindi.py tts --backend kokoro_routed --resume
    .venv/bin/python scripts/voice_eval_hindi.py all --resume

What it measures (nothing is played; every wav is written to --work, default out/voice_eval):
  TTS    synthesize the fixture set (tests/fixtures/voice_eval_hindi.json) with each
         backend, transcribe the wav back with a faster-whisper judge (language forced to
         the expected one, and auto) and score CER/WER against the source text. Digits are
         expanded on both sides (text_norm) so "10:30" in the ASR output equals "दस बजकर
         तीस मिनट". Also: load seconds, process RSS, synth seconds per audio second.
  Route  which voice / lang_code each sentence got, against the expected language.
  STT    fixtures spoken by macOS `say` voices (Lekha hi_IN, Rishi en_IN, Samantha en_US),
         transcribed by each cached faster-whisper size in several language modes, plus
         Maya Transcribe (style mixed); CER/WER, seconds, RSS.
  Textcer  text-level CER proxy with no audio and no model: the text handed to the Hindi
         G2P vs the Devanagari reference, with the config loanword map off and on. It
         cannot replace the judge's round-trip CER; it shows how much Latin is left.

RESUME: every finished unit (one synthesized wav, one judged clip, one mode/item
transcription, one `all` step) is recorded in <work>/checkpoint.json with a signature
over the fixture file, the item text and, where relevant, the wav file. `--resume` skips
units whose signature still matches; a checkpoint hit for a wav also needs the wav to
exist, so deleting one file re-runs just that sentence. Without `--resume` the checkpoint
is still written, so a crashed run can be resumed; `--fresh` deletes it first. Editing the
fixture file invalidates every unit. The checkpoint never stores audio, keys or timings
from another judge/model: the judge and model names are part of the signature.

LIMITS, read before trusting any number: the metrics are proxies. An ASR model with a
language prior can "hear" the right words in a mispronounced clip (optimistic), and
cannot judge naturalness, accent or prosody. STT audio is synthetic `say` speech, not a
human: real human Hindi/Hinglish accuracy is UNVERIFIED. Nothing is downloaded
(HF_HUB_OFFLINE=1); a backend whose files are not cached is reported as skipped.
Keys are read by env NAME only and never printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

FIXTURES = REPO / "tests" / "fixtures" / "voice_eval_hindi.json"
DEFAULT_WORK = REPO / "out" / "voice_eval"
DEFAULT_REPORT = DEFAULT_WORK / "ai-jarvis-hindi-voice-eval.md"
DATA_BEGIN, DATA_END = "<!-- DATA:BEGIN -->", "<!-- DATA:END -->"
BASE_CATS = ("hi", "hinglish_roman", "mixed", "numnames", "en")  # the original 40 sentences (row 2366)
CATS = (*BASE_CATS, "loanword")  # + Lane V2 loanword subset (row 2372)
HINDI_VOICE_BACKENDS = ("kokoro_routed_hf_beta", "kokoro_routed_hm_omega", "kokoro_routed_hm_psi")  # row 2372
TTS_BACKENDS = ("kokoro_en", "kokoro_hindi_voice", "kokoro_routed", "kokoro_runs", *HINDI_VOICE_BACKENDS, "say_lekha")
STT_SIZES = ("base", "small", "medium", "large-v3")
STT_PROMPT_LATIN = (  # the hi_en prompt i18n.apply_language sets today
    "Hinglish: mix of Hindi and English in Latin script. Example: 'Aaj ka plan kya hai, let's discuss.'"
)
STT_PROMPT_DEV = "आज की meeting का plan क्या है? Let's discuss the schedule."
SAY_VOICES = {"hi": "Lekha", "hinglish_roman": "Rishi", "hinglish_dev": "Lekha", "mixed": "Lekha", "en": "Samantha"}


# ---------------------------------------------------------------- scoring (pure)


def norm_text(text: str) -> str:
    """Comparable form: digits expanded, NFC, lowercase, no punctuation, lenient Devanagari marks."""
    from jarvis.text_norm import normalize_for_speech

    t = unicodedata.normalize("NFC", text or "")
    lang = "hi" if any("ऀ" <= ch <= "ॿ" for ch in t) else "en"
    t = normalize_for_speech(t, lang).lower()
    t = t.replace("़", "").replace("ँ", "ं")  # nukta off, chandrabindu = anusvara
    t = unicodedata.normalize("NFC", t)
    t = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in t)
    return " ".join(t.split())


def edit_distance(a, b) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    r, h = norm_text(ref).replace(" ", ""), norm_text(hyp).replace(" ", "")
    return min(1.0, edit_distance(r, h) / max(len(r), 1))


def wer(ref: str, hyp: str) -> float:
    r, h = norm_text(ref).split(), norm_text(hyp).split()
    return min(1.0, edit_distance(r, h) / max(len(r), 1))


def best_over_refs(refs: list[str], hyp: str) -> dict:
    """Score against every acceptable reference (e.g. romanized and Devanagari); keep the best CER."""
    best = min(((cer(r, hyp), wer(r, hyp)) for r in refs), key=lambda x: x[0])
    return {"cer": round(best[0], 4), "wer": round(best[1], 4)}


def mean(values):
    return round(statistics.fmean(values), 4) if values else None


# ---------------------------------------------------------------- checkpoint (pure)


CKPT_NAME = "checkpoint.json"
CKPT_VERSION = 1


def ckpt_path(work) -> Path:
    return Path(work) / CKPT_NAME


def load_ckpt(work) -> dict:
    """Read <work>/checkpoint.json. Missing, corrupt or foreign-version files are empty checkpoints."""
    try:
        data = json.loads(ckpt_path(work).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": CKPT_VERSION, "units": {}}
    if not isinstance(data, dict) or data.get("version") != CKPT_VERSION or not isinstance(data.get("units"), dict):
        return {"version": CKPT_VERSION, "units": {}}
    return data


def save_ckpt(work, ckpt: dict) -> None:
    """Atomic write, merged with the units already on disk (a child process may have added some).

    The in-memory units win on a key clash: they are the ones this process just wrote.
    """
    path = ckpt_path(work)
    units = dict(load_ckpt(work)["units"])
    units.update(ckpt.get("units") or {})
    ckpt["version"] = CKPT_VERSION
    ckpt["units"] = units
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(ckpt, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def unit_key(*parts) -> str:
    return ":".join(str(p) for p in parts)


def unit_sig(*parts) -> str:
    blob = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def dataset_signature(path=FIXTURES) -> str:
    """Change the fixture file and every checkpoint unit goes stale, by construction."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def get_unit(ckpt: dict, key: str, sig: str):
    unit = ckpt.get("units", {}).get(key)
    if isinstance(unit, dict) and unit.get("sig") == sig and unit.get("status") == "done":
        return unit
    return None


def put_unit(ckpt: dict, key: str, sig: str, **payload) -> dict:
    unit = {"sig": sig, "status": "done", "at": time.strftime("%Y-%m-%dT%H:%M:%S"), **payload}
    ckpt.setdefault("units", {})[key] = unit
    return unit


# ---------------------------------------------------------------- fixtures


def load_fixtures(path: Path = FIXTURES) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["sentences"]


def tts_items(fixtures: list[dict]) -> list[dict]:
    """One item per sentence (variant A) plus the Devanagari+Latin form (variant B) where given."""
    items = []
    for s in fixtures:
        items.append({"key": s["id"], "variant": "A", "text": s["text"], "refs": s["refs"],
                      "expect": s["expect"], "cat": s["cat"]})
        if s.get("dev"):
            items.append({"key": s["id"] + "-dev", "variant": "B", "text": s["dev"], "refs": s["refs"],
                          "expect": s["expect"], "cat": s["cat"]})
    return items


def stt_items(fixtures: list[dict]) -> list[dict]:
    items = []
    for s in fixtures:
        if not s.get("stt"):
            continue
        items.append({"key": s["id"], "group": s["cat"], "say": SAY_VOICES[s["cat"]], "text": s["text"],
                      "refs": s["refs"], "expect": s["expect"]})
        if s.get("dev"):
            items.append({"key": s["id"] + "-dev", "group": "hinglish_dev", "say": SAY_VOICES["hinglish_dev"],
                          "text": s["dev"], "refs": [s["dev"], s["text"]], "expect": s["expect"]})
    return items


def rss_mb() -> float:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True)
    return round(int(out.stdout.strip() or 0) / 1024, 1)


def say_to_wav(voice: str, text: str, path: Path, rate: int = 24000) -> None:
    subprocess.run(["say", "-v", voice, "-o", str(path), f"--data-format=LEI16@{rate}", text],
                   check=True, capture_output=True)


# ---------------------------------------------------------------- tts command


def _kokoro_cfg(voice: str, lang: str, routing: dict | None = None) -> dict:
    cfg = {"model_repo": "hexgrad/Kokoro-82M", "voice": voice, "lang_code": lang, "speed": 1.0,
           "sample_rate": 24000}
    if routing:
        cfg["routing"] = routing
    return cfg


def cached_kokoro_voices() -> list[str]:
    root = Path.home() / ".cache/huggingface/hub/models--hexgrad--Kokoro-82M/snapshots"
    return sorted({p.stem for p in root.glob("*/voices/*.pt")})


def build_tts_backend(name: str):
    from jarvis.stages.tts import KokoroTts

    if name == "kokoro_en":
        return KokoroTts(_kokoro_cfg("af_heart", "a"))
    if name == "kokoro_hindi_voice":
        return KokoroTts(_kokoro_cfg("hf_alpha", "h"))
    if name == "kokoro_routed":
        return KokoroTts(_kokoro_cfg("af_heart", "a", {"enabled": True, "hindi_voice": "hf_alpha"}))
    if name == "kokoro_runs":  # sentence routing + run-level code-mix (Lane V2)
        return KokoroTts(_kokoro_cfg("af_heart", "a", {"enabled": True, "hindi_voice": "hf_alpha", "run_level": True}))
    if name in HINDI_VOICE_BACKENDS:  # sentence routing with another Hindi voice
        return KokoroTts(_kokoro_cfg("af_heart", "a", {"enabled": True, "hindi_voice": name.removeprefix("kokoro_routed_")}))
    if name == "say_lekha":
        return None
    raise SystemExit(f"unknown backend {name!r}")


def _tts_unit(sig_prefix: tuple, it: dict) -> tuple[str, str]:
    return (unit_key("tts", *sig_prefix, it["key"]),
            unit_sig("tts", *sig_prefix, it["key"], it["text"], it["variant"], it.get("cat")))


def run_tts_items(items: list[dict], out_dir: Path, synth, ckpt: dict, sig_prefix: tuple,
                  resume: bool = False, save=None, route_fn=None) -> tuple[list[dict], int]:
    """Synthesize every pending item; a completed item comes from the checkpoint.

    `synth(item, path)` writes the wav and returns its duration in seconds. A checkpoint
    hit also needs the wav to still exist, so deleting one file re-runs just that sentence.
    Failed items are not recorded, so --resume retries them. Returns (rows, skipped count).
    """
    rows: list[dict] = []
    skipped = 0
    for it in items:
        path = Path(out_dir) / f"{it['key']}.wav"
        key, sig = _tts_unit(sig_prefix, it)
        done = get_unit(ckpt, key, sig) if resume else None
        if done is not None and path.exists() and isinstance(done.get("row"), dict):
            rows.append(done["row"])
            skipped += 1
            continue
        t1 = time.perf_counter()
        try:
            dur, err = float(synth(it, path)), None
        except Exception as exc:  # noqa: BLE001 - record and continue
            dur, err = 0.0, f"{type(exc).__name__}: {exc}"[:200]
        row = {"key": it["key"], "variant": it["variant"], "synth_s": round(time.perf_counter() - t1, 3),
               "audio_s": round(dur, 3), "error": err}
        if route_fn is not None:
            row["route"] = route_fn(it)
        if err is None:
            put_unit(ckpt, key, sig, row=row)
            if save is not None:
                save()
        rows.append(row)
    return rows, skipped


def cmd_tts(args) -> None:
    from jarvis.io import read_wav, write_wav
    from jarvis.lang_route import plan_utterance

    work = Path(args.work)
    fixtures = load_fixtures()
    items = tts_items(fixtures)
    out_dir = work / "tts" / args.backend
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = load_ckpt(work)
    sig_prefix = (args.backend, dataset_signature())
    if args.resume:
        pending = [it for it in items
                   if get_unit(ckpt, *_tts_unit(sig_prefix, it)) is None
                   or not (out_dir / f"{it['key']}.wav").exists()]
        if not pending and (out_dir / "meta.json").exists():
            print(f"tts {args.backend}: already complete in the checkpoint ({len(items)} items), nothing to do")
            return
    rss0 = rss_mb()
    tts = build_tts_backend(args.backend)
    t0 = time.perf_counter()
    if tts is not None:
        tts.warmup()
        if getattr(tts, "routing", None) is not None:
            tts._pipeline_for("h")  # load the Hindi G2P too, so first-sentence time is clean
    load_s = time.perf_counter() - t0
    rss1 = rss_mb()

    def synth(it, path):
        if tts is None:
            say_to_wav("Lekha", it["text"], path)
            return read_wav(path).duration_s
        clip = tts.synthesize(it["text"])
        write_wav(path, clip)
        return clip.duration_s

    route_fn = None
    if tts is not None and getattr(tts, "routing", None) is not None:
        routing = tts.routing

        def route_fn(it):  # noqa: F811 - only defined when routing is on
            return [{"voice": r.voice, "reason": r.reason, "text": r.text}
                    for r in plan_utterance(it["text"], routing)]

    rows, skipped = run_tts_items(items, out_dir, synth, ckpt, sig_prefix, resume=args.resume,
                                  save=lambda: save_ckpt(work, ckpt), route_fn=route_fn)
    meta = {"backend": args.backend, "load_s": round(load_s, 2), "rss_before_mb": rss0, "rss_after_mb": rss1,
            "rss_delta_mb": round(rss1 - rss0, 1), "rss_peak_mb": rss_mb(), "resumed_items": skipped, "items": rows}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = [r for r in rows if not r["error"]]
    print(f"tts {args.backend}: {len(ok)}/{len(rows)} ok, {skipped} resumed, load {load_s:.1f}s, "
          f"rss +{rss1 - rss0:.0f} MB, rtf {sum(r['synth_s'] for r in ok) / max(sum(r['audio_s'] for r in ok), 1e-9):.2f}")


# ---------------------------------------------------------------- asr judge


def run_asr_items(meta_items: list[dict], items: dict, wav_dir: Path, transcribe, ckpt: dict,
                  sig_prefix: tuple, modes: tuple, resume: bool = False, save=None,
                  clip_loader=None) -> tuple[dict, int]:
    """Judge the pending clips of one TTS backend; a judged clip comes from the checkpoint.

    `transcribe(item, mode, clip)` returns (text, language, seconds); `clip_loader(path)`
    reads a wav (tests pass a fake). The signature covers the judge name, the item refs
    and the wav file identity, so a re-synthesized wav is judged again. Returns
    (per-key entries, skipped count).
    """
    per: dict = {}
    skipped = 0
    for row in meta_items:
        wav = Path(wav_dir) / f"{row['key']}.wav"
        if row.get("error") or not wav.exists():
            continue
        it = items[row["key"]]
        stat = wav.stat()
        clip = None
        entry: dict = {}
        for mode in modes:
            key = unit_key("asr", *sig_prefix, row["key"], mode)
            sig = unit_sig("asr", *sig_prefix, row["key"], mode, stat.st_size, stat.st_mtime_ns, it["refs"])
            done = get_unit(ckpt, key, sig) if resume else None
            if done is not None and isinstance(done.get("entry"), dict):
                entry[mode] = done["entry"]
                skipped += 1
                continue
            if clip is None:
                if clip_loader is None:
                    from jarvis.io import read_wav

                    clip = read_wav(wav)
                else:
                    clip = clip_loader(wav)
            text, lang, secs = transcribe(it, mode, clip)
            entry[mode] = {"text": text, "lang": lang, "s": round(secs, 2), **best_over_refs(it["refs"], text)}
            put_unit(ckpt, key, sig, entry=entry[mode])
            if save is not None:
                save()
        per[row["key"]] = entry
    return per, skipped


def cmd_asr(args) -> None:
    from jarvis.stages.stt import FasterWhisperStt

    work = Path(args.work)
    items = {i["key"]: i for i in tts_items(load_fixtures())}
    judge = FasterWhisperStt({"model": args.judge, "language": None, "beam_size": 5})
    out_path = work / f"asr_{args.judge}.json"
    result: dict = {"judge": args.judge, "backends": {}}
    if out_path.exists():  # merge: judging a few backends must not drop the others
        result = json.loads(out_path.read_text(encoding="utf-8"))
    only = set(args.backends.split(",")) if args.backends else None
    cats = set(args.cats.split(",")) if args.cats else None
    modes = tuple(args.modes.split(",")) if args.modes else ("forced", "auto")
    ckpt = load_ckpt(work)
    sig_prefix = (args.judge, dataset_signature())
    for bdir in sorted((work / "tts").glob("*")):
        meta_path = bdir / "meta.json"
        if not meta_path.exists() or (only and bdir.name not in only):
            continue
        meta_items = [r for r in json.loads(meta_path.read_text())["items"]
                      if not cats or items[r["key"]]["cat"] in cats]
        per: dict = dict(result["backends"].get(bdir.name, {}))  # merge: a partial run keeps the rest

        def transcribe(it, mode, clip, _judge=judge):
            _judge.language = it["expect"] if mode == "forced" else None
            t1 = time.perf_counter()
            tr = _judge.transcribe(clip)
            return tr.text, tr.language, time.perf_counter() - t1

        judged, skipped = run_asr_items(meta_items, items, bdir, transcribe, ckpt, sig_prefix,
                                        modes, resume=args.resume, save=lambda: save_ckpt(work, ckpt))
        for key, entry in judged.items():
            per.setdefault(key, {}).update(entry)  # keep modes judged by an earlier partial run
        result["backends"][bdir.name] = per
        print(f"asr {bdir.name}: {len(per)} clips judged by {args.judge}, {skipped} resumed")
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- presets command


def cmd_presets(args) -> None:
    """Apply each voice preset to the kokoro_routed wavs (files only) so the judge can score them."""
    from jarvis.io import read_wav, write_wav
    from jarvis.stages.base import AudioClip
    from jarvis.voice_presets import PRESET_NAMES, PresetProcessor

    src = Path(args.work) / "tts" / "kokoro_routed"
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    for name in PRESET_NAMES[1:]:
        dst = Path(args.work) / "tts" / f"kokoro_routed+{name}"
        dst.mkdir(parents=True, exist_ok=True)
        ms_per_s = []
        for row in meta["items"]:
            if row["error"]:
                continue
            clip = read_wav(src / f"{row['key']}.wav", target_rate=24000)
            proc = PresetProcessor(name, clip.sample_rate)
            t0 = time.perf_counter()
            out = proc.process(clip.samples)
            ms_per_s.append((time.perf_counter() - t0) * 1000 / max(clip.duration_s, 1e-9))
            write_wav(dst / f"{row['key']}.wav", AudioClip(samples=out, sample_rate=clip.sample_rate))
        m = dict(meta, backend=f"kokoro_routed+{name}", preset_ms_per_audio_s=round(statistics.fmean(ms_per_s), 2))
        (dst / "meta.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"presets {name}: {len(ms_per_s)} wavs, {m['preset_ms_per_audio_s']} ms CPU per audio second")


# ---------------------------------------------------------------- stt command

STT_MODES = {  # name -> (language: "expect"|None, candidates, prompt)
    "auto": (None, [], None),
    "auto_latin_prompt": (None, [], STT_PROMPT_LATIN),
    "cands": (None, ["hi", "en"], None),
    "cands_dev_prompt": (None, ["hi", "en"], STT_PROMPT_DEV),
    "forced": ("expect", [], None),
}


def _stt_audio(work: Path, items: list[dict]) -> dict:
    audio_dir = work / "stt_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    from jarvis.io import read_wav

    clips = {}
    for it in items:
        path = audio_dir / f"{it['key']}.wav"
        if not path.exists():
            say_to_wav(it["say"], it["text"], path, rate=16000)
        clips[it["key"]] = read_wav(path)
    return clips


def _stt_unit(sig_prefix: tuple, mode: str, it: dict, clip) -> tuple[str, str]:
    key = unit_key("stt", *sig_prefix, mode, it["key"])
    sig = unit_sig("stt", *sig_prefix, mode, it["key"], it["text"], it["group"],
                   getattr(clip, "sample_rate", 0), len(getattr(clip, "samples", [])),
                   round(float(getattr(clip, "duration_s", 0.0)), 3))
    return key, sig


def run_stt_mode(items: list[dict], clips: dict, mode: str, transcribe, ckpt: dict,
                 sig_prefix: tuple, resume: bool = False, save=None) -> tuple[list[dict], int]:
    """Transcribe every pending item in one mode; a done row comes from the checkpoint.

    `transcribe(item, clip)` returns (text, language). Failed rows are not recorded, so
    --resume retries them. Returns (rows, skipped count).
    """
    rows: list[dict] = []
    skipped = 0
    for it in items:
        clip = clips[it["key"]]
        key, sig = _stt_unit(sig_prefix, mode, it, clip)
        done = get_unit(ckpt, key, sig) if resume else None
        if done is not None and isinstance(done.get("row"), dict):
            rows.append(done["row"])
            skipped += 1
            continue
        t1 = time.perf_counter()
        try:
            text, lang_out = transcribe(it, clip)
            err = None
        except Exception as exc:  # noqa: BLE001
            text, lang_out, err = "", None, f"{type(exc).__name__}: {exc}"[:200]
        row = {"key": it["key"], "group": it["group"], "text": text, "lang": lang_out,
               "s": round(time.perf_counter() - t1, 2), "audio_s": round(clip.duration_s, 2),
               "error": err, **best_over_refs(it["refs"], text)}
        if err is None:
            put_unit(ckpt, key, sig, row=row)
            if save is not None:
                save()
        rows.append(row)
    return rows, skipped


def cmd_stt(args) -> None:
    from jarvis.stages.stt import FasterWhisperStt

    work = Path(args.work)
    items = stt_items(load_fixtures())
    clips = _stt_audio(work, items)
    (work / "stt").mkdir(parents=True, exist_ok=True)
    out_path = work / "stt" / f"{args.model}.json"
    ckpt = load_ckpt(work)
    sig_prefix = (args.model, dataset_signature())
    maya = args.model == "maya"
    if maya:
        modes = {"mixed_hindi": "Hindi", "mixed_english_for_en": "expect"}
    else:
        modes = {m: v for m, v in STT_MODES.items() if args.model == "small" or m in ("auto", "cands", "forced")}
    if args.resume and out_path.exists() and all(
            get_unit(ckpt, *_stt_unit(sig_prefix, mode, it, clips[it["key"]])) is not None
            for mode in modes for it in items):
        print(f"stt {args.model}: already complete in the checkpoint ({len(modes)} modes x {len(items)} clips), nothing to do")
        return
    rss0 = rss_mb()
    if maya:
        from jarvis.stages.maya_stt import MayaTranscribeStt

        stt = MayaTranscribeStt({"style": "mixed", "language": "Hindi", "device": "auto", "dtype": "auto"})

        def make_transcribe(spec):
            def transcribe(it, clip):
                stt.language = "English" if (spec == "expect" and it["expect"] == "en") else "Hindi"
                tr = stt.transcribe(clip)
                return tr.text, tr.language

            return transcribe
    else:
        stt = FasterWhisperStt({"model": args.model, "language": None, "beam_size": 5})

        def make_transcribe(spec):
            def transcribe(it, clip):
                lang, cands, prompt = spec
                stt.language = it["expect"] if lang == "expect" else None
                stt.language_candidates, stt.initial_prompt = tuple(cands), prompt
                tr = stt.transcribe(clip)
                return tr.text, tr.language

            return transcribe
    t0 = time.perf_counter()
    stt._load()
    load_s = time.perf_counter() - t0
    rss1 = rss_mb()
    out = {"model": args.model, "load_s": round(load_s, 2), "rss_delta_mb": round(rss1 - rss0, 1),
           "rss_after_mb": rss1, "modes": {}}
    total_skipped = 0
    for mode, spec in modes.items():
        rows, skipped = run_stt_mode(items, clips, mode, make_transcribe(spec), ckpt, sig_prefix,
                                     resume=args.resume, save=lambda: save_ckpt(work, ckpt))
        total_skipped += skipped
        out["modes"][mode] = rows
        print(f"stt {args.model} {mode}: CER {mean([r['cer'] for r in rows]):.3f} "
              f"RTF {sum(r['s'] for r in rows) / max(sum(r['audio_s'] for r in rows), 1e-9):.2f}, {skipped} resumed")
    out["resumed_rows"] = total_skipped
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- routing check (pure)


def routing_report(fixtures: list[dict]) -> dict:
    from jarvis.lang_route import RouteConfig, plan_utterance

    cfg = RouteConfig(english_voice="af_heart", hindi_voice="hf_alpha")
    off = RouteConfig(english_voice="af_heart", hindi_voice="")
    rows = []
    for it in tts_items(fixtures):
        plan = plan_utterance(it["text"], cfg)
        langs = {r.lang for r in plan}
        rows.append({
            "key": it["key"], "cat": it["cat"], "variant": it["variant"], "expect": it["expect"],
            "routed": sorted(langs), "voices": [r.voice for r in plan],
            "correct_routed": langs == {it["expect"]},
            "correct_baseline": {r.lang for r in plan_utterance(it["text"], off)} == {it["expect"]}
            and not (it["expect"] == "hi"),
            "spoken": " | ".join(r.text for r in plan),
        })
    return {"rows": rows}


# ---------------------------------------------------------------- text CER proxy (no audio)


def text_cer_report(fixtures: list[dict], configured) -> dict:
    """Text-level CER proxy for the config loanword map (J-37): no audio, no model.

    `configured` is the RouteConfig the TTS stage builds from config. The "before"
    run is the same config with the map emptied. The hypothesis is the text handed
    to the Hindi G2P, the reference the all-Devanagari one from the fixture; this
    measures how much Latin is left, not what a listener hears (the judge's
    round-trip CER in `report` is the audio proxy).
    """
    from dataclasses import replace

    from jarvis.lang_route import plan_utterance

    before = replace(configured, hindi_overrides={})
    rows = []
    for s in fixtures:
        if s["cat"] != "loanword":
            continue
        dev = next((r for r in s["refs"] if not re.search(r"[A-Za-z]", r)), None)
        if dev is None:
            continue
        spoken_before = " ".join(r.text for r in plan_utterance(s["text"], before))
        spoken_after = " ".join(r.text for r in plan_utterance(s["text"], configured))
        rows.append({
            "id": s["id"],
            "before": round(cer(dev, spoken_before), 4),
            "after": round(cer(dev, spoken_after), 4),
            "latin_before": len(re.findall(r"[A-Za-z]+", spoken_before)),
            "latin_after": len(re.findall(r"[A-Za-z]+", spoken_after)),
        })
    return {
        "rows": rows,
        "mean_before": mean([r["before"] for r in rows]),
        "mean_after": mean([r["after"] for r in rows]),
        "latin_before": sum(r["latin_before"] for r in rows),
        "latin_after": sum(r["latin_after"] for r in rows),
    }


def cmd_textcer(args) -> None:
    from jarvis.config import JarvisConfig
    from jarvis.stages.tts import KokoroTts

    cfg = JarvisConfig.load(args.config, user_config=False)  # never the real ~/.jarvis
    tts = KokoroTts(cfg.raw["tts"]["kokoro"])
    if tts.routing is None:
        raise SystemExit("tts.kokoro.routing is off; turn it on to measure the loanword map")
    data = text_cer_report(load_fixtures(), tts.routing)
    print("text CER proxy (no audio, no model): text handed to the Hindi G2P vs the Devanagari reference")
    print(f"loanword sentences: {len(data['rows'])}")
    print(f"map OFF (before): mean CER {data['mean_before'] or 0.0:.4f}, Latin words left {data['latin_before']}")
    print(f"map ON  (after):  mean CER {data['mean_after'] or 0.0:.4f}, Latin words left {data['latin_after']}")
    print("| id | before | after |")
    for row in data["rows"]:
        print(f"| {row['id']} | {row['before']:.4f} | {row['after']:.4f} |")


# ---------------------------------------------------------------- report


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _cat_scores(per: dict, items: dict, mode: str, variant: str | None = None) -> dict:
    by_cat: dict[str, list] = {}
    for key, entry in per.items():
        it = items[key]
        if variant and it["variant"] != variant:
            continue
        by_cat.setdefault(it["cat"], []).append(entry[mode])
    return by_cat


def _rescore(asr: dict, items: dict) -> dict:
    """Recompute CER/WER from the stored transcripts with the current fixture refs (clamped at 1.0)."""
    for per in asr["backends"].values():
        for key, entry in per.items():
            for mode in [m for m in ("forced", "auto") if m in entry]:
                entry[mode].update(best_over_refs(items[key]["refs"], entry[mode]["text"]))
    return asr


def build_report(work: Path, judge: str, fixtures: list[dict]) -> tuple[str, dict]:
    items = {i["key"]: i for i in tts_items(fixtures)}
    asr = _rescore(_load_json(work / f"asr_{judge}.json") or {"backends": {}}, items)
    stt_refs = {i["key"]: i["refs"] for i in stt_items(fixtures)}
    # Four-voice runs are judged forced-only on the Hindi categories: keep them out of the main tables.
    voices_asr = {b: asr["backends"].pop(b) for b in HINDI_VOICE_BACKENDS if b in asr["backends"]}
    voices_asr["kokoro_routed"] = asr["backends"].get("kokoro_routed", {})
    data: dict = {"judge": judge, "tts": {}, "stt": {}, "routing": routing_report(fixtures)}
    md: list[str] = []
    md.append(f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `scripts/voice_eval_hindi.py` "
              f"(judge: faster-whisper `{judge}` int8, beam 5). CER = character error rate (lower is better; a sentence is capped at 1.0), "
              "mean over sentences; each sentence is scored against its best acceptable reference.\n")
    md.append("### TTS round trip (synthesize, transcribe back, CER)\n")
    md.append("Judge language: **forced** = the expected language of the sentence; **auto** = Whisper detects. "
              "Rows are TTS backends, columns are fixture categories (format A = the text as written).\n")
    for mode in ("forced", "auto"):
        md.append(f"\n**CER, judge {mode}**\n")
        md.append("| TTS backend | " + " | ".join(CATS) + " | all 40 | all (+loanword) | WER all 40 |")
        md.append("|---|" + "---|" * (len(CATS) + 3))
        for backend, per in asr["backends"].items():
            if "+" in backend:
                continue
            by_cat = _cat_scores(per, items, mode, "A")
            cells, allc, allw, allc57 = [], [], [], []
            for cat in CATS:
                rows = by_cat.get(cat, [])
                cells.append(f"{mean([r['cer'] for r in rows]):.3f}" if rows else "-")
                allc57 += [r["cer"] for r in rows]
                if cat in BASE_CATS:
                    allc += [r["cer"] for r in rows]
                    allw += [r["wer"] for r in rows]
            md.append(f"| {backend} | " + " | ".join(cells) + f" | {mean(allc):.3f} | {mean(allc57):.3f} | {mean(allw):.3f} |")
            data["tts"].setdefault(backend, {})[f"cer_{mode}_all57"] = mean(allc57)
            data["tts"].setdefault(backend, {})[f"cer_{mode}_all"] = mean(allc)
            data["tts"][backend][f"wer_{mode}_all"] = mean(allw)
            data["tts"][backend][f"cer_{mode}_by_cat"] = {
                c: mean([r["cer"] for r in by_cat.get(c, [])]) for c in CATS}
    pres = {b: per for b, per in asr["backends"].items() if b.startswith("kokoro_routed+")}
    if pres:
        md.append("\n### Voice presets: does the DSP chain hurt Hindi intelligibility? (judge forced, Hindi-side categories)\n")
        md.append("Preset applied to the same `kokoro_routed` wavs (files only). `delta` = preset CER minus `none` CER; "
                  "tolerance 0.03. A preset over tolerance on Hindi is `preset_english_only`.\n")
        md.append("| preset | hi CER | hinglish_roman CER | mixed CER | Hindi-side mean | delta vs none | ms CPU per audio s | verdict |")
        md.append("|---|---|---|---|---|---|---|---|")
        base = asr["backends"].get("kokoro_routed", {})
        hindi_cats = ("hi", "hinglish_roman", "mixed")

        def side(per):
            by = {c: [e["forced"]["cer"] for k, e in per.items() if k in items and items[k]["cat"] == c
                      and "forced" in e and items[k]["variant"] == "A"] for c in hindi_cats}
            return by, mean([v for c in hindi_cats for v in by[c]])
        by0, m0 = side(base)
        md.append(f"| none | " + " | ".join(f"{mean(by0[c]):.3f}" for c in hindi_cats) + f" | {m0:.3f} | 0 | 0 | reference |")
        data["presets"] = {"none": {"hindi_cer": m0}}
        for b, per in sorted(pres.items()):
            by, m = side(per)
            if m is None:
                continue
            meta = _load_json(work / "tts" / b / "meta.json") or {}
            delta = m - m0
            verdict = "ok for Hindi" if delta <= 0.03 else "english_only"
            md.append(f"| {b.split('+', 1)[1]} | " + " | ".join(f"{mean(by[c]):.3f}" for c in hindi_cats) +
                      f" | {m:.3f} | {delta:+.3f} | {meta.get('preset_ms_per_audio_s', '-')} | {verdict} |")
            data["presets"][b.split("+", 1)[1]] = {"hindi_cer": m, "delta": round(delta, 4), "verdict": verdict,
                                                   "ms_per_audio_s": meta.get("preset_ms_per_audio_s")}
    md.append("\n### Reply format: romanized Hinglish (A) vs Devanagari Hindi + Latin English (B)\n")
    md.append("Same 8 sentences in both forms (category `hinglish_roman`), judge forced to Hindi, CER vs the best of both references.\n")
    md.append("| TTS backend | A romanized CER | B Devanagari+Latin CER | A WER | B WER |")
    md.append("|---|---|---|---|---|")
    for backend, per in asr["backends"].items():
        if "+" in backend:
            continue
        a = [e["forced"] for k, e in per.items() if items[k]["cat"] == "hinglish_roman" and items[k]["variant"] == "A"]
        b = [e["forced"] for k, e in per.items() if items[k]["cat"] == "hinglish_roman" and items[k]["variant"] == "B"]
        if a and b:
            md.append(f"| {backend} | {mean([r['cer'] for r in a]):.3f} | {mean([r['cer'] for r in b]):.3f} | "
                      f"{mean([r['wer'] for r in a]):.3f} | {mean([r['wer'] for r in b]):.3f} |")
            data["tts"][backend]["format_A_cer"] = mean([r["cer"] for r in a])
            data["tts"][backend]["format_B_cer"] = mean([r["cer"] for r in b])
    md.append("\n### TTS cost: load time, memory, speed\n")
    md.append("| TTS backend | load s | RSS added MB | synth s per audio s (RTF) | first sentence s (median) | loanword sentence s (median) |")
    md.append("|---|---|---|---|---|---|")
    for bdir in sorted((work / "tts").glob("*")):
        meta = _load_json(bdir / "meta.json")
        if not meta or "+" in bdir.name:
            continue
        ok = [r for r in meta["items"] if not r["error"]]
        rtf = sum(r["synth_s"] for r in ok) / max(sum(r["audio_s"] for r in ok), 1e-9)
        med = statistics.median([r["synth_s"] for r in ok]) if ok else 0
        lw = [r["synth_s"] for r in ok if r["key"].startswith("loanword-")]
        lw_med = statistics.median(lw) if lw else 0
        md.append(f"| {meta['backend']} | {meta['load_s']} | {meta['rss_delta_mb']} | {rtf:.2f} | {med:.2f} | {lw_med:.2f} |")
        data["tts"].setdefault(meta["backend"], {}).update(
            {"load_s": meta["load_s"], "rss_delta_mb": meta["rss_delta_mb"], "rtf": round(rtf, 3),
             "median_sentence_s": round(med, 2), "loanword_median_s": round(lw_med, 2), "errors": len(meta["items"]) - len(ok)})
    md.append("\n### Language routing correctness (which voice each sentence got)\n")
    rr = data["routing"]["rows"]
    md.append("`baseline` = today's hi_en setup (every sentence on `af_heart`); `routed` = `tts.kokoro.routing.enabled`. "
              "A Hindi sentence on the English voice counts as wrong (the English G2P cannot read Devanagari).\n")
    md.append("| category | sentences | baseline correct | routed correct |")
    md.append("|---|---|---|---|")
    for cat in CATS:
        sel = [r for r in rr if r["cat"] == cat]
        md.append(f"| {cat} | {len(sel)} | {sum(r['correct_baseline'] for r in sel)} | {sum(r['correct_routed'] for r in sel)} |")
    md.append(f"| **all** | {len(rr)} | {sum(r['correct_baseline'] for r in rr)} | {sum(r['correct_routed'] for r in rr)} |")
    data["routing"]["summary"] = {"n": len(rr), "baseline": sum(r["correct_baseline"] for r in rr),
                                  "routed": sum(r["correct_routed"] for r in rr)}
    md.append("\nWhat the normaliser/transliterator hands to the synthesizer (numbers, dates, names, romanized Hindi):\n")
    md.append("| id | source | spoken text sent to Kokoro | voice |")
    md.append("|---|---|---|---|")
    for it in tts_items(fixtures):
        if it["cat"] in ("numnames", "hinglish_roman"):
            r = next(x for x in rr if x["key"] == it["key"])
            md.append(f"| {it['key']} | {it['text']} | {r['spoken']} | {', '.join(sorted(set(r['voices'])))} |")
    vb = [b for b in ("kokoro_routed", *HINDI_VOICE_BACKENDS) if b in voices_asr]
    if len(vb) > 1:
        md.append("\n### Four Hindi voices (sentence routing, judge forced; Hindi-side sentences)\n")
        md.append("| Hindi voice | hi | hinglish_roman | mixed | loanword | Hindi-side mean | RTF | median sentence s |")
        md.append("|---|---|---|---|---|---|---|---|")
        hc = ("hi", "hinglish_roman", "mixed", "loanword")
        for b in vb:
            by = _cat_scores({k: e for k, e in voices_asr[b].items() if "forced" in e}, items, "forced", "A")
            if not all(by.get(c) for c in hc):
                continue
            cells = [mean([r["cer"] for r in by[c]]) for c in hc]
            allv = [r["cer"] for c in hc for r in by[c]]
            meta = _load_json(work / "tts" / b / "meta.json") or {}
            ok = [r for r in meta.get("items", []) if not r["error"]]
            rtf = sum(r["synth_s"] for r in ok) / max(sum(r["audio_s"] for r in ok), 1e-9)
            med = statistics.median([r["synth_s"] for r in ok]) if ok else 0
            voice = "hf_alpha" if b == "kokoro_routed" else b.removeprefix("kokoro_routed_")
            md.append(f"| {voice} | " + " | ".join(f"{c:.3f}" for c in cells) + f" | {mean(allv):.3f} | {rtf:.2f} | {med:.2f} |")
            data.setdefault("hindi_voices", {})[voice] = {"hindi_side_cer": mean(allv), "rtf": round(rtf, 3)}
    md.append("\n### Run-level plan for the loanword sentences (voice per script run)\n")
    md.append("| id | runs (voice: text) |")
    md.append("|---|---|")
    from jarvis.lang_route import RouteConfig, plan_utterance
    rl = RouteConfig(english_voice="af_heart", hindi_voice="hf_alpha", run_level=True)
    for it in tts_items(fixtures):
        if it["cat"] == "loanword":
            md.append(f"| {it['key']} | " + " / ".join(f"{r.voice}: {r.text}" for r in plan_utterance(it["text"], rl)) + " |")
    md.append("\n### STT on synthetic `say` speech\n")
    md.append("Audio: macOS `say` (Lekha hi_IN for Hindi and Devanagari+English, Rishi en_IN reading romanized Hinglish, "
              "Samantha en_US for English). **Synthetic speech: real human accuracy is UNVERIFIED.** "
              "CER is the best of the acceptable references (romanized and Devanagari).\n")
    stt_groups = ("hi", "hinglish_roman", "hinglish_dev", "mixed", "en")
    md.append("| model | mode | " + " | ".join(stt_groups) + " | all | RTF | load s | RSS added MB |")
    md.append("|---|---|" + "---|" * (len(stt_groups) + 4))
    for path in sorted((work / "stt").glob("*.json")):
        res = _load_json(path)
        for mode, rows in res["modes"].items():
            for r in rows:
                r.update(best_over_refs(stt_refs[r["key"]], r["text"]))
            cells = []
            for g in stt_groups:
                sel = [r["cer"] for r in rows if r["group"] == g]
                cells.append(f"{mean(sel):.3f}" if sel else "-")
            rtf = sum(r["s"] for r in rows) / max(sum(r["audio_s"] for r in rows), 1e-9)
            md.append(f"| {res['model']} | {mode} | " + " | ".join(cells) +
                      f" | {mean([r['cer'] for r in rows]):.3f} | {rtf:.2f} | {res['load_s']} | {res['rss_delta_mb']} |")
            data["stt"].setdefault(res["model"], {})[mode] = {
                "cer_all": mean([r["cer"] for r in rows]), "rtf": round(rtf, 3),
                "by_group": {g: mean([r["cer"] for r in rows if r["group"] == g]) for g in stt_groups}}
    return "\n".join(md) + "\n", data


def cmd_report(args) -> None:
    work = Path(args.work)
    body, data = build_report(work, args.judge, load_fixtures())
    report = Path(args.report)
    block = f"{DATA_BEGIN}\n## Measured data (generated)\n\n{body}{DATA_END}"
    if report.exists() and DATA_BEGIN in report.read_text(encoding="utf-8"):
        text = report.read_text(encoding="utf-8")
        head, rest = text.split(DATA_BEGIN, 1)
        tail = rest.split(DATA_END, 1)[1] if DATA_END in rest else ""
        new = head + block + tail
    else:
        new = f"# AI-Jarvis Hindi + English voice eval (row 2366, 2026-12-16)\n\n{block}\n"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(new, encoding="utf-8")
    report.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"report: {report}")


def all_steps(judge: str, report: str | None = None) -> list[tuple[str, str, str | None, str | None]]:
    """The `all` plan: every TTS backend, the ASR judge, every STT model, the report."""
    steps: list[tuple[str, str, str | None, str | None]] = [("tts", b, None, None) for b in TTS_BACKENDS]
    steps.append(("asr", judge, judge, None))
    steps += [("stt", m, None, None) for m in (*STT_SIZES, "maya")]
    steps.append(("report", judge, judge, report))
    return steps


def run_all_steps(steps: list[tuple], ckpt: dict, dataset_sig: str, runner, resume: bool = False,
                  save=None, artifacts: dict | None = None) -> list[tuple[str, str, str]]:
    """Run or skip each `all` step; only a zero exit is recorded, so --resume retries failures.

    `runner(cmd, name, judge, extra)` returns the child exit code. A completed step is
    skipped only when its output artifact still exists (when `artifacts` is given).
    """
    results: list[tuple[str, str, str]] = []
    for cmd, name, judge, extra in steps:
        key = unit_key("run", cmd, name)
        sig = unit_sig("run", cmd, name, judge, extra, dataset_sig)
        artifact = artifacts.get((cmd, name)) if artifacts else None
        if resume and get_unit(ckpt, key, sig) is not None and (artifact is None or Path(artifact).exists()):
            results.append((cmd, name, "skipped"))
            print(f"all: skip {cmd} {name} (done in the checkpoint)")
            continue
        rc = runner(cmd, name, judge, extra)
        if rc == 0:
            put_unit(ckpt, key, sig, cmd=cmd, name=name)
            if save is not None:
                save()
            results.append((cmd, name, "done"))
        else:
            results.append((cmd, name, f"failed rc={rc}"))
            print(f"all: {cmd} {name} exited {rc}; not recorded, so --resume retries it")
    return results


def cmd_all(args) -> None:
    py = sys.executable
    work = Path(args.work)
    base = [py, str(Path(__file__)), "--work", args.work]
    if args.resume or args.fresh:
        base.append("--resume")  # children resume inside a step; `all` skips whole steps
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    ckpt = load_ckpt(work)
    steps = all_steps(args.judge, args.report)
    artifacts = {("tts", b): work / "tts" / b / "meta.json" for b in TTS_BACKENDS}
    artifacts[("asr", args.judge)] = work / f"asr_{args.judge}.json"
    artifacts.update({("stt", m): work / "stt" / f"{m}.json" for m in (*STT_SIZES, "maya")})
    artifacts[("report", args.judge)] = Path(args.report)

    def runner(cmd, name, judge, extra):
        if cmd == "tts":
            argv = ["tts", "--backend", name]
        elif cmd == "asr":
            argv = ["asr", "--judge", judge]
        elif cmd == "stt":
            argv = ["stt", "--model", name]
        else:
            argv = ["report", "--judge", judge, "--report", extra]
        return subprocess.run(base + argv, check=False, env=env).returncode

    results = run_all_steps(steps, ckpt, dataset_signature(), runner, resume=args.resume,
                            save=lambda: save_ckpt(work, ckpt), artifacts=artifacts)
    skipped = sum(r[2] == "skipped" for r in results)
    failed = [r for r in results if r[2].startswith("failed")]
    print(f"all: {len(results) - len(failed)}/{len(results)} steps ok ({skipped} skipped); {len(failed)} failed")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", default=str(DEFAULT_WORK))
    p.add_argument("--config", default=str(REPO / "config" / "jarvis.yaml"),
                   help="base config for `textcer` (loaded with user_config=False)")
    p.add_argument("--resume", action="store_true", help="skip work recorded in <work>/checkpoint.json")
    p.add_argument("--fresh", action="store_true", help="delete <work>/checkpoint.json before running")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name):
        s = sub.add_parser(name)
        # Repeat the shared flags on the subcommand (SUPPRESS: an absent flag keeps the
        # value parsed before the subcommand), so both `--resume tts ...` and
        # `tts --resume` work.
        s.add_argument("--work", default=argparse.SUPPRESS)
        s.add_argument("--resume", action="store_true", default=argparse.SUPPRESS)
        s.add_argument("--fresh", action="store_true", default=argparse.SUPPRESS)
        return s

    s = add("tts"); s.add_argument("--backend", required=True, choices=TTS_BACKENDS); s.set_defaults(fn=cmd_tts)
    s = add("asr"); s.add_argument("--judge", default="small")
    s.add_argument("--backends"); s.add_argument("--cats"); s.add_argument("--modes"); s.set_defaults(fn=cmd_asr)
    s = add("presets"); s.set_defaults(fn=cmd_presets)
    s = add("stt"); s.add_argument("--model", required=True, choices=(*STT_SIZES, "maya")); s.set_defaults(fn=cmd_stt)
    s = add("textcer"); s.set_defaults(fn=cmd_textcer)
    s = add("report"); s.add_argument("--judge", default="small")
    s.add_argument("--report", default=str(DEFAULT_REPORT)); s.set_defaults(fn=cmd_report)
    s = add("all"); s.add_argument("--judge", default="small")
    s.add_argument("--report", default=str(DEFAULT_REPORT)); s.set_defaults(fn=cmd_all)
    return p


def prepare_run(args) -> None:
    """Honour --fresh before any command runs; --fresh and --resume contradict each other."""
    if args.fresh and args.resume:
        raise SystemExit("--fresh and --resume are mutually exclusive")
    if args.fresh:
        ckpt_path(args.work).unlink(missing_ok=True)


def main(argv=None) -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args = build_parser().parse_args(argv)
    prepare_run(args)
    args.fn(args)


if __name__ == "__main__":
    main()
