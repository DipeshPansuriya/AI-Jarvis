"""Lane W1 (row 2384) voice-speed bench: fast path, cached acks, edge trim, STT time.

    .venv/bin/python scripts/voice_w1_bench.py --label before|after [--runs 3]
        [--json out.json] [--profile splash] [--skip-live]

Headless: no microphone, NO audio playback (a chunk sink only records the time
a clip was handed over), no network beyond the local LLM server of the profile.
The run is local-only by construction: the config is loaded with
`user_config=False` inside a throwaway HOME, every stage is forced to its local
engine (faster-whisper / Kokoro) and a raw config that still selects Sarvam is
refused. HF_HUB_OFFLINE=1 keeps model loading off the network (a missing cache
is an error, never a download). The JSON goes to `benchmarks/` by default.

What is measured
  fast_turn   a "what time is it" wav (tests/fixtures/hello.wav) through the real
              pipeline: seconds from turn start to the first clip handed to the sink.
              With `fast_path.enabled` the LLM is skipped.
  tool_turn   a turn the model answers (tools on): first clip of ANY kind, and the
              first clip of the reply itself. With `acks.enabled` the ack is first.
  stt         real faster-whisper time on the fixtures and on a looped 4-5 s clip, plus
              how much of the end-of-speech pause an early STT could cover.
  trim        leading + trailing digital silence per TTS sentence (samples to ms).
The same script runs before and after: on code without the flags the keys are ignored.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

PROMPT = "Explain in exactly three short sentences what a voice assistant does."
BENCH_DIR = REPO / "benchmarks"
LOCAL_STAGES = {"stt": "faster_whisper", "tts": "kokoro"}
_ISOLATED_VARS = ("HOME", "JARVIS_USER_CONFIG", "JARVIS_ENV_FILE", "SARVAM_API_KEY",
                  "HF_HOME", "HF_HUB_OFFLINE")
_LOOPBACK = ("127.0.0.1", "localhost", "::1")


@contextlib.contextmanager
def temp_home():
    """A throwaway HOME for the whole run; every touched variable is restored.

    `user_config=False` is the first fence against ~/.jarvis/config.yaml; this is
    the second. Anything that resolves `~` (the ack cache, memory/reminder DBs,
    egress logs) lands in the sandbox instead of the real profile. Model caches
    stay readable through HF_HOME - a bare temp HOME would hide them and invite a
    download - and HF_HUB_OFFLINE=1 makes a missing model an error, never a fetch.
    SARVAM_API_KEY is hidden for the same reason the stages are forced local.
    """
    saved = {name: os.environ.get(name) for name in _ISOLATED_VARS}
    real_home = Path(os.path.expanduser("~"))
    home = Path(tempfile.mkdtemp(prefix="jarvis-w1-home-"))
    hf_home = saved["HF_HOME"] or str(real_home / ".cache" / "huggingface")
    try:
        os.environ["HOME"] = str(home)
        os.environ["JARVIS_USER_CONFIG"] = str(home / ".jarvis" / "config.yaml")
        os.environ["JARVIS_ENV_FILE"] = str(home / ".jarvis" / "no-project.env")
        os.environ["HF_HOME"] = hf_home
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ.pop("SARVAM_API_KEY", None)
        yield home
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def local_only(raw: dict) -> dict:
    """A copy of `raw` with every voice stage pinned to its local engine.

    The bench never measures a paid API: STT is faster-whisper and TTS is Kokoro
    even when the shipped or user config selects Sarvam, and the selector block
    says kokoro with Sarvam off so nothing downstream can reinterpret it.
    """
    out = copy.deepcopy(raw)
    stages = out.setdefault("pipeline", {}).setdefault("stages", {})
    if isinstance(stages, dict):
        stages.update(LOCAL_STAGES)
    selection = out.setdefault("voice_selection", {})
    if isinstance(selection, dict):
        selection["provider"] = "kokoro"
        sarvam = selection.setdefault("sarvam", {})
        if isinstance(sarvam, dict):
            sarvam["enabled"] = False
    return out


def sarvam_in_use(raw: dict) -> bool:
    """True when any stage or the voice selector names Sarvam."""
    stages = (raw.get("pipeline") or {}).get("stages") or {}
    if isinstance(stages, dict) and any(str(v).lower().startswith("sarvam") for v in stages.values()):
        return True
    provider = (raw.get("voice_selection") or {}).get("provider")
    return str(provider or "").lower() == "sarvam"


def assert_local(raw: dict) -> None:
    """Refuse to run a config that could reach Sarvam (paid network)."""
    if sarvam_in_use(raw):
        raise RuntimeError(
            "refusing to run: the config still selects Sarvam, and this bench is local-only"
        )
    stages = (raw.get("pipeline") or {}).get("stages") or {}
    for stage, expected in LOCAL_STAGES.items():
        if (stages or {}).get(stage) != expected:
            raise RuntimeError(
                f"refusing to run: pipeline.stages.{stage} is {stages.get(stage)!r}, "
                f"expected the local engine {expected!r}"
            )


def assert_local_llm(profile: dict) -> None:
    """The live turns may only talk to a loopback LLM with a non-cloud model."""
    base_url = str(profile.get("base_url") or "")
    host = urlsplit(base_url).hostname
    if host not in _LOOPBACK:
        raise RuntimeError(
            f"refusing to run: LLM profile {profile.get('_name')!r} points at "
            f"{base_url!r}, which is not loopback"
        )
    model = str(profile.get("model") or "")
    if model.lower().endswith(":cloud"):
        raise RuntimeError(
            f"refusing to run: LLM profile {profile.get('_name')!r} uses cloud model "
            f"{model!r}; pick a local model"
        )


def json_path(label: str, explicit: str | None = None) -> Path:
    """`--json` wins; otherwise benchmarks/bench-voice-w1-<label>-<date>.json."""
    if explicit:
        return Path(explicit)
    slug = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in label).strip("-") or "run"
    return BENCH_DIR / f"bench-voice-w1-{slug}-{time.strftime('%Y-%m-%d')}.json"


def summarize(values: list[float]) -> dict:
    if not values:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {"median": round(statistics.median(values), 3), "min": round(min(values), 3),
            "max": round(max(values), 3), "n": len(values)}


def edge_silence_ms(samples, sample_rate: int, floor: float = 0.004) -> tuple[float, float]:
    """(leading ms, trailing ms) of samples whose magnitude stays under `floor`."""
    import numpy as np

    loud = np.flatnonzero(np.abs(np.asarray(samples)) > floor)
    if loud.size == 0:
        return 0.0, 0.0
    lead = loud[0] * 1000.0 / sample_rate
    tail = (len(samples) - 1 - loud[-1]) * 1000.0 / sample_rate
    return round(float(lead), 1), round(float(tail), 1)


def _make_pipe(cfg_raw: dict, profile, cache_dir: Path, lines: list[str]):
    from jarvis.config import JarvisConfig
    from jarvis.pipeline import VoicePipeline

    raw = copy.deepcopy(cfg_raw)
    raw["llm"]["system_prompt"] = "You are Jarvis, a concise voice assistant."
    acks = raw.setdefault("acks", {})
    acks["dir"] = str(cache_dir)
    return VoicePipeline.from_config(JarvisConfig.from_dict(raw), llm_profile=profile,
                                     logger=lines.append, turn_deadline_s=120.0)


def _turn(pipe, wav: Path, out: Path, replace_text: str | None):
    from jarvis.io import read_wav
    from jarvis.stages.base import Transcript

    clip = read_wav(wav, target_rate=16000)
    real_stt = pipe.stt

    class Fixed:
        def transcribe(self, c):
            real = real_stt.transcribe(c)
            return Transcript(text=replace_text, language=real.language, duration_s=real.duration_s)

        def __getattr__(self, name):
            return getattr(real_stt, name)

    if replace_text is not None:
        pipe.stt = Fixed()
    marks: list[tuple[float, str]] = []
    t0 = time.perf_counter()
    pipe.chunk_sink = lambda c: marks.append((time.perf_counter() - t0, getattr(c, "source", ""))) or True
    outcome = "ok"
    try:
        pipe._run(clip, out)
    except Exception as exc:  # noqa: BLE001 - a stop/echo outcome is data here
        outcome = type(exc).__name__
    finally:
        pipe.stt = real_stt
    total = time.perf_counter() - t0
    any_s = marks[0][0] if marks else None
    reply = [m for m in marks if m[1] != "ack"]
    return {"first_any_s": any_s, "first_reply_s": reply[0][0] if reply else None,
            "total_s": total, "outcome": outcome, "clips": len(marks),
            "ack_first": bool(marks) and marks[0][1] == "ack"}


def measure_trim(pipe) -> dict:
    sentences = ["Okay, I will do that now.", "It is half past five.", "Hello there."]
    rows = []
    synth = getattr(pipe, "_synth", None) or pipe.tts.synthesize  # after row 2384: the pipeline's trimming path
    for s in sentences:
        clip = synth(s)
        rows.append({"text": s, "lead_ms": edge_silence_ms(clip.samples, clip.sample_rate)[0],
                     "tail_ms": edge_silence_ms(clip.samples, clip.sample_rate)[1],
                     "ms": round(len(clip.samples) * 1000 / clip.sample_rate, 1)})
    return {"sentences": rows,
            "mean_edge_ms": round(statistics.mean(r["lead_ms"] + r["tail_ms"] for r in rows), 1)}


def measure_stt(pipe, wavs: list[Path], runs: int, silence_s: float, trigger_s: float) -> dict:
    import numpy as np

    from jarvis.io import read_wav
    from jarvis.stages.base import AudioClip

    pipe.stt.warmup() if hasattr(pipe.stt, "warmup") else None
    out = {}
    for wav in wavs:
        clip = read_wav(wav, target_rate=16000)
        variants = {wav.name: clip}
        loop = np.concatenate([clip.samples, np.zeros(8000, np.float32), clip.samples])
        variants[wav.name + " x2"] = AudioClip(samples=loop, sample_rate=16000, source="loop")
        for name, c in variants.items():
            times = []
            for _ in range(runs):
                t0 = time.perf_counter()
                pipe.stt.transcribe(c)
                times.append(time.perf_counter() - t0)
            window = max(0.0, silence_s - trigger_s)
            gain = [min(t, window) for t in times]
            out[name] = {"audio_s": round(c.duration_s, 2), "stt_s": summarize(times),
                         "early_stt_gain_s": summarize(gain)}
    return {"silence_s": silence_s, "early_trigger_s": trigger_s,
            "overlap_window_s": round(max(0.0, silence_s - trigger_s), 3), "clips": out}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", default="run")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--json", default=None,
                    help="output path (default: benchmarks/bench-voice-w1-<label>-<date>.json)")
    ap.add_argument("--skip-live", action="store_true", help="skip the LLM turns (STT and trim only)")
    args = ap.parse_args(argv[1:])

    with temp_home():  # before importing jarvis: ~-resolved paths and the key must be sandboxed
        from jarvis.config import JarvisConfig

        # user_config=False: ~/.jarvis/config.yaml (or JARVIS_USER_CONFIG) may select
        # Sarvam (paid network); the bench is local only.
        cfg = JarvisConfig.load(REPO / "config" / "jarvis.yaml", user_config=False)
        raw = local_only(cfg.raw)
        assert_local(raw)
        profile = cfg.llm_profile(args.profile)
        if not args.skip_live:
            assert_local_llm(profile)
        voice = raw.get("voice") or {}
        silence = float((voice.get("endpointing") or {}).get("silence_s", 0.6))
        cache_dir = Path(tempfile.mkdtemp(prefix="jarvis-w1-cache-"))
        lines: list[str] = []
        pipe = _make_pipe(raw, args.profile, cache_dir, lines)
        out_wav = Path(tempfile.mkdtemp(prefix="jarvis-w1-")) / "reply.wav"
        result: dict = {
            "label": args.label,
            "runs": args.runs,
            "config": {
                "source": "config/jarvis.yaml",
                "user_config": False,
                "temp_home": True,
                "sarvam": "disabled",
                "stages": {stage: raw["pipeline"]["stages"][stage] for stage in LOCAL_STAGES},
                "llm_profile": profile["_name"],
            },
        }
        try:
            fx = REPO / "tests" / "fixtures"
            result["stt"] = measure_stt(pipe, [fx / "hello.wav", fx / "hey_jarvis_cmd.wav"],
                                        args.runs, silence, trigger_s=0.3)
            result["trim"] = measure_trim(pipe)
            if not args.skip_live:
                _turn(pipe, fx / "hello.wav", out_wav, None)  # warm-up: model loads are one-time
                acks = getattr(pipe, "acks", None)
                if acks is not None:  # the lazy ack render is background work; wait for it so the turns below see the clips
                    acks.warm_async()
                    acks.join(180)
                fast = [_turn(pipe, fx / "hello.wav", out_wav, None) for _ in range(args.runs)]
                tool = [_turn(pipe, fx / "hey_jarvis_cmd.wav", out_wav, PROMPT) for _ in range(args.runs)]
                result["fast_turn"] = {
                    "first_any_s": summarize([r["first_any_s"] for r in fast if r["first_any_s"] is not None]),
                    "total_s": summarize([r["total_s"] for r in fast]),
                    "outcomes": [r["outcome"] for r in fast]}
                result["tool_turn"] = {
                    "first_any_s": summarize([r["first_any_s"] for r in tool if r["first_any_s"] is not None]),
                    "first_reply_s": summarize([r["first_reply_s"] for r in tool if r["first_reply_s"] is not None]),
                    "total_s": summarize([r["total_s"] for r in tool]),
                    "ack_first": [r["ack_first"] for r in tool]}
        finally:
            pipe.close()
        text = json.dumps(result, indent=2)
        print(text)
        out = json_path(args.label, args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
