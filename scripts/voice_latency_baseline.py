"""Voice latency baseline: before (buffered, 1.2 s gate) vs after (sentence stream, VAD endpoint).

    .venv/bin/python scripts/voice_latency_baseline.py [--runs 3] [--profile splash]
        [--wav tests/fixtures/hey_jarvis_cmd.wav] [--json out.json] [--skip-live]

What is measured (row 2350, Lane B):
  endpoint   real Silero VAD on the wav followed by silence: seconds from the
             last speech sample to the turn-end decision (old fixed gate: 1.2 s).
  stage      vad / stt / llm / tts seconds from the real pipeline (tools on, as shipped).
  first sound  seconds from the start of the turn to the first audible chunk:
             BEFORE = whole reply synthesized first (no sink, old afplay path),
             AFTER  = first sentence handed to the player (chunk sink).
  felt delay DERIVED, not live-measured: endpoint + first sound (no mic/speaker involved).

The STT text is replaced by a fixed prompt so the reply is always 2-3 sentences
(real STT time on the wav is still measured and reported). No audio is played.
Needs the LLM server of the active profile (Splash :8000 or Ollama :11434);
--skip-live prints the endpoint numbers only. Nothing is written except --json.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

LEGACY_SILENCE_S = 1.2  # desktop_qt.VOICE_SILENCE_STOP_S before this change
PROMPT = "Explain in exactly three short sentences what a voice assistant does."
_STAGE = re.compile(r"stage (\w[\w+]*) ([0-9.]+)s")


def summarize(values: list[float]) -> dict:
    """median / min / max / n of a list (empty -> Nones)."""
    if not values:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {
        "median": round(statistics.median(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
        "n": len(values),
    }


def parse_stage_lines(lines: list[str]) -> dict[str, float]:
    """`pipeline: stage llm 1.23s (turn 2.0s)` lines -> {"llm": 1.23}."""
    out: dict[str, float] = {}
    for line in lines:
        m = _STAGE.search(line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def measure_endpoint(samples, sample_rate: int, silence_s: float = 0.6, prob_fn=None,
                     trailing_s: float = 3.0) -> dict:
    """Feed speech + silence through the Endpointer; delay = decision time - speech end."""
    import numpy as np

    from jarvis.mic import Endpointer

    speech = np.asarray(samples, dtype=np.float32)
    tail = np.full(int(sample_rate * trailing_s), 0.0005, dtype=np.float32)
    ep = Endpointer(sample_rate, silence_s=silence_s, prob_fn=prob_fn)
    audio = np.concatenate([speech, tail])
    # The fixture may end with its own quiet: find the last frame the VAD calls speech.
    last_speech = 0.0
    probe = Endpointer(sample_rate, prob_fn=prob_fn)
    fs = probe.frame_samples
    for i in range(0, len(speech) - fs + 1, fs):
        if probe._prob_fn(speech[i:i + fs]) >= probe.threshold:
            last_speech = (i + fs) / sample_rate
    if hasattr(probe._prob_fn, "reset"):
        probe._prob_fn.reset()
    decided_at = None
    for i in range(0, len(audio), fs):
        if ep.feed(audio[i:i + fs]):
            decided_at = ep.elapsed_s
            break
    return {
        "reason": ep.reason,
        "speech_end_s": round(last_speech, 3),
        "decided_at_s": None if decided_at is None else round(decided_at, 3),
        "delay_s": None if decided_at is None else round(decided_at - last_speech, 3),
    }


def _live_runs(cfg, wav: Path, runs: int, profile: str | None) -> dict:
    import copy

    from jarvis.config import JarvisConfig
    from jarvis.io import read_wav
    from jarvis.pipeline import VoicePipeline
    from jarvis.stages.base import Transcript

    raw = copy.deepcopy(cfg.raw)
    raw["llm"]["system_prompt"] = "You are Jarvis, a concise voice assistant."
    cfg2 = JarvisConfig.from_dict(raw)
    lines: list[str] = []
    pipe = VoicePipeline.from_config(cfg2, llm_profile=profile, logger=lines.append,
                                     turn_deadline_s=120.0)
    clip = read_wav(wav, target_rate=16000)
    real_stt = pipe.stt
    stt_times: list[float] = []

    class FixedPromptStt:
        """Real STT runs (timed); the transcript is replaced for a stable reply length."""

        def transcribe(self, c):
            t0 = time.perf_counter()
            real = real_stt.transcribe(c)
            stt_times.append(time.perf_counter() - t0)
            return Transcript(text=PROMPT, language=real.language, duration_s=real.duration_s)

        def __getattr__(self, name):
            return getattr(real_stt, name)

    pipe.stt = FixedPromptStt()
    import tempfile

    out = Path(tempfile.mkdtemp(prefix="jarvis-latency-")) / "reply.wav"
    # warm-up turn: model loads are one-time costs, not per-turn latency
    pipe._run(clip, out)
    stt_times.clear()

    before, after, saved, stages_all, tool_iters = [], [], [], [], []
    chunks_after = []
    try:
        for _ in range(runs):
            lines.clear()
            t0 = time.perf_counter()
            pipe.chunk_sink = None
            res = pipe._run(clip, out)
            before.append(time.perf_counter() - t0)  # first sound == whole turn
            stages_all.append(parse_stage_lines(lines))
            tool_iters.append(res.tool_iterations)

            lines.clear()
            marks: list[float] = []
            t0 = time.perf_counter()
            pipe.chunk_sink = lambda c, m=marks: m.append(time.perf_counter()) or True
            pipe._run(clip, out)
            total_after = time.perf_counter() - t0
            first = marks[0] - t0 if marks else float("nan")
            after.append(first)
            # same turn: how much earlier sound starts than the end of the turn.
            # The LLM time varies a lot between turns, so this paired number is
            # the fair measure of the streaming gain.
            saved.append(total_after - first)
            chunks_after.append(len(marks))
    finally:
        pipe.close()
    stage_keys = sorted({k for s in stages_all for k in s})
    return {
        "profile": pipe.llm_profile_name,
        "stt_real_s": summarize(stt_times),
        "stages_s": {k: summarize([s[k] for s in stages_all if k in s]) for k in stage_keys},
        "first_sound_before_s": summarize(before),
        "first_sound_after_s": summarize(after),
        "saved_same_turn_s": summarize(saved),
        "chunks_after": chunks_after,
        "tool_iterations": tool_iters,
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--wav", default=str(REPO / "tests" / "fixtures" / "hey_jarvis_cmd.wav"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--skip-live", action="store_true")
    args = ap.parse_args(argv[1:])

    from jarvis.config import JarvisConfig
    from jarvis.io import read_wav

    cfg = JarvisConfig.load(REPO / "config" / "jarvis.yaml")
    wav = Path(args.wav)
    clip = read_wav(wav, target_rate=16000)
    silence = float(((cfg.raw.get("voice") or {}).get("endpointing") or {}).get("silence_s", 0.6))
    result: dict = {"wav": wav.name, "wav_s": round(clip.duration_s, 2),
                    "legacy_gate_s": LEGACY_SILENCE_S}
    result["endpoint"] = measure_endpoint(clip.samples, clip.sample_rate, silence_s=silence)
    print(f"endpoint (Silero, silence {silence}s): {result['endpoint']}")
    if not args.skip_live:
        live = _live_runs(cfg, wav, args.runs, args.profile)
        result["live"] = live
        b = live["first_sound_before_s"]["median"]
        a = live["first_sound_after_s"]["median"]
        e = result["endpoint"]["delay_s"] or 0.0
        pre = sum(live["stages_s"].get(k, {}).get("median") or 0.0 for k in ("vad", "stt", "llm"))
        result["derived_felt_delay_s"] = {
            "before": round(LEGACY_SILENCE_S + b, 2),
            "after": round(e + a, 2),
            "note": "endpoint + first sound; derived, no mic or speaker in the loop",
            "pre_tts_s": round(pre, 2),
        }
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps(result, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
