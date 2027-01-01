"""Stage cost + model-reuse benchmark (offline, real models, no LLM).

Measures the one-time model load and the steady-state cost of STT, TTS and
wake detection on this machine. The point is to prove the stages cache their
models: the first call includes the load, every later call must not.

Usage:
  .venv/bin/python benchmarks/bench_stages.py [--repeats 5]

Writes benchmarks/bench-stages-<date>.json. No network, no mic, no ~/.jarvis
writes (models come from the local caches).
"""

import argparse
import json
import statistics
import sys
import time
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from jarvis.config import JarvisConfig
from jarvis.io import read_wav
from jarvis.stages.stt import FasterWhisperStt
from jarvis.stages.tts import KokoroTts
from jarvis.stages.wake_openwakeword import OpenWakeWordWake

FIXTURES = REPO / "tests" / "fixtures"


def _stats(values):
    return {
        "n": len(values),
        "first": round(values[0], 3),
        "median": round(statistics.median(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def _timed(fn, repeats):
    values = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        values.append(time.perf_counter() - t0)
    return values


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    cfg = JarvisConfig.load(REPO / "config" / "jarvis.yaml", user_config=False).raw
    hello = read_wav(FIXTURES / "hello.wav", target_rate=16000)
    sentence = "Jarvis here. This is a latency check of the local voice pipeline."

    stt = FasterWhisperStt(cfg["stt"]["faster_whisper"])
    tts = KokoroTts(cfg["tts"]["kokoro"])
    wake_cfg = dict(cfg["wake"]["wake_word"])
    wake_cfg.setdefault("download", False)
    t0 = time.perf_counter()
    wake = OpenWakeWordWake(wake_cfg)
    wake_load = time.perf_counter() - t0

    # Model loads are timed separately for every stage so the reuse
    # numbers are clean; the repeats below are steady-state.
    t0 = time.perf_counter()
    stt._load()
    stt_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    tts._load()
    tts_load = time.perf_counter() - t0

    stt_times = _timed(lambda: stt.transcribe(hello), args.repeats)
    tts_times = _timed(lambda: tts.synthesize(sentence), args.repeats)
    # hey_jarvis_cmd.wav carries the wake phrase; score it repeatedly.
    wake_clip = read_wav(FIXTURES / "hey_jarvis_cmd.wav", target_rate=16000)
    wake_times = _timed(lambda: wake.detect_wake(wake_clip, reset=True), args.repeats)

    summary = {
        "date": str(date.today()),
        "repeats": args.repeats,
        "model_load_s": {
            "faster_whisper_small_int8": round(stt_load, 3),
            "kokoro_82m": round(tts_load, 3),
            "openwakeword_tflite": round(wake_load, 3),
        },
        "stt_transcribe_s": _stats(stt_times),
        "tts_synthesize_s": _stats(tts_times),
        "wake_detect_s": _stats(wake_times),
        "notes": (
            "Model loads are timed separately and reported in model_load_s; "
            "the repeat timings are steady-state (model already loaded). "
            "Steady-state = median of repeats."
        ),
    }
    out = REPO / "benchmarks" / f"bench-stages-{date.today()}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nsaved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())