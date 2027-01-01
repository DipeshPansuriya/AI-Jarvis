"""Streaming TTS (GAP-1) benchmark: first-audio latency vs full clip.

Runs the repo's own pipeline twice per iteration against the live server:
  stream    - tools disabled: plain-chat path, LLM token stream + sentence
              incremental TTS (first audio before the reply finishes)
  buffered  - tools enabled: tool-loop path, complete() + one synthesize
              (the pre-GAP-1 behavior for comparison)

Reports median/worst of time-to-first-audio (stream mode) and of total
wall time (both modes), including the frame count of the written wav.

Usage:
  .venv/bin/python scripts/bench_stream_tts.py [--n 3]

Server: Splash on :8000 if up, else Ollama on :11434 (row 2138 note:
measured against ollama on 2026-12-13 because the Splash server was down).
"""

import argparse
import json
import statistics
import sys
import tempfile
import time
import urllib.request
import wave
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from jarvis.config import JarvisConfig  # noqa: E402

HELLO_WAV = REPO / "tests" / "fixtures" / "hello.wav"


def _server_up() -> str | None:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2):
            return "splash"
    except Exception:
        pass
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2):
            return "ollama"
    except Exception:
        return None


def make_cfg(llm_profile: str, tools_enabled: bool) -> JarvisConfig:
    import copy

    raw = copy.deepcopy(JarvisConfig.load(REPO / "config" / "jarvis.yaml").raw)
    tmp = Path(tempfile.mkdtemp(prefix="jarvis-bench-"))
    raw["memory"] = {"enabled": False, "dir": str(tmp / "memory"),
                     "db_path": str(tmp / "memory.db"), "index_paths": []}
    raw["tools"] = {
        "enabled": tools_enabled,
        "max_iterations": 5,
        "sandbox_dir": str(tmp / "sandbox"),
        "reminders_db": str(tmp / "reminders.db"),
        "reminder_poll_interval_s": 0,
    }
    raw["images"] = {"backend": "ollama_cli", "experimental": True,
                     "output_dir": str(tmp / "images"),
                     "ollama_cli": {"binary": "ollama", "model": "x/z-image-turbo"},
                     "comfyui": {"enabled": False}}
    raw["llm"]["active_profile"] = llm_profile
    # Push-to-talk capture: the fixture wav has no wake phrase, and a file
    # input never speaks one. Without this the run fails at the wake gate
    # (measured: wake word not detected in tests/fixtures/hello.wav).
    raw["wake"]["mode"] = "push_to_talk"
    raw["pipeline"]["stages"]["wake"] = "push_to_talk"
    raw["wake"]["wake_word"]["enabled"] = False
    return JarvisConfig.from_dict(raw)


def run_once(llm_profile: str, tools_enabled: bool) -> dict:
    from jarvis.pipeline import VoicePipeline

    pipe = VoicePipeline.from_config(make_cfg(llm_profile, tools_enabled))
    assert (pipe.tool_registry is None) == (not tools_enabled)
    with tempfile.TemporaryDirectory(prefix="jarvis-bench-out-") as td:
        out = Path(td) / "reply.wav"
        t0 = time.perf_counter()
        result = pipe.run_file(HELLO_WAV, out)
        wall = time.perf_counter() - t0
        with wave.open(str(out), "rb") as w:
            frames = w.getnframes()
            rate = w.getframerate()
        return {
            "ok": True,
            "first_audio_s": None if result.first_audio_s is None
            else round(result.first_audio_s, 3),
            "wall_s": round(wall, 3),
            "reply_chars": len(result.reply_text),
            "wav_seconds": round(frames / rate, 3),
            "reply_preview": result.reply_text[:80],
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()

    server = _server_up()
    if server is None:
        print("no live LLM server on :8000 (Splash) or :11434 (Ollama)", file=sys.stderr)
        return 2
    llm_profile = "splash" if server == "splash" else "ollama"
    print(f"benchmark server={llm_profile} (auto-detected) n={args.n}")

    rows = []
    for mode, tools in (("stream", False), ("buffered", True)):
        for i in range(args.n):
            try:
                row: dict = run_once(llm_profile, tools)
            except Exception as e:  # noqa: BLE001 - report, don't hide
                row = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            row["mode"] = mode
            row["i"] = i + 1
            rows.append(row)
            print(f"  {mode} run {i+1}: {row}")

    def stats(mode: str, key: str):
        vals = sorted(
            float(r[key]) for r in rows
            if r.get("ok") and r.get("mode") == mode and r.get(key) is not None
        )
        if not vals:
            return None
        return {"median": round(statistics.median(vals), 3),
                "worst": round(vals[-1], 3), "n": len(vals)}

    summary = {
        "server": llm_profile,
        "date": str(date.today()),
        "n_per_mode": args.n,
        "stream_first_audio_s": stats("stream", "first_audio_s"),
        "stream_wall_s": stats("stream", "wall_s"),
        "buffered_first_audio_s": stats("buffered", "first_audio_s"),
        "buffered_wall_s": stats("buffered", "wall_s"),
        "runs": rows,
    }
    out_dir = REPO / "benchmarks"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"bench-stream-{llm_profile}-{date.today()}.json"
    out.write_text(json.dumps(summary, indent=2))
    print("stream first_audio_s:", summary["stream_first_audio_s"])
    print("stream wall_s:", summary["stream_wall_s"])
    print("buffered first_audio_s:", summary["buffered_first_audio_s"])
    print("buffered wall_s:", summary["buffered_wall_s"])
    print(f"saved: {out}")
    return 0 if all(r.get("ok") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())