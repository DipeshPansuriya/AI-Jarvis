"""One full voice turn, headless: capture -> STT -> LLM -> TTS -> wav.

    .venv/bin/python scripts/voice_turn_probe.py [seconds]

Prints the transcript, the reply, the wav path - or the full exception with
traceback, which is the point: the desktop app used to swallow it and hang on
"Thinking…". Run it in the same venv the app uses to reproduce a real turn.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from jarvis.config import JarvisConfig  # noqa: E402
from jarvis.native_common import record_clip, reply_path  # noqa: E402
from jarvis.pipeline import VoicePipeline  # noqa: E402


def main(argv: list[str]) -> int:
    seconds = float(argv[1]) if len(argv) > 1 else 5.0
    cfg = JarvisConfig.load(REPO / "config" / "jarvis.yaml")
    pipe = VoicePipeline.from_config(cfg)
    print(f"capturing {seconds:.0f}s from the default input…", flush=True)
    clip = record_clip(seconds, device=None, logger=print)
    print(f"captured {clip.duration_s:.2f}s (peak {float(abs(clip.samples).max()):.4f})")
    try:
        result = pipe.run_clip(clip, reply_path())
    except BaseException:  # noqa: BLE001 - the traceback IS the deliverable
        print("TURN FAILED:\n" + traceback.format_exc())
        return 1
    print(f"transcript: {result.transcript_text!r} (lang={result.transcript_language})")
    print(f"reply: {result.reply_text!r}")
    print(f"wav: {result.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
