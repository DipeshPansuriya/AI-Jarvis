"""LLM-stage benchmark against the live server, as Jarvis uses it.

Sends N real voice-path prompts (system prompt + short user question)
through the repo's own OpenAiCompatibleLlm / OllamaNativeLlm clients and
reports median and worst (ADR row 2106 pitfall: "report median and worst
of five"). Server-side latency metrics (ttft, wall, tok/s) come from the
response when the server provides them (Splash does).

Usage:
  .venv/bin/python scripts/bench_llm.py --profile splash [--n 5]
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

from jarvis.config import JarvisConfig  # noqa: E402
from jarvis.stages.base import ChatMessage  # noqa: E402
from jarvis.stages.llm import LlmError, OllamaNativeLlm, OpenAiCompatibleLlm  # noqa: E402

# Real voice-path prompts: short, what a user actually says to Jarvis.
PROMPTS = [
    "What time is it?",
    "Give me one tip to stay focused while working.",
    "Say hello in one short sentence.",
    "What can you do as a voice assistant?",
    "Tell me a one-line fun fact.",
]


def build_client(profile: dict):
    if profile["stage"] == "openai_compatible":
        return OpenAiCompatibleLlm(profile)
    if profile["stage"] == "ollama_native":
        return OllamaNativeLlm(profile)
    raise SystemExit(f"unsupported llm stage: {profile['stage']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "config" / "jarvis.yaml"))
    ap.add_argument("--profile", default=None)
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()

    cfg = JarvisConfig.load(args.config)
    profile = cfg.llm_profile(args.profile)
    client = build_client(profile)
    system = profile.get("system_prompt", "")

    print(f"benchmark profile={profile['_name']} stage={profile['stage']} "
          f"model={profile['model']} n={args.n}")
    rows = []
    for i in range(args.n):
        prompt = PROMPTS[i % len(PROMPTS)]
        messages = []
        if system:
            messages.append(ChatMessage(role="system", content=system))
        messages.append(ChatMessage(role="user", content=prompt))
        t0 = time.perf_counter()
        try:
            reply = client.complete(messages)
        except LlmError as e:
            print(f"  request {i+1}: FAILED ({e})")
            rows.append({"i": i + 1, "prompt": prompt, "ok": False, "error": str(e)})
            continue
        wall_ms = (time.perf_counter() - t0) * 1000
        row = {"i": i + 1, "prompt": prompt, "ok": True,
               "client_wall_ms": round(wall_ms, 1),
               "reply_chars": len(reply.text)}
        rows.append(row)
        print(f"  request {i+1}: client_wall={wall_ms:8.1f} ms  reply={reply.text[:60]!r}")

    ok = [r for r in rows if r["ok"]]
    summary = {"profile": profile["_name"], "model": profile["model"],
               "date": str(date.today()), "n": args.n, "ok": len(ok), "runs": rows}
    if ok:
        walls: list[float] = sorted(float(r["client_wall_ms"]) for r in ok)
        summary["client_wall_ms_median"] = round(statistics.median(walls), 1)
        summary["client_wall_ms_worst"] = round(walls[-1], 1)
        print(f"\nclient wall ms: median={summary['client_wall_ms_median']} "
              f"worst={summary['client_wall_ms_worst']} (n={len(ok)}/{args.n})")

    out_dir = REPO / "out"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"bench-llm-{profile['_name']}-{date.today()}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"saved: {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())