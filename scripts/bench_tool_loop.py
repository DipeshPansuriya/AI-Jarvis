"""Tool-loop latency benchmark on the voice path (ADR criterion 9).

Measures the FULL agent loop the way Jarvis runs it: system prompt +
user request -> LLM call with tools schema -> (tool execution) -> final
LLM call -> text. Reports median and worst of N runs (row 2106 pitfall
rule: "report median and worst of five").

Two workloads:
  plain   - no tools schema (phase 1 baseline, one LLM call)
  tool    - remember_fact tool schema + one tool round trip

Memory/tool writes go to a temp dir; the benchmark never touches
~/.jarvis. Results land in benchmarks/bench-tool-loop-<date>.json.

Usage:
  .venv/bin/python scripts/bench_tool_loop.py [--profile splash] [--n 5]
"""

import argparse
import json
import statistics
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from jarvis.config import JarvisConfig  # noqa: E402
from jarvis.memory import build_memory_service  # noqa: E402
from jarvis.stages import build_llm  # noqa: E402
from jarvis.stages.base import ChatMessage  # noqa: E402
from jarvis.tools import ToolRegistry, build_memory_tools, run_tool_loop  # noqa: E402

SYSTEM = (
    "You are Jarvis, a concise voice assistant. When the user asks you to "
    "remember something, you MUST call the remember_fact tool."
)

TOOL_PROMPTS = [
    "Remember that my car is parked in bay 4.",
    "Remember that the wifi password is on the fridge note.",
    "Remember that my sister's birthday is in March.",
    "Remember that the garden gate code changed.",
    "Remember that I prefer window seats on planes.",
]
PLAIN_PROMPTS = [
    "Give me one tip to stay focused while working.",
    "Say hello in one short sentence.",
    "What can you do as a voice assistant?",
    "Tell me a one-line fun fact.",
    "Give me a one-line motivation for today.",
]


def time_workload(llm, registry, prompts, max_iterations=5):
    walls = []
    iterations_used = []
    for prompt in prompts:
        messages = [
            ChatMessage(role="system", content=SYSTEM),
            ChatMessage(role="user", content=prompt),
        ]
        t0 = time.perf_counter()
        reply, iters = run_tool_loop(llm, registry, messages, max_iterations=max_iterations)
        walls.append((time.perf_counter() - t0) * 1000.0)
        iterations_used.append(iters)
        if not reply.text.strip():
            raise SystemExit(f"empty reply for prompt: {prompt!r}")
    return walls, iterations_used


def summarize(walls):
    return {
        "median_ms": round(statistics.median(walls), 1),
        "worst_ms": round(max(walls), 1),
        "runs_ms": [round(w, 1) for w in walls],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "config" / "jarvis.yaml"))
    ap.add_argument("--profile", default=None)
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()

    cfg = JarvisConfig.load(args.config)
    profile = cfg.llm_profile(args.profile)
    llm = build_llm(profile)

    with tempfile.TemporaryDirectory(prefix="jarvis-bench-") as tmp:
        raw = json.loads(json.dumps(cfg.raw))
        raw["memory"] = {
            "enabled": True,
            "dir": str(Path(tmp) / "memory"),
            "db_path": str(Path(tmp) / "memory.db"),
            "index_paths": [],
        }
        memory = build_memory_service(JarvisConfig.from_dict(raw).memory_cfg())
        registry = ToolRegistry()
        for spec in build_memory_tools(memory):
            registry.register(spec)

        prompts = (TOOL_PROMPTS + PLAIN_PROMPTS)[: max(args.n, 1)]
        tool_walls, tool_iters = time_workload(llm, registry, prompts[: args.n])
        plain_walls, _ = time_workload(
            llm, ToolRegistry(), prompts[: args.n]
        )  # empty registry -> no tools schema

    results = {
        "date": str(date.today()),
        "profile": profile["_name"],
        "model": profile["model"],
        "n": args.n,
        "tool_loop": {**summarize(tool_walls), "iterations_per_run": tool_iters},
        "plain_chat": summarize(plain_walls),
    }
    out_dir = REPO / "benchmarks"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"bench-tool-loop-{profile['_name']}-{date.today()}.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())