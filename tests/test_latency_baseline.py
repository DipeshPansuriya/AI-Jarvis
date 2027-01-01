"""The baseline script's pure helpers (no model, no server)."""

import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "voice_latency_baseline.py"
spec = importlib.util.spec_from_file_location("voice_latency_baseline", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_summarize_and_empty():
    s = mod.summarize([3.0, 1.0, 2.0])
    assert s == {"median": 2.0, "min": 1.0, "max": 3.0, "n": 3}
    assert mod.summarize([])["median"] is None


def test_parse_stage_lines():
    lines = ["pipeline: stage vad 0.02s (turn 0.02s)", "pipeline: stage llm+tts 1.50s (turn 1.6s)",
             "pipeline: total 2s"]
    assert mod.parse_stage_lines(lines) == {"vad": 0.02, "llm+tts": 1.5}


def test_endpoint_delay_is_about_the_configured_silence():
    speech = np.full(16000, 0.5, dtype=np.float32)
    out = mod.measure_endpoint(speech, 16000, silence_s=0.6,
                               prob_fn=lambda f: 1.0 if float(np.max(np.abs(f))) > 0.1 else 0.0)
    assert out["reason"] == "silence"
    assert 0.55 <= out["delay_s"] <= 0.7
