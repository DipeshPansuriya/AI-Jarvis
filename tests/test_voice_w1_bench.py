"""P2-05: the W1 latency bench is local-only, config-isolated and writes benchmarks JSON.

Fake-based: no model, no audio, no network. `config/jarvis.yaml` is really loaded
(it is cheap and model-free) so `user_config=False` is proven, but everything that
would touch STT/TTS/LLM is replaced by a recorder.
"""

import importlib.util
import json
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "voice_w1_bench.py"


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("voice_w1_bench_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # stdlib only at module level; engines load lazily
    return module


def _sarvam_raw() -> dict:
    return {
        "pipeline": {"stages": {"wake": "openwakeword", "vad": "silero",
                                "stt": "sarvam", "tts": "sarvam"}},
        "voice_selection": {"provider": "sarvam",
                            "sarvam": {"enabled": True, "tts": {"model": "bulbul:v3"}}},
    }


def test_temp_home_sandboxes_config_and_hides_paid_keys(bench, monkeypatch, tmp_path):
    real_home = tmp_path / "real-home"
    real_home.mkdir()
    monkeypatch.setenv("HOME", str(real_home))
    monkeypatch.setenv("SARVAM_API_KEY", "sk-test-not-used")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-cache"))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    with bench.temp_home() as home:
        assert Path(os.environ["HOME"]) == home != real_home
        # ~ resolves inside the sandbox, so the user override cannot be read.
        assert Path("~/.jarvis/config.yaml").expanduser() == home / ".jarvis" / "config.yaml"
        assert Path(os.environ["JARVIS_USER_CONFIG"]) == home / ".jarvis" / "config.yaml"
        assert not Path(os.environ["JARVIS_ENV_FILE"]).exists()
        # Model caches stay reachable, downloads stay impossible, the key is hidden.
        assert os.environ["HF_HOME"] == str(tmp_path / "hf-cache")
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert "SARVAM_API_KEY" not in os.environ

    assert os.environ["HOME"] == str(real_home)
    assert os.environ["SARVAM_API_KEY"] == "sk-test-not-used"
    assert "HF_HUB_OFFLINE" not in os.environ


def test_local_only_pins_every_voice_stage_and_never_sarvam(bench):
    raw = _sarvam_raw()
    out = bench.local_only(raw)

    assert out["pipeline"]["stages"]["stt"] == "faster_whisper"
    assert out["pipeline"]["stages"]["tts"] == "kokoro"
    assert out["voice_selection"]["provider"] == "kokoro"
    assert out["voice_selection"]["sarvam"]["enabled"] is False
    assert not bench.sarvam_in_use(out)
    bench.assert_local(out)  # no raise

    # The caller's dict is untouched: the sanitizer returns a copy.
    assert raw["pipeline"]["stages"]["stt"] == "sarvam"
    assert raw["voice_selection"]["provider"] == "sarvam"
    assert raw["voice_selection"]["sarvam"]["enabled"] is True


def test_refuses_sarvam_and_any_non_local_llm(bench):
    with pytest.raises(RuntimeError, match="Sarvam"):
        bench.assert_local({"pipeline": {"stages": {"stt": "sarvam", "tts": "kokoro"}},
                            "voice_selection": {"provider": "kokoro"}})
    with pytest.raises(RuntimeError, match="loopback"):
        bench.assert_local_llm({"stage": "openai_compatible", "_name": "hermes",
                                "base_url": "https://inference-api.nousresearch.com/v1",
                                "model": "Hermes-4-70B"})
    with pytest.raises(RuntimeError, match="cloud model"):
        bench.assert_local_llm({"stage": "ollama_native", "_name": "ollama",
                                "base_url": "http://localhost:11434",
                                "model": "deepseek-v4.1-flash:cloud"})
    bench.assert_local_llm({"stage": "openai_compatible", "_name": "splash",
                            "base_url": "http://127.0.0.1:8000/v1",
                            "model": "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"})


def test_default_json_path_is_in_benchmarks(bench):
    path = bench.json_path("p2-05")
    assert path.parent == REPO / "benchmarks"
    assert path.name.startswith("bench-voice-w1-p2-05-")
    assert path.suffix == ".json"


def test_main_loads_isolated_config_and_writes_the_expected_json(
        bench, monkeypatch, tmp_path, capsys):
    from jarvis.config import JarvisConfig

    real_load = JarvisConfig.load
    seen = {}

    def fake_load(cls, path, user_config=True):
        seen["user_config"] = user_config
        seen["home"] = os.environ.get("HOME")
        seen["sarvam_key"] = os.environ.get("SARVAM_API_KEY")
        return real_load(path, user_config=user_config)

    monkeypatch.setattr(JarvisConfig, "load", classmethod(fake_load))
    monkeypatch.setenv("SARVAM_API_KEY", "sk-test-not-used")
    real_home = os.environ.get("HOME")

    class FakePipe:
        acks = None
        closed = False

        def close(self):
            self.closed = True

    pipes = []

    def fake_make_pipe(raw, profile, cache_dir, lines):
        pipes.append(raw)
        return FakePipe()

    monkeypatch.setattr(bench, "_make_pipe", fake_make_pipe)
    monkeypatch.setattr(bench, "measure_stt", lambda *a, **k: {
        "silence_s": 0.6, "early_trigger_s": 0.3, "overlap_window_s": 0.3, "clips": {}})
    monkeypatch.setattr(bench, "measure_trim", lambda pipe: {
        "sentences": [], "mean_edge_ms": 0.0})
    monkeypatch.setattr(bench, "_turn", lambda *a, **k: {
        "first_any_s": 0.01, "first_reply_s": 0.02, "total_s": 0.03,
        "outcome": "ok", "clips": 1, "ack_first": False})

    out = tmp_path / "bench.json"
    rc = bench.main(["voice_w1_bench.py", "--label", "unit", "--runs", "2",
                     "--json", str(out)])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["label"] == "unit"
    assert data["runs"] == 2
    assert data["config"]["user_config"] is False
    assert data["config"]["temp_home"] is True
    assert data["config"]["sarvam"] == "disabled"
    assert data["config"]["stages"] == {"stt": "faster_whisper", "tts": "kokoro"}
    assert set(data) == {"label", "runs", "config", "stt", "trim",
                         "fast_turn", "tool_turn"}
    assert data["fast_turn"]["outcomes"] == ["ok", "ok"]
    assert data["tool_turn"]["ack_first"] == [False, False]

    # Config isolation: no user override, HOME is the sandbox, no paid key.
    assert seen["user_config"] is False
    assert Path(seen["home"]).name.startswith("jarvis-w1-home-")
    assert Path(seen["home"]) != Path(real_home)
    assert seen["sarvam_key"] is None

    # The pipeline was built from the sanitized copy, not the raw config.
    assert pipes and pipes[0]["pipeline"]["stages"]["tts"] == "kokoro"
    assert pipes[0]["voice_selection"]["sarvam"]["enabled"] is False

    # stdout stays the same JSON that was written to disk.
    assert json.loads(capsys.readouterr().out) == data
