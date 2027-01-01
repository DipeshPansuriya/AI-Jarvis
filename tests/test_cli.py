"""CLI error handling (QA BUG-2, major): every failure path must print a
clean one-line "error: ..." message and exit 1, never a raw traceback.

Covers the two manifestations QA found:
  1. a stage error escaping the handler (LLM server down -> LlmError);
  2. a malformed / missing input wav (wave.Error / FileNotFoundError).

Hermetic: no server needed. The dead-port case runs the real local
pipeline (VAD + STT models load locally) and fails at the LLM call only;
memory + tools are disabled in the temp config so nothing touches
~/.jarvis and no reminder poll thread starts.
"""

import copy

import pytest
import yaml

from jarvis import cli

DEAD_PORT = "http://127.0.0.1:9"


@pytest.fixture(autouse=True)
def _hermetic_user_config(monkeypatch, tmp_path):
    """Never merge the developer's ~/.jarvis/config.yaml into `cli.main` (QA BUG-05).

    `cli.main(["run", "--config", ...])` loads with user_config=True; point the
    override at a file that does not exist so these tests see shipped defaults only.
    """
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "no-user-config.yaml"))


def _quiet_config(cfg, tmp_path) -> str:
    """Temp config copy: memory + tools off, every LLM profile pointed at
    a dead port. Written as YAML for `jarvis run --config`."""
    raw = copy.deepcopy(cfg.raw)
    raw["memory"] = {"enabled": False}
    raw["tools"] = {"enabled": False}
    for profile in raw["llm"]["profiles"].values():
        profile["base_url"] = DEAD_PORT
    p = tmp_path / "quiet-config.yaml"
    p.write_text(yaml.safe_dump(raw))
    return str(p)


def _run(cfg_path, input_wav, tmp_path) -> int:
    return cli.main([
        "run", "--config", cfg_path, "--mode", "file",
        "--input", str(input_wav), "--output", str(tmp_path / "out.wav"),
    ])


def test_dead_port_llm_prints_clean_error_not_traceback(cfg, hello_wav, tmp_path, capsys):
    rc = _run(_quiet_config(cfg, tmp_path), hello_wav, tmp_path)
    err = capsys.readouterr().err
    assert rc == 1
    assert err.startswith("error:")
    assert "Traceback" not in err


def test_malformed_wav_prints_clean_error_not_traceback(cfg, tmp_path, capsys):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"this is not a RIFF wav file at all")
    rc = _run(_quiet_config(cfg, tmp_path), bad, tmp_path)
    err = capsys.readouterr().err
    assert rc == 1
    assert err.startswith("error:")
    assert "Traceback" not in err


def test_empty_wav_prints_clean_error_not_traceback(cfg, tmp_path, capsys):
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    rc = _run(_quiet_config(cfg, tmp_path), empty, tmp_path)
    err = capsys.readouterr().err
    assert rc == 1
    assert err.startswith("error:")
    assert "Traceback" not in err


def test_missing_input_wav_prints_clean_error_not_traceback(cfg, tmp_path, capsys):
    rc = _run(_quiet_config(cfg, tmp_path), tmp_path / "nope.wav", tmp_path)
    err = capsys.readouterr().err
    assert rc == 1
    assert err.startswith("error:")
    assert "Traceback" not in err