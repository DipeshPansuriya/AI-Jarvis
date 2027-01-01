"""The platform CLI commands survive in `cli.main` (QA BUG-06 regression).

Merge e67d602 dropped the skills/presets/init/schedule/eval wiring from cli.py;
these tests fail if any of the five commands stops being registered.
"""

import json

import pytest

from jarvis import cli


@pytest.fixture(autouse=True)
def _hermetic_home(monkeypatch, tmp_path):
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "no-such-config.yaml"))
    monkeypatch.setenv("JARVIS_SKILLS_DIR", str(tmp_path / "skills"))


@pytest.mark.parametrize("cmd", ["skills", "presets", "init", "schedule", "eval"])
def test_every_platform_command_is_registered(cmd, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([cmd, "--help"])
    assert exc.value.code == 0
    assert cmd in capsys.readouterr().out


def test_presets_list_json_has_the_shipped_presets(capsys):
    assert cli.main(["presets", "list", "--json"]) == 0
    names = {row["name"] for row in json.loads(capsys.readouterr().out)}
    assert {"morning-digest-mac", "deep-research"} <= names


def test_skills_list_on_empty_root_is_friendly(capsys):
    assert cli.main(["skills", "list"]) == 0
    assert "No skills in" in capsys.readouterr().out


def test_init_writes_a_preset_config(tmp_path, capsys):
    out = tmp_path / "preset.yaml"
    assert cli.main(["init", "--preset", "morning-digest-mac", "--out", str(out)]) == 0
    assert out.exists()
    assert cli.main(["init", "--preset", "nope", "--out", str(tmp_path / "x.yaml")]) == 1
    assert capsys.readouterr().err.startswith("error:")


def test_schedule_add_list_cancel_roundtrip(tmp_path, capsys):
    db = str(tmp_path / "s.db")
    assert cli.main(["schedule", "add", "--name", "tick", "--schedule", "every 5 minutes",
                     "--prompt", "say hi", "--db", db]) == 0
    capsys.readouterr()
    assert cli.main(["schedule", "list", "--db", db, "--json"]) == 0
    jobs = json.loads(capsys.readouterr().out)
    assert [j["id"] for j in jobs] == ["tick"] and jobs[0]["enabled"] is True
    assert cli.main(["schedule", "cancel", "tick", "--db", db]) == 0
    assert cli.main(["schedule", "cancel", "ghost", "--db", db]) == 1
    assert "unknown job" in capsys.readouterr().err
