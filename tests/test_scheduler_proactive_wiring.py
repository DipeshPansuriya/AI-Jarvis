"""Row 2363 H1 wiring for H2 (row 2364): every Scheduler construction receives the proactive engine.

cli_platform (_build_scheduler, _run_one, schedule daemon) and webui (_ui_scheduler). Inert while
proactive.enabled is false. No network, no audio.
"""

import argparse
import copy

import pytest
import yaml

from jarvis import cli_platform, proactive, scheduler
from jarvis.config import JarvisConfig
from jarvis.webui import JarvisApp

from conftest import CONFIG_PATH


@pytest.fixture
def seen(monkeypatch):
    """Spy on Scheduler: real behaviour, records the proactive= it was built with."""
    built = []
    real = scheduler.Scheduler

    class Spy(real):
        def __init__(self, *a, **kw):
            built.append(kw.get("proactive", "MISSING"))
            super().__init__(*a, **kw)

    monkeypatch.setattr(scheduler, "Scheduler", Spy)
    return built


def _config(tmp_path, monkeypatch, enabled):
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "none.yaml"))
    raw = copy.deepcopy(JarvisConfig.load(CONFIG_PATH, user_config=False).raw)
    raw["schedules"] = {
        "enabled": True,
        "db_path": str(tmp_path / "s.db"),
        "outbox_dir": str(tmp_path / "out"),
        "jobs": [{"name": "j1", "schedule": "every 5 minutes", "runner": "digest", "channels": ["console"], "prompt": "digest"}],
    }
    raw["proactive"] = {"enabled": enabled, "state_path": str(tmp_path / "pro.json")}
    path = tmp_path / "jarvis.yaml"
    path.write_text(yaml.safe_dump(raw))
    return str(path)


def _args(path, **kw):
    return argparse.Namespace(config=path, db=None, once=True, interval=60, job_id="j1", **kw)


@pytest.mark.parametrize("enabled", [False, True])
def test_build_scheduler_passes_proactive(tmp_path, monkeypatch, seen, enabled):
    path = _config(tmp_path, monkeypatch, enabled)
    sched, _store, _cfg = cli_platform._build_scheduler(_args(path))
    assert len(seen) == 1
    if enabled:
        assert isinstance(sched.proactive, proactive.ProactiveEngine) and seen[0] is sched.proactive
    else:
        assert seen[0] is None and sched.proactive is None  # inert: exactly the old behaviour


@pytest.mark.parametrize("enabled", [False, True])
def test_run_one_passes_proactive(tmp_path, monkeypatch, seen, enabled):
    path = _config(tmp_path, monkeypatch, enabled)
    store = scheduler.ScheduleStore(str(tmp_path / "s.db"))
    cli_platform._run_one(_args(path), store)
    assert len(seen) == 1 and (seen[0] is not None) is enabled


@pytest.mark.parametrize("enabled", [False, True])
def test_daemon_passes_proactive(tmp_path, monkeypatch, seen, enabled):
    path = _config(tmp_path, monkeypatch, enabled)
    cli_platform._cmd_schedule_daemon(_args(path))
    assert len(seen) == 1 and (seen[0] is not None) is enabled


@pytest.mark.parametrize("enabled", [False, True])
def test_webui_scheduler_passes_proactive(tmp_path, monkeypatch, seen, enabled):
    path = _config(tmp_path, monkeypatch, enabled)
    app = JarvisApp(path)
    sched = app._ui_scheduler(app.cfg())
    assert len(seen) == 1 and (seen[0] is not None) is enabled
    assert (sched.proactive is not None) is enabled
