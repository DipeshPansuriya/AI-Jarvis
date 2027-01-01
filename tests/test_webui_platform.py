"""Web dashboard Platform panel: skills, presets, schedules (run/cancel/install).

Loopback server on an ephemeral port with a temp config (no user config, no
network, no LLM): the scheduled job uses the read-only digest runner.
"""

import copy
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml

from jarvis.config import JarvisConfig
from jarvis.webui import create_server

REPO = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO / "config" / "jarvis.yaml"


def write_skill(root: Path, name: str, description: str, body: str) -> None:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n{body}\n")


@pytest.fixture()
def base(tmp_path, monkeypatch):
    # Ignore the developer's ~/.jarvis/config.yaml so this test is hermetic.
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "user.yaml"))

    cfg = JarvisConfig.load(CONFIG_PATH, user_config=False)
    raw = copy.deepcopy(cfg.raw)
    skills_dir = tmp_path / "skills"
    write_skill(skills_dir, "hello", "Say hello", "Hello body.")
    # A skill nobody vouched for starts disabled (row 2394); this folder is a bundled one, so it is trusted whole.
    raw["skills"] = {"enabled": True, "dir": str(skills_dir), "extra_dirs": [], "trusted_dirs": [str(skills_dir)]}
    raw["schedules"] = {
        "enabled": True,
        "db_path": str(tmp_path / "sched.db"),
        "jobs": [
            {
                "name": "ui-job",
                "schedule": "every 5 minutes",
                "runner": "digest",
                "channels": ["console", "file"],
                "prompt": "digest",
            }
        ],
    }
    config_path = tmp_path / "jarvis.yaml"
    config_path.write_text(yaml.safe_dump(raw))

    server = create_server("127.0.0.1", 0, config_path)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        yield base
    finally:
        server.shutdown()
        server.server_close()


def session_token(base: str) -> str:
    import re

    html = urllib.request.urlopen(base + "/", timeout=10).read().decode()
    return re.search(r'<meta name="jarvis-token" content="([^"]+)">', html).group(1)


def call(base: str, path: str, payload: dict | None = None, timeout: float = 20.0):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
        headers["X-Jarvis-Token"] = session_token(base)
    request = urllib.request.Request(
        base + path, data=data, headers=headers, method="POST" if payload is not None else "GET"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_platform_skills_list_and_instructions(base):
    status, body = call(base, "/api/platform/skills")
    assert status == 200 and body["ok"] is True
    data = body["data"]
    assert data["count"] == 1
    assert data["skills"][0]["name"] == "hello"
    assert data["skills"][0]["description"] == "Say hello"

    status, body = call(base, "/api/platform/skills/hello")
    assert status == 200 and body["ok"] is True
    assert "Hello body." in body["data"]["instructions"]
    assert body["data"]["root"].endswith("skills/hello")

    # Unknown skill is a clean 404 JSON error, not a crash.
    status, body = call(base, "/api/platform/skills/nope")
    assert status == 404 and body["ok"] is False and "unknown skill" in body["error"]


def test_platform_skills_untracked_folder_is_not_listed_until_trusted(tmp_path, monkeypatch):
    """Row 2405: the panel follows the same rule as the runtime catalog (no state entry + not in trusted_dirs = off)."""
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "user.yaml"))
    raw = copy.deepcopy(JarvisConfig.load(CONFIG_PATH, user_config=False).raw)
    skills_dir = tmp_path / "skills"
    write_skill(skills_dir, "hello", "Say hello", "Hello body.")
    raw["skills"] = {"enabled": True, "dir": str(skills_dir), "extra_dirs": []}
    config_path = tmp_path / "jarvis.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    server = create_server("127.0.0.1", 0, config_path)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        status, body = call(f"http://127.0.0.1:{server.server_port}", "/api/platform/skills")
        assert status == 200 and body["data"]["count"] == 0
    finally:
        server.shutdown()
        server.server_close()


def test_platform_presets_lists_all_seven(base):
    status, body = call(base, "/api/platform/presets")
    assert status == 200
    presets = body["data"]["presets"]
    assert [item["name"] for item in presets] == [
        "morning-digest-mac",
        "deep-research",
        "code-assistant",
        "scheduled-monitor",
        "chat-simple",
        "personal",
        "shared",
    ]
    digest = next(item for item in presets if item["name"] == "morning-digest-mac")
    assert set(digest["channels"]) >= {"email", "calendar", "health", "news"}
    assert "morning-digest" in digest["jobs"]


def test_platform_schedules_run_cancel_enable(base):
    status, body = call(base, "/api/platform/schedules")
    assert status == 200
    jobs = body["data"]["jobs"]
    assert len(jobs) == 1
    job = jobs[0]
    assert job["id"] == "ui-job" and job["enabled"] is True and job["run_count"] == 0

    status, body = call(base, "/api/platform/schedules/ui-job/run", {})
    assert status == 200 and body["ok"] is True
    assert body["data"]["status"] == "ok"
    assert body["data"]["job"]["run_count"] == 1
    assert body["data"]["job"]["last_status"] == "ok"

    # The run is in the persistent history and the job is still due next time.
    status, body = call(base, "/api/platform/schedules")
    assert body["data"]["jobs"][0]["run_count"] == 1
    assert body["data"]["jobs"][0]["last_run_at"]

    status, body = call(base, "/api/platform/schedules/ui-job/cancel", {})
    assert status == 200 and body["data"]["job"]["enabled"] is False
    assert body["data"]["job"]["last_status"] == "cancelled"

    status, body = call(base, "/api/platform/schedules/ui-job/enable", {})
    assert status == 200 and body["data"]["job"]["enabled"] is True


def test_platform_install_preset_refuses_then_force(base, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "config" / "presets" / "installed.yaml"
    status, body = call(base, "/api/platform/presets/chat-simple/install", {"path": str(target)})
    assert status == 200 and body["ok"] is True
    assert target.is_file() and "chat-simple" in target.read_text()

    status, body = call(base, "/api/platform/presets/chat-simple/install", {"path": str(target)})
    assert status == 409 and body["ok"] is False and "already exists" in body["error"]

    status, body = call(base, "/api/platform/presets/chat-simple/install", {"path": str(target), "force": True})
    assert status == 200 and body["ok"] is True

    # Unknown preset is a clean 409, not a traceback.
    status, body = call(base, "/api/platform/presets/nope/install", {"path": str(tmp_path / "config" / "presets" / "x.yaml")})
    assert status == 409 and body["ok"] is False and "unknown preset" in body["error"]


def test_platform_unknown_job_and_write_are_clean(base):
    status, body = call(base, "/api/platform/schedules/missing/run", {})
    assert status == 404 and body["ok"] is False and "unknown job" in body["error"]

    status, body = call(base, "/api/platform/schedules/ui-job/nuke", {})
    assert status == 405 and "no write endpoint" in body["error"]

    request = urllib.request.Request(
        base + "/api/platform/presets/chat-simple/install",
        data=b"not json",
        headers={"Content-Type": "application/json", "X-Jarvis-Token": session_token(base)},
        method="POST",
    )
    try:
        urllib.request.urlopen(request, timeout=10)
        assert False, "expected a 400"
    except urllib.error.HTTPError as exc:
        assert exc.code == 400


def test_index_has_platform_panel_and_tabs(base):
    raw = urllib.request.urlopen(base + "/", timeout=10).read().decode()
    assert 'data-panel="platform"' in raw
    assert 'id="panel-platform"' in raw
    assert 'data-tab="skills"' in raw and 'data-tab="presets"' in raw and 'data-tab="schedules"' in raw