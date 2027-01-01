"""Row 3003 part 2b: dashboard deletes clean every copy, and the dashboard shows only checked data (M3, L3)."""

import http.server
import os
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
import yaml

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QMessageBox  # noqa: E402

from jarvis import hud_providers, learning, mic  # noqa: E402
from jarvis.dashboard_data import DashboardData  # noqa: E402
from jarvis.fact_extractor import FactStore  # noqa: E402
from jarvis.memory import Fts5MemoryBackend, MemoryFiles, MemoryService  # noqa: E402
from jarvis.ui.hud_memory import FactsCard  # noqa: E402
from jarvis.ui import hud_workspace  # noqa: E402
from jarvis.ui.learned_panel import LearnedPanel  # noqa: E402
from jarvis.ui.memory_store import UNLINKED  # noqa: E402
from test_desktop_qt import qapp  # noqa: E402,F401


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "no-user-config.yaml"))
    monkeypatch.setattr(mic, "list_input_devices", lambda: [])
    monkeypatch.setattr(DashboardData, "calendar", lambda self, **kw: {"enabled": False, "note": "off"})
    monkeypatch.setattr(DashboardData, "overview", lambda self: {})


def _memory(tmp_path):
    memory = MemoryService(MemoryFiles(tmp_path / "mem"), Fts5MemoryBackend(tmp_path / "memory.db"),
                           facts_db=tmp_path / "facts.db")
    return memory, learning.LearningService(FactStore(tmp_path / "facts.db"), memory)


# -- 1: the dashboard delete ------------------------------------------------


class _Store:
    def __init__(self, cfg):
        self.cfg = cfg

    def merged(self):
        return {"memory": self.cfg}


class _Window:
    def __init__(self, cfg):
        self.store = _Store(cfg)


def test_dashboard_delete_uses_the_same_path_as_the_memory_page(qapp, tmp_path, monkeypatch):
    memory, service = _memory(tmp_path)
    service.ingest("User plays chess", user_text="I play chess", mode="auto")
    deleted = []
    real = learning.LearningService.delete
    monkeypatch.setattr(learning.LearningService, "delete",
                        lambda self, i: (deleted.append(i), real(self, i))[1])
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    window = _Window({"enabled": True, "dir": str(tmp_path / "mem"), "db_path": str(tmp_path / "memory.db"),
                      "facts_db": str(tmp_path / "facts.db")})
    card = FactsCard(None, memory_db_path=tmp_path / "memory.db")
    card.window_ref = window
    card.refresh()
    card.list.setCurrentRow(0)
    fact_id = card.selected_fact()["id"]
    card.window_ref = window
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    card.delete_selected()
    assert deleted == [fact_id]
    assert card.list.count() == 0
    assert "plays chess" not in (tmp_path / "mem" / "MEMORY.md").read_text()


def test_dashboard_delete_shows_the_unlinked_note(qapp, tmp_path, monkeypatch):
    memory, service = _memory(tmp_path)
    service.ingest("User plays chess", user_text="I play chess", mode="auto")
    monkeypatch.setattr(MemoryService, "forget_fact_chats", lambda self, text, sources: False)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    card = FactsCard(None, memory_db_path=tmp_path / "memory.db")
    card.refresh()
    card.list.setCurrentRow(0)
    card.delete_selected()
    assert card.note_label.text() == UNLINKED and not card.note_label.isHidden()


# -- 2: the learned panel -----------------------------------------------------


@pytest.mark.parametrize("linked", [True, False])
def test_learned_panel_says_when_the_chat_line_was_not_found(qapp, tmp_path, monkeypatch, linked):
    memory, service = _memory(tmp_path)
    service.ingest("User plays chess", user_text="I play chess", mode="auto")
    monkeypatch.setattr(MemoryService, "forget_fact_chats", lambda self, text, sources: linked)
    panel = LearnedPanel(lambda: service)
    panel.list.setCurrentRow(0)
    panel.delete()
    assert panel.list.count() == 0
    assert panel.status.text() == ("" if linked else UNLINKED)


# -- 3: only checked data ------------------------------------------------------


class _Models(http.server.BaseHTTPRequestHandler):
    seen: list = []

    def do_GET(self):  # noqa: N802
        type(self).seen.append((self.command, self.path))
        body = b'{"data": [{"id": "m1"}]}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture()
def server():
    _Models.seen = []
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Models)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()
    srv.server_close()


DEAD = "http://127.0.0.1:1/v1"
REMOTE = "https://cloud.example.invalid/v1"


def _config(tmp_path, base_url, model="m1", fallback_url=None, fallback_model="m1"):
    raw = yaml.safe_load(hud_providers._config_path(None).read_text())
    profile = {"stage": "openai_compatible", "base_url": base_url, "model": model}
    other = {"stage": "openai_compatible", "base_url": fallback_url or base_url, "model": fallback_model}
    raw["llm"].update(active_profile="main", fallback_profile="other", profiles={"main": profile, "other": other})
    raw["memory"] = {"enabled": True, "dir": str(tmp_path / "mem"), "db_path": str(tmp_path / "memory.db"),
                     "facts_db": str(tmp_path / "facts.db"), "conversations_db": str(tmp_path / "c.db")}
    path = tmp_path / "jarvis.yaml"
    path.write_text(yaml.safe_dump(raw))
    return str(path)


def _check(checks, ident):
    return next(c for c in checks if c["id"] == ident)


def test_local_model_is_ok_only_when_the_server_answers(tmp_path, server):
    up = _check(hud_providers.health_checks(config_path=_config(tmp_path, server)), "core")
    assert up["ok"] is True
    assert _Models.seen == [("GET", "/v1/models")]  # a listing only: no text is sent
    down = _check(hud_providers.health_checks(config_path=_config(tmp_path, DEAD)), "core")
    assert down["ok"] is False


@pytest.mark.parametrize("url,model", [(REMOTE, "m1"), (None, "m1:cloud")])
def test_a_cloud_profile_is_said_and_never_green(tmp_path, server, url, model):
    core = _check(hud_providers.health_checks(config_path=_config(tmp_path, url or server, model)), "core")
    assert core["ok"] is not True
    assert "cloud" in core["detail"].lower()


def test_an_unreadable_config_is_not_checked(tmp_path):
    core = _check(hud_providers.health_checks(config_path=str(tmp_path / "missing.yaml")), "core")
    assert core["ok"] is None and core["detail"] == "Not checked"


@pytest.mark.parametrize("main,fallback,fallback_model,expected", [
    (DEAD, DEAD, "m1", "local only"),
    (REMOTE, DEAD, "m1", "cloud"),
    (DEAD, REMOTE, "m1", "cloud fallback"),
    (DEAD, DEAD, "m1:cloud", "cloud fallback"),
])
def test_egress_comes_from_the_profile_and_the_fallback(tmp_path, main, fallback, fallback_model, expected):
    path = _config(tmp_path, main, fallback_url=fallback, fallback_model=fallback_model)
    window = type("W", (), {"config_path": path})()
    data = hud_providers.command_overview(window, system={}, inbox={}, checks=[])
    assert data["network"]["egress"] == expected


def test_core_is_not_online_when_the_server_is_down(tmp_path):
    window = type("W", (), {"config_path": _config(tmp_path, DEAD)})()
    data = hud_providers.command_overview(window, system={}, inbox={})
    assert data["core"]["online"] is False


def test_mic_check_uses_the_mic_module(monkeypatch):
    assert hud_providers._mic_probe() == (None, "Not checked")
    monkeypatch.setattr(mic, "list_input_devices", lambda: [{"index": 0, "name": "x"}])
    assert hud_providers._mic_probe() == (True, "1 input device(s)")


def test_fact_count_counts_facts_not_index_rows(tmp_path, server):
    memory, service = _memory(tmp_path)
    service.ingest("User plays chess", user_text="I play chess", mode="auto")
    for n in range(5):
        memory.backend.store(f"some chat turn {n}", {"source": "chat"})
    path = _config(tmp_path, server)
    assert hud_providers.memory_snapshot(path)["facts"] == 1
    assert _check(hud_providers.health_checks(config_path=path), "memory")["detail"] == "1 facts indexed"


# -- L3: any working folder -----------------------------------------------------


def test_default_config_works_from_any_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(hud_providers, "_probe", lambda profile: True)
    core = _check(hud_providers.health_checks(), "core")
    assert core["detail"] != "Not checked"


# -- Workspace shows the same fact count as the Memory page -----------------------


def test_workspace_fact_tiles_use_the_one_fact_count(qapp, tmp_path):
    memory, service = _memory(tmp_path)
    for fact in ("User plays chess", "User lives in Pune", "User likes green tea"):
        service.ingest(fact, user_text=fact, mode="auto")
    window = _Window({"enabled": True, "dir": str(tmp_path / "mem"), "db_path": str(tmp_path / "memory.db"),
                      "facts_db": str(tmp_path / "facts.db")})
    page = hud_workspace.build_page(None, memory_path=tmp_path / "memory.db")
    page.window_ref = window
    results = []
    page._emit = lambda signal, value: results.append(value)
    page._collect()
    page.apply_snapshot(results[-1])
    assert page.memory_tiles["facts"].value_text() == "3"
    assert "3 facts" in page.memory_tiles["chunks"].detail_text()
    assert page.memory_tiles["facts"].detail_text() == "REMEMBERED"
