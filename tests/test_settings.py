"""Settings editor backend: validation, override write, reset, connection tests.

Every test points JARVIS_USER_CONFIG at a temp file, so the developer's real
~/.jarvis/config.yaml is never read or written, and the tracked
config/jarvis.yaml is asserted byte-identical afterwards.
"""

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from jarvis import settings as st

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "config" / "jarvis.yaml"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture()
def store(tmp_path, monkeypatch):
    override = tmp_path / "config.yaml"
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(override))
    return st.SettingsStore(BASE, user_config=override)


# -- dotted paths -----------------------------------------------------------


def test_dotted_path_helpers_round_trip():
    tree = {"a": {"b": {"c": 1}}, "x": 2}
    assert st.get_path(tree, "a.b.c") == 1
    assert st.get_path(tree, "a.b.missing", "fallback") == "fallback"
    st.set_path(tree, "a.b.d", 3)
    assert tree["a"]["b"]["d"] == 3
    st.set_path(tree, "new.deep.key", "v")
    assert tree["new"]["deep"]["key"] == "v"
    assert st.delete_path(tree, "a.b.d") is True
    assert "d" not in tree["a"]["b"]
    assert st.delete_path(tree, "a.b.c") is True
    # pruning: empty parents are removed all the way up
    assert tree == {"x": 2, "new": {"deep": {"key": "v"}}}
    assert st.delete_path(tree, "nope.nope") is False


# -- save / validate --------------------------------------------------------


def test_save_writes_override_and_leaves_repo_config_untouched(store, tmp_path):
    before = sha(BASE)
    result = store.save({"wake.wake_word.threshold": 0.65})
    assert result["ok"], result
    assert Path(result["written"]) == store.user_path
    assert store.user_path.exists()
    assert sha(BASE) == before, "the tracked config must never be rewritten"
    assert st.get_path(store.merged(), "wake.wake_word.threshold") == 0.65
    # other keys survive from the base config
    assert st.get_path(store.merged(), "llm.active_profile") == "splash"


def test_save_refuses_out_of_range_and_writes_nothing(store):
    result = store.save({"wake.wake_word.threshold": 5.0})
    assert result["ok"] is False
    assert "threshold" in result["error"].lower()
    assert not store.user_path.exists()


def test_save_refuses_unknown_choice(store):
    result = store.save({"llm.active_profile": "gpt-cloud"})
    assert result["ok"] is False
    assert "choose one of" in result["error"]
    assert not store.user_path.exists()


def test_save_refuses_bad_type_for_int_field(store):
    result = store.save({"wake.wake_word.max_listen_s": "soon"})
    assert result["ok"] is False
    assert "number" in result["error"]


def test_save_refuses_config_that_fails_existing_validation(store):
    # calendar.read_only: false is rejected by the config validator itself.
    result = store.save({"calendar.read_only": False})
    assert result["ok"] is False
    assert not store.user_path.exists()


def test_save_refuses_non_mapping_override(store):
    store.user_path.parent.mkdir(parents=True, exist_ok=True)
    store.user_path.write_text("- just\n- a list\n")
    result = store.save({"memory.enabled": True})
    assert result["ok"] is False


# -- secrets ----------------------------------------------------------------


def test_secret_field_accepts_env_name(store):
    result = store.save({"email.imap.password_env": "JARVIS_EMAIL_PASSWORD"})
    assert result["ok"], result
    assert result["warnings"] == []


def test_secret_field_refuses_a_value(store):
    result = store.save({"email.imap.password_env": "hunter2"})
    assert result["ok"] is False
    assert "environment-variable NAME" in result["error"]
    assert not store.user_path.exists()


def test_secret_field_warns_when_the_name_looks_like_a_credential(store):
    ok, message = st.check_secret_ref("AKIAIOSFODNN7EXAMPLE1234")
    assert ok is True
    assert "looks like" in message
    assert st.check_secret_ref("") == (True, "")


# -- reset / clear ----------------------------------------------------------


def test_reset_removes_key_and_prunes_parents(store):
    assert store.save({"wake.wake_word.threshold": 0.7})["ok"]
    assert "wake" in store.override()
    result = store.reset(["wake.wake_word.threshold"])
    assert result["ok"], result
    assert store.override() == {}
    assert st.get_path(store.merged(), "wake.wake_word.threshold") == 0.4


def test_clear_deletes_the_override(store):
    assert store.save({"memory.enabled": False})["ok"]
    assert store.user_path.exists()
    assert store.clear()["ok"]
    assert not store.user_path.exists()


def test_override_file_is_private_and_has_a_header(store):
    assert store.save({"memory.enabled": True})["ok"]
    text = store.user_path.read_text()
    assert text.startswith("# Jarvis user overrides")
    assert oct(store.user_path.stat().st_mode & 0o777) == "0o600"


# -- schema -----------------------------------------------------------------


def test_field_groups_cover_every_settings_section(store):
    groups = {group.title: group for group in st.field_groups(store.merged())}
    assert {"LLM", "Wake word", "Voice", "Memory", "Reminders", "Calendar",
            "Email", "Media", "Browser", "Tools"} <= set(groups)
    assert groups["LLM"].fields[0].key == "llm.active_profile"
    assert groups["Email"].test == "imap"
    assert groups["Calendar"].test == "calendar"
    threshold = next(f for f in groups["Wake word"].fields if f.key == "wake.wake_word.threshold")
    assert threshold.minimum == 0.2 and threshold.maximum == 0.9


def test_field_groups_follow_the_active_llm_profile(store):
    assert store.save({"llm.active_profile": "ollama"})["ok"]
    llm = next(g for g in st.field_groups(store.merged()) if g.title == "LLM")
    keys = {f.key for f in llm.fields}
    assert "llm.profiles.ollama.base_url" in keys
    assert "llm.profiles.splash.base_url" not in keys


def test_reload_reads_the_written_values(tmp_path, monkeypatch):
    override = tmp_path / "config.yaml"
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(override))
    first = st.SettingsStore(BASE, user_config=override)
    assert first.save({"tts.kokoro.speed": 1.1})["ok"]
    second = st.SettingsStore(BASE, user_config=override)
    assert st.get_path(second.merged(), "tts.kokoro.speed") == 1.1
    assert second.config().raw["tts"]["kokoro"]["speed"] == 1.1


# -- connection tests -------------------------------------------------------


class _Stub(BaseHTTPRequestHandler):
    payload = {"data": [{"id": "local-model"}]}
    status = 200

    def do_GET(self):  # noqa: N802 - stdlib signature
        body = json.dumps(self.payload).encode()
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        return


@pytest.fixture()
def stub_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_llm_probe_reports_models(stub_server):
    ok, message = st.test_llm(stub_server + "/v1")
    assert ok, message
    assert "1 model" in message


def test_llm_probe_clean_failure():
    ok, message = st.test_llm("http://127.0.0.1:9")
    assert ok is False
    assert "unreachable" in message
    assert "Traceback" not in message


def test_ollama_probe_reads_tags(stub_server):
    _Stub.payload = {"models": [{"name": "kimi"}]}
    ok, message = st.test_ollama(stub_server)
    assert ok, message
    assert "1 local model" in message


def test_imap_needs_host_username_and_env_name():
    ok, message = st.test_imap("", 993, "", "")
    assert ok is False and "required" in message
    ok, message = st.test_imap("imap.example.com", 993, "me@example.com", "lowercase")
    assert ok is False and "environment-variable NAME" in message


def test_imap_reports_missing_env_var(monkeypatch):
    monkeypatch.delenv("JARVIS_EMAIL_PASSWORD", raising=False)
    ok, message = st.test_imap("imap.example.com", 993, "me@example.com", "JARVIS_EMAIL_PASSWORD")
    assert ok is False
    assert "is not set" in message


def test_calendar_probe_uses_the_fake_backend(store):
    merged = store.merged()
    merged["calendar"] = {**(merged.get("calendar") or {}), "backend": "fake", "enabled": True,
                          "fake": {"fixtures": []}}
    ok, message = st.test_calendar(merged)
    assert ok, message
    assert "fake" in message


# -- assistant name --------------------------------------------------------


def test_app_name_field_is_in_the_general_group(store):
    groups = st.field_groups(store.merged())
    general = next(group for group in groups if group.title == "General")
    spec = next(field for field in general.fields if field.key == "app.name")
    assert spec.kind == "text"
    assert "hey jarvis" in spec.help.lower()  # wake-word limitation is documented


@pytest.mark.parametrize("bad", ["", "   ", "x" * 41, "a\nb", "a\tb", " Mira", "Mira "])
def test_app_name_rejects_invalid_values(store, bad):
    result = store.save({"app.name": bad})
    assert result["ok"] is False, bad
    assert ("app.name" in result["error"] or "Assistant name" in result["error"])
    assert not store.user_path.exists()


def test_app_name_accepts_a_value_and_merges(store):
    result = store.save({"app.name": "Mira"})
    assert result["ok"] is True, result
    assert st.get_path(store.merged(), "app.name") == "Mira"
    assert store.config().assistant_name() == "Mira"
    # the shipped default is still Jarvis when the override is removed
    store.reset(["app.name"])
    assert store.config().assistant_name() == "Jarvis"


def test_app_name_default_when_missing(store):
    st.delete_path(store.override(), "app.name")
    assert store.config().assistant_name() == "Jarvis"
