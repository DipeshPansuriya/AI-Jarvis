"""Optional Hermes (Nous Portal) LLM profile and the ollama cloud fallback (row 2424).

Hermetic: a fake local HTTP server, a temp HOME, an in-memory Keychain (conftest), a tmp .env, and made-up
key values. No real network, no real Keychain, no real .env.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

from jarvis import secrets
from jarvis.config import JarvisConfig
from jarvis.stages import build_llm
from jarvis.stages.base import ChatMessage
from jarvis.stages.llm import LlmError, OpenAiCompatibleLlm

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "jarvis.yaml"
FAKE_KEY = "zz-fake-nous-key-0123456789abcdef"
SEEN: list[dict] = []
MODE = {"status": 200}


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        if MODE["status"] != 200:
            # a hostile server that echoes the Authorization header back in its error body
            raw = json.dumps({"error": f"bad key {self.headers.get('Authorization')}"}).encode()
            self.send_response(MODE["status"])
        else:
            raw = json.dumps({
                "model": body.get("model"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "PONG"}}],
            }).encode()
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


@pytest.fixture()
def server():
    SEEN.clear()
    MODE["status"] = 200
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("NOUS_API_KEY", raising=False)
    return tmp_path


def _load() -> JarvisConfig:
    return JarvisConfig.load(CONFIG, user_config=False)


def _hermes_against(server_url: str) -> dict:
    profile = _load().llm_profile("hermes")
    profile["base_url"] = server_url
    return profile


# -- the profile -------------------------------------------------------------------------------


def test_hermes_profile_loads_and_active_profile_is_unchanged(home):
    cfg = _load()
    assert cfg.raw["llm"]["active_profile"] == "splash"
    profile = cfg.llm_profile("hermes")
    assert profile["stage"] == "openai_compatible"
    assert profile["stage"] == cfg.llm_profile("splash")["stage"]
    assert profile["base_url"] == "https://inference-api.nousresearch.com/v1"
    assert profile["model"] == "Hermes-4-70B"
    assert profile["api_key_env"] == "NOUS_API_KEY"
    assert "api_key" not in profile  # the config holds the NAME only
    assert cfg.llm_profile()["_name"] == "splash"


def test_ollama_fallback_is_the_cheaper_cloud_model(home):
    assert _load().llm_profile("ollama")["model"] == "deepseek-v4.1-flash:cloud"
    assert "kimi-k3.1-pro" not in CONFIG.read_text()


def test_hermes_key_is_registered_for_secrets_list(home):
    spec = secrets.REGISTRY["NOUS_API_KEY"]
    assert spec.feature == "LLM (Hermes)"
    rows = {r["name"]: r for r in secrets.list_rows(_load().raw, env={}, env_file=False)}
    assert rows["NOUS_API_KEY"]["feature"] == "LLM (Hermes)"
    assert rows["NOUS_API_KEY"]["status"] == "missing"
    assert FAKE_KEY not in json.dumps(rows)


def test_hermes_turns_no_feature_on_so_doctor_does_not_demand_the_key(home):
    from jarvis import doctor_secrets

    assert "NOUS_API_KEY" not in doctor_secrets.required_names(_load().raw)


# -- the client --------------------------------------------------------------------------------


def test_hermes_sends_the_key_as_bearer_and_never_in_the_body(home, server, monkeypatch):
    monkeypatch.setenv("NOUS_API_KEY", FAKE_KEY)
    llm = build_llm(_hermes_against(server))
    reply = llm.complete([ChatMessage(role="user", content="ping")])
    assert reply.text == "PONG"
    assert SEEN[-1]["path"] == "/v1/chat/completions"
    assert SEEN[-1]["auth"] == f"Bearer {FAKE_KEY}"
    assert SEEN[-1]["body"]["model"] == "Hermes-4-70B"
    assert FAKE_KEY not in json.dumps(SEEN[-1]["body"])
    assert FAKE_KEY not in repr(vars(llm))


def test_hermes_key_can_come_from_keychain_or_dotenv(home, server, fake_keychain, tmp_path, monkeypatch):
    fake_keychain.add("AI-OS", "NOUS_API_KEY", FAKE_KEY)
    llm = build_llm(_hermes_against(server))
    llm.complete([ChatMessage(role="user", content="ping")])
    assert SEEN[-1]["auth"] == f"Bearer {FAKE_KEY}"
    fake_keychain.delete("AI-OS", "NOUS_API_KEY")
    envfile = tmp_path / "project.env"
    envfile.write_text(f"NOUS_API_KEY={FAKE_KEY}-dotenv\n")
    monkeypatch.setenv("JARVIS_ENV_FILE", str(envfile))
    llm.complete([ChatMessage(role="user", content="ping")])
    assert SEEN[-1]["auth"] == f"Bearer {FAKE_KEY}-dotenv"


def test_missing_key_gives_a_plain_error_naming_the_variable(home, server):
    llm = build_llm(_hermes_against(server))
    with pytest.raises(LlmError) as err:
        llm.complete([ChatMessage(role="user", content="ping")])
    text = str(err.value)
    assert "NOUS_API_KEY" in text
    assert "hermes" in text.lower()
    assert SEEN == []  # nothing was sent without a key
    with pytest.raises(LlmError) as err2:
        list(llm.stream([ChatMessage(role="user", content="ping")]))
    assert "NOUS_API_KEY" in str(err2.value)
    assert SEEN == []


def test_blank_key_counts_as_missing(home, server, monkeypatch):
    monkeypatch.setenv("NOUS_API_KEY", "   ")
    llm = build_llm(_hermes_against(server))
    with pytest.raises(LlmError, match="NOUS_API_KEY"):
        llm.complete([ChatMessage(role="user", content="ping")])


def test_key_never_appears_in_errors_even_if_the_server_echoes_it(home, server, monkeypatch, caplog):
    monkeypatch.setenv("NOUS_API_KEY", FAKE_KEY)
    MODE["status"] = 401
    llm = build_llm(_hermes_against(server))
    with caplog.at_level("DEBUG"):
        with pytest.raises(LlmError) as err:
            llm.complete([ChatMessage(role="user", content="ping")])
    assert SEEN, "the request did reach the fake server"
    assert FAKE_KEY not in str(err.value)
    assert FAKE_KEY not in caplog.text
    assert "401" in str(err.value)


def test_a_profile_without_api_key_env_sends_no_auth_header(home, server):
    """Splash and the plain openai_compatible path are unchanged."""
    llm = OpenAiCompatibleLlm({"base_url": server, "model": "m"})
    llm.complete([ChatMessage(role="user", content="ping")])
    assert SEEN[-1]["auth"] is None


def test_hermes_is_not_used_unless_asked(home):
    cfg = _load()
    assert cfg.llm_profile()["_name"] == "splash"
    raw = yaml.safe_load(CONFIG.read_text())
    assert raw["llm"]["active_profile"] == "splash"


# -- blank .env placeholder (row 2424, Dipesh: every known name as a blank line) -----------------


def test_blank_dotenv_line_counts_as_not_set(home, tmp_path):
    envfile = tmp_path / "blank.env"
    envfile.write_text("# values go after the = sign\nNOUS_API_KEY=\nSARVAM_API_KEY=   \n")
    for name in ("NOUS_API_KEY", "SARVAM_API_KEY"):
        assert secrets.resolve(name, env={}, env_file=envfile)[1] == "missing"
        assert secrets.get_secret(name, env={}, env_file=envfile) is None
    assert secrets.read_dotenv(envfile) == {}


def test_blank_dotenv_line_does_not_shadow_the_keychain(home, tmp_path, fake_keychain):
    fake_keychain.add("AI-OS", "SARVAM_API_KEY", "zz-fake-sarvam-key-0123456789")
    envfile = tmp_path / "blank.env"
    envfile.write_text("SARVAM_API_KEY=\nFAL_KEY=\n")
    got, source = secrets.resolve("SARVAM_API_KEY", env={}, env_file=envfile)
    assert source == "keychain"
    assert got.reveal() == "zz-fake-sarvam-key-0123456789"
    assert secrets.resolve("FAL_KEY", env={}, env_file=envfile)[1] == "missing"


def test_blank_env_var_does_not_shadow_the_keychain(home, fake_keychain):
    fake_keychain.add("AI-OS", "SARVAM_API_KEY", "zz-fake-sarvam-key-0123456789")
    assert secrets.resolve("SARVAM_API_KEY", env={"SARVAM_API_KEY": ""}, env_file=False)[1] == "keychain"


def test_env_example_lists_every_known_name_blank():
    example = (ROOT / ".env.example").read_text().splitlines()
    assigned = {}
    for line in example:
        if line.strip() and not line.lstrip().startswith("#"):
            name, _, value = line.partition("=")
            assigned[name.strip()] = value.strip()
    known = set(secrets.export_names(_load().raw))
    assert known <= set(assigned), sorted(known - set(assigned))
    assert all(value == "" for value in assigned.values())


def test_project_env_is_git_ignored_and_example_is_not():
    ignore = (ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in ignore
    assert ".env.example" not in ignore
