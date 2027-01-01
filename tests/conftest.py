import copy
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import home_guard  # noqa: E402

home_guard.isolate()  # before any jarvis import: some modules expand ~ at import time

from home_guard import _isolated_home, pytest_sessionfinish  # noqa: E402,F401

from jarvis.config import JarvisConfig  # noqa: E402

pytest_plugins = ["audio_guard", "model_guard"]  # no sound, no real model server (see both modules)

FIXTURES = REPO_ROOT / "tests" / "fixtures"
HELLO_WAV = FIXTURES / "hello.wav"
CONFIG_PATH = REPO_ROOT / "config" / "jarvis.yaml"


def pytest_configure(config):
    config.addinivalue_line("markers", "real_store: may read the real ~/.jarvis, only with JARVIS_REAL_STORE=1")
    # P2-04: the Hindi fixture hook is opt-in by adding recordings, so it gets its
    # own marker: `pytest -m hindi_fixture` runs only that path.
    config.addinivalue_line(
        "markers",
        "hindi_fixture: real Hindi/Hinglish recordings under tests/fixtures/hindi (P2-04)",
    )


@pytest.fixture(autouse=True)
def _flush_deferred_deletes():
    """Honour ``deleteLater()`` at the test boundary that scheduled it.

    Qt only destroys a widget when the event loop delivers DeferredDelete. Many
    UI tests end with ``page.deleteLater()`` and no processEvents(), so the page
    (and its 20 s refresh QTimer) survives into unrelated later tests; its
    provider thread then calls ``JarvisConfig.load()`` concurrently with them.
    Flushing here also keeps the closed-but-not-deleted window out of Python's
    GC, which could otherwise finalize a C++ widget from a provider thread and
    segfault the next ``setStyleSheet``. No-op when the test never made a
    QApplication.
    """
    yield
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.fixture(scope="session")
def shipped_cfg() -> JarvisConfig:
    # user_config=False: tests never read the developer's ~/.jarvis/config.yaml
    # override (written by `jarvis email setup`); they assert shipped defaults.
    return JarvisConfig.load(CONFIG_PATH, user_config=False)


@pytest.fixture(scope="session")
def cfg(shipped_cfg: JarvisConfig) -> JarvisConfig:
    """Shipped config with the wake word turned OFF.

    The shipped default is wake word ON (config/jarvis.yaml), and that default
    is asserted via `shipped_cfg` in test_config / test_wake_openwakeword. Most
    tests here exercise the push-to-talk voice path with `hello.wav`, which has
    no wake phrase, so they pin the PTT selector explicitly instead of
    depending on which default ships.
    """
    raw = copy.deepcopy(shipped_cfg.raw)
    raw["wake"]["wake_word"]["enabled"] = False
    raw["wake"]["mode"] = "push_to_talk"
    raw["pipeline"]["stages"]["wake"] = "push_to_talk"
    # hello.wav says "what time is it": with the fast path on, that is answered locally and never
    # reaches the LLM these pipeline tests exercise. test_pipeline_w1 / test_fast_path cover the fast path.
    raw["fast_path"]["enabled"] = False
    return JarvisConfig.from_dict(raw, shipped_cfg.path)


@pytest.fixture(autouse=True)
def _isolated_secrets(monkeypatch, tmp_path_factory):
    """No test reads the real macOS Keychain or the real project .env (row 2397).

    An empty in-memory Keychain is the process default and JARVIS_ENV_FILE points at a file that does
    not exist. Tests that need a stored key use `fake_keychain` (replaces this one) or pass paths.
    """
    from fakes import FakeKeychain

    from jarvis import keychain

    monkeypatch.setattr(keychain, "_default", FakeKeychain())
    monkeypatch.setenv("JARVIS_ENV_FILE", str(tmp_path_factory.getbasetemp() / "no-such-project.env"))


@pytest.fixture(autouse=True)
def _isolated_heard(monkeypatch, tmp_path_factory):
    """No test reads or writes the real ~/.jarvis/heard transcript files (row 2426)."""
    monkeypatch.setenv("JARVIS_HEARD_DIR", str(tmp_path_factory.mktemp("heard")))


@pytest.fixture()
def fake_keychain(monkeypatch):
    """Empty in-memory Keychain installed process-wide (no real key/CLI).

    Tests that need a stored key seed it with .set(...) or add(...).
    """
    from fakes import FakeKeychain

    from jarvis import keychain

    backend = FakeKeychain()
    monkeypatch.setattr(keychain, "_default", backend)
    return backend


@pytest.fixture()
def hello_wav() -> Path:
    return HELLO_WAV


@pytest.fixture()
def make_cfg(tmp_path, cfg):
    """Phase 2 test config: shipped config with memory/tools/images pointed
    at tmp_path so tests never touch ~/.jarvis. Override any section key
    via make_cfg(memory={"enabled": False}) etc.

    Starts from the `cfg` fixture (wake word pinned off), so the e2e tests
    keep exercising push-to-talk with fixtures that have no wake phrase.
    """
    base = copy.deepcopy(cfg.raw)

    def _make(**overrides) -> JarvisConfig:
        raw = copy.deepcopy(base)
        raw["memory"] = {
            "enabled": True,
            "dir": str(tmp_path / "memory"),
            "db_path": str(tmp_path / "memory.db"),
            # Row 2599 added these stores to memory_cfg; without explicit tmp
            # paths they fall back to the shipped ~/.jarvis files, so a fact
            # remembered by an earlier run made remember_fact a no-op here.
            "facts_db": str(tmp_path / "facts.db"),
            "conversations_db": str(tmp_path / "conversations.db"),
            "index_paths": [],
        }
        raw["tools"] = {
            "enabled": True,
            "max_iterations": 5,
            "sandbox_dir": str(tmp_path / "sandbox"),
            "reminders_db": str(tmp_path / "reminders.db"),
            "reminder_poll_interval_s": 0,  # no poll thread in tests
        }
        raw["images"] = {
            "backend": "ollama_cli",
            "experimental": True,
            "output_dir": str(tmp_path / "images"),
            "ollama_cli": {"binary": "ollama", "model": "x/z-image-turbo"},
            "comfyui": {"enabled": False},
        }
        for key, val in overrides.items():
            if isinstance(val, dict) and isinstance(raw.get(key), dict):
                raw[key].update(val)
            else:
                raw[key] = val
        return JarvisConfig.from_dict(raw)

    return _make