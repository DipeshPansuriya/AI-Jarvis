"""Round-2 review findings F2, F5, F6, F26 (row 2372), plus J-27: hostile inputs must stay fast,
never raise, and never reach a file, a process or an error line they should not."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from jarvis import screen as screen_module
from jarvis.desktop_control import CommandResult, DesktopController
from jarvis.lang_route import MAX_UTTERANCE_CHARS, RouteConfig, plan_utterance
from jarvis.stages.base import ChatMessage
from jarvis.stages.llm import LlmError, OpenAiCompatibleLlm
from jarvis.text_norm import normalize_for_speech
from jarvis.tools import ToolRegistry, build_research_tools
from jarvis.voice_presets import PRESET_NAMES, PresetProcessor
from jarvis.webui import JarvisApp


def _fast(fn, limit=2.0):
    t0 = time.perf_counter()
    out = fn()
    assert time.perf_counter() - t0 < limit
    return out


@pytest.fixture()
def hostile_home(tmp_path, monkeypatch):
    """Every J-27 test runs with a throwaway HOME (never the real ~/.jarvis)."""
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def test_f2_percent_redos_input_is_fast_in_both_languages():
    hostile = "1" + ",11" * 20000  # 60 KB, took 17 s before
    for lang in ("hi", "en"):
        out = _fast(lambda: normalize_for_speech(hostile, lang))
        assert isinstance(out, str) and out
        out = _fast(lambda: normalize_for_speech(hostile + " done", lang))
        assert out.endswith("done")


def test_f2_normal_percent_still_works():
    assert normalize_for_speech("5% छूट", "hi") == "पाँच प्रतिशत छूट"
    assert normalize_for_speech("12.5%", "en").endswith("percent")
    assert normalize_for_speech("1,25,000%", "hi").endswith("प्रतिशत")


def test_f6_huge_digit_runs_never_raise():
    for text in ("9" * 5000, "₹" + "9" * 5000, "OTP " + "7" * 5000, "3." + "1" * 5000, "5" * 5000 + "%",
                 "1," + "2" * 4999, ("12345678901 " * 600)):
        for lang in ("hi", "en"):
            out = _fast(lambda: normalize_for_speech(text, lang))
            assert isinstance(out, str)


def test_f6_digit_runs_are_capped_at_about_thirty():
    out = normalize_for_speech("OTP 123456789012345678901234567890123456789012345", "en")
    assert out  # no exception; an over-long run is left as written
    assert normalize_for_speech("₹" + "9" * 40, "hi") == "₹" + "9" * 40


def test_f6_tts_utterance_with_a_huge_number_still_synthesizes():
    from jarvis.stages.tts import KokoroTts

    class _P:
        def __call__(self, text, voice=None, speed=None):
            yield "g", "p", np.full(2400, 0.2, dtype=np.float32)

    tts = KokoroTts({"model_repo": "hexgrad/Kokoro-82M", "voice": "af_heart", "lang_code": "a", "speed": 1.0,
                     "sample_rate": 24000, "routing": {"enabled": True, "run_level": True}})
    tts._pipeline, tts._extra_pipelines = _P(), {"h": _P()}
    clip = tts.synthesize("आपका balance " + "9" * 5000 + " है।")
    assert len(clip.samples) > 0


def test_f26_plan_utterance_is_linear_and_capped():
    cfg = RouteConfig(run_level=True)
    text = "नमस्ते दोस्त। " * 60000  # about 800 KB
    plan = _fast(lambda: plan_utterance(text, cfg), limit=6.0)
    assert sum(len(r.text) for r in plan) <= MAX_UTTERANCE_CHARS * 1.2
    en = _fast(lambda: plan_utterance("Hello there my friend. " * 40000, cfg), limit=6.0)
    assert sum(len(r.text) for r in en) <= MAX_UTTERANCE_CHARS * 1.2
    assert len(plan_utterance("आज मौसम अच्छा है। कल भी अच्छा होगा।", cfg)) == 1  # small input still merges


def test_f5_nan_and_inf_never_poison_the_preset_state():
    for name in PRESET_NAMES[1:]:
        p = PresetProcessor(name, 24000)
        good = (np.sin(np.linspace(0, 200, 24000)) * 0.3).astype(np.float32)
        bad = good.copy()
        bad[100], bad[200] = np.nan, np.inf
        out_bad = p.process(bad)
        assert np.isfinite(out_bad).all(), name
        for _ in range(3):
            assert np.isfinite(p.process(good)).all(), name
        assert np.abs(p.process(good)).max() > 0.01  # still makes sound, not just zeros


def test_f5_state_resets_when_the_output_is_not_finite(monkeypatch):
    p = PresetProcessor("calm", 24000)
    p._zi[:] = np.nan  # simulate a poisoned state
    out = p.process(np.full(2400, 0.2, dtype=np.float32))
    assert np.isfinite(out).all()
    assert np.isfinite(p.process(np.full(2400, 0.2, dtype=np.float32))).all()


# ---------------------------------------------------------------------------
# J-27: one hostile-value case per round-1 row R1, R3, R4, R5, R6
# ---------------------------------------------------------------------------


def test_r1_preset_install_refuses_hostile_paths_and_never_writes_elsewhere(hostile_home, monkeypatch):
    """R1: a model/page-chosen preset path must not overwrite a file outside config/presets."""
    monkeypatch.chdir(hostile_home)
    app = JarvisApp(hostile_home / "jarvis.yaml")
    presets_dir = hostile_home / "config" / "presets"
    presets_dir.mkdir(parents=True)
    victim = hostile_home / "victim.yaml"
    victim.write_text("keep")
    (presets_dir / "link.yaml").symlink_to(victim)
    (hostile_home / "allowed-evil.yaml").write_text("sibling")

    hostile = [
        str(victim),                       # absolute, outside the confined dir
        "../victim.yaml",                  # traversal
        "/etc/hosts",                      # absolute system file
        "link.yaml",                       # symlink inside the dir, outside target
        str(hostile_home / "allowed-evil.yaml"),  # sibling whose name starts with "allowed"
        "bad\x00.yaml",                    # NUL: must be a refusal, not a 500
    ]
    for value in hostile:
        result = app.platform_install_preset("chat-simple", force=True, path=value)
        assert result["ok"] is False, value
    assert victim.read_text() == "keep"
    assert sorted(p.name for p in presets_dir.iterdir()) == ["link.yaml"]


def test_r3_screen_paths_cannot_escape_via_traversal_symlinks_or_nul(hostile_home, monkeypatch):
    """R3: screen_ocr/screen_qa only read inside their private allowed dir."""
    allowed = hostile_home / "allowed"
    allowed.mkdir()
    victim = hostile_home / "victim.png"
    victim.write_bytes(b"png")
    (allowed / "link.png").symlink_to(victim)
    (hostile_home / "allowed-evil.png").write_bytes(b"png")

    tools = {tool.name: tool for tool in screen_module.build_screen_tools(allowed_dir=allowed)}
    reads: list[str] = []

    def never_read(path, lang="eng"):
        reads.append(str(path))
        raise AssertionError("OCR must not read a path outside the allowed dir")

    monkeypatch.setattr(screen_module, "ocr_image", never_read)
    hostile = [
        str(victim),                       # absolute, outside
        "../victim.png",                   # traversal
        "/etc/hosts",                      # absolute system file
        "~/.zshrc",                        # home file
        "link.png",                        # symlink inside, outside target
        str(hostile_home / "allowed-evil.png"),  # sibling whose name starts with "allowed"
        "bad\x00.png",                     # NUL
    ]
    for value in hostile:
        assert tools["screen_ocr"].handler(path=value).startswith("error:"), value
        assert tools["screen_qa"].handler(question="what is this?", path=value).startswith("error:"), value
    assert reads == []


def test_r4_research_local_root_refuses_escape_and_contains_a_nul(hostile_home, monkeypatch):
    """R4: local_root may only pick a sub-folder of a configured research root."""
    allowed = hostile_home / "docs"
    allowed.mkdir()
    outside = hostile_home / "secret"
    outside.mkdir()
    (outside / "secret.md").write_text("The bridge password is hunter2.")
    (allowed / "link").symlink_to(outside, target_is_directory=True)

    tool = build_research_tools(local_roots=[allowed])[0]

    def never_run(*args, **kwargs):
        raise AssertionError("research must not run on an escaped root")

    monkeypatch.setattr("jarvis.research.run_research", never_run)
    for value in ("link", str(outside), "../secret", "/", "~"):
        assert tool.handler(question="bridge", local_root=value).startswith("error:"), value

    # A NUL cannot become an lstat exception at the registry boundary either.
    registry = ToolRegistry()
    registry.register(tool)
    assert registry.execute("research_deep", {"question": "bridge", "local_root": "bad\x00"}).startswith("error:")


def test_r5_hotkey_refuses_metacharacters_controls_and_oversize_combos(hostile_home):
    """R5: an AppleScript metacharacter (or a non-key value) never reaches osascript."""
    calls: list[list[str]] = []

    def runner(argv, timeout=20.0):
        calls.append(list(argv))
        return CommandResult(argv, 0, "")

    controller = DesktopController(runner)
    hostile = [
        'a" & (do shell script "id") & "',      # single-part AppleScript injection
        'return" & (do shell script "id") & "',  # a special-key name with an injection
        "cmd+\n",                                # newline
        "cmd+a\x00",                             # NUL
        "cmd+;",                                 # command separator
        "cmd+\\",                                # escape
        "cmd+अ",                                 # non-ASCII key
        "cmd+" + "a" * 10_000,                   # oversize
        "+",
        "cmd+",
    ]
    for value in hostile:
        result = controller.send_hotkey(value, confirmed=True)
        assert result.ok is False, value
    assert calls == []

    # The app name is a second injection point; it must fail before any command runs.
    bad_app = controller.send_hotkey("cmd+c", app='Safari"; do shell script "x', confirmed=True)
    assert bad_app.ok is False
    assert calls == []


class _EchoAuth(BaseHTTPRequestHandler):
    """Hostile LLM server: records the auth header and echoes it back in a 401 body."""

    seen: list[str | None] = []

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        auth = self.headers.get("Authorization")
        type(self).seen.append(auth)
        body = json.dumps({"error": f"bad key {auth}"}).encode()
        self.send_response(401)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # noqa: A002 - stdlib signature
        pass


def test_r6_complete_sends_the_key_and_never_echoes_it_from_a_hostile_server(hostile_home):
    """R6: complete() carries Authorization, and an echoed key is scrubbed from LlmError."""
    _EchoAuth.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _EchoAuth)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    key = "zz-inline-secret-0123456789abcdef"  # deliberately not a known token shape
    try:
        llm = OpenAiCompatibleLlm(
            {"base_url": f"http://127.0.0.1:{server.server_port}/v1", "model": "m", "api_key": key}
        )
        with pytest.raises(LlmError) as err:
            llm.complete([ChatMessage(role="user", content="hi")])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert _EchoAuth.seen == [f"Bearer {key}"]
    assert key not in str(err.value)
    assert "401" in str(err.value)
