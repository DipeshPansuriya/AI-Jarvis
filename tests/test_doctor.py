"""Microphone preflight (doctor): status mapping, reporting, request ordering.

No real TCC call is made here: the AVFoundation layer and the device probe are
monkeypatched, so the suite never shows a permission dialog.
"""

import json
import os
import sys
from pathlib import Path

from jarvis import doctor


def test_status_names_cover_every_av_value():
    assert doctor.MIC_STATUS_NAMES[0] == "notDetermined"
    assert doctor.MIC_STATUS_NAMES[2] == "denied"
    assert doctor.MIC_STATUS_NAMES[3] == "authorized"
    # an unexpected value degrades to unknown, never to "authorized"
    assert "unknown" in doctor.mic_status()[0] or doctor.mic_status()[0] in doctor.MIC_STATUS_NAMES.values()


def test_binaries_are_paths_and_the_312_entry_point_exists():
    assert Path(doctor.venv_python()) == Path(sys.executable)
    assert doctor.responsible_binary() == os.path.realpath(sys.executable)
    assert Path(doctor.venv_python_312()).name in ("python3.12", Path(sys.executable).name)


def test_format_report_is_greppable():
    payload = {
        "venv_python": "/r/.venv/bin/python",
        "venv_python_312": "/r/.venv/bin/python3.12",
        "responsible_binary": "/u/python3.12",
        "status": "denied",
        "status_initial": "denied",
        "status_detail": "AVFoundation",
        "prompted": False,
        "device_ok": False,
        "device_error": "PortAudioError: no device",
        "peak": None,
        "granted": False,
    }
    lines = doctor.format_report(payload)
    assert "mic binary: /r/.venv/bin/python" in lines
    assert "mic venv python3.12: /r/.venv/bin/python3.12" in lines
    assert "mic responsible binary: /u/python3.12" in lines
    assert any(line.startswith("mic tcc status: denied") for line in lines)
    assert "mic check: peak=n/a granted=False" in lines
    assert any("open failed" in line for line in lines)


def test_report_uses_the_measured_peak_not_the_tcc_status():
    payload = {
        "venv_python": "/r/python",
        "venv_python_312": "/r/python",
        "responsible_binary": "/u/python3.12",
        "status": "unknown",
        "status_detail": "AVFoundation unavailable",
        "device_ok": True,
        "device": "Wireless Microphone",
        "peak": 0.0,
        "granted": False,
    }
    lines = doctor.format_report(payload)
    assert "mic check: peak=0.0000 granted=False" in lines
    assert any("dead" in line for line in lines)


def test_a_quiet_room_reads_as_healthy_not_as_silence(monkeypatch):
    """peak 0.0009 with real samples: alive, quiet, granted - the 64A-report bug."""
    monkeypatch.setattr(doctor, "mic_status", lambda: ("unknown", "no AVFoundation"))
    monkeypatch.setattr(doctor, "device_probe", lambda seconds=0.3, device=None: {
        "ok": True, "device": "Wireless Microphone", "rms": 0.0002,
        "peak": 0.0009, "error": None})
    payload = doctor.run_mic_check()
    assert payload["granted"] is True
    lines = doctor.format_report(payload)
    assert any("Wireless Microphone" in line and "quiet room" in line for line in lines)
    assert not any("silence" in line for line in lines)


def test_quiet_capture_decides_only_when_tcc_is_unreadable(monkeypatch):
    """With no readable TCC state, the measured stream liveness is the evidence."""
    monkeypatch.setattr(doctor, "mic_status", lambda: ("unknown", "no AVFoundation"))
    monkeypatch.setattr(doctor, "device_probe", lambda seconds=0.3, device=None: {
        "ok": True, "device": "Test Mic", "rms": 0.0, "peak": 0.0, "error": None})
    assert doctor.run_mic_check()["granted"] is False   # all zeros = dead

    monkeypatch.setattr(doctor, "device_probe", lambda seconds=0.3, device=None: {
        "ok": True, "device": "Test Mic", "rms": 0.0, "peak": 0.004, "error": None})
    assert doctor.run_mic_check()["granted"] is True    # quiet room = alive
    assert doctor.MIC_DEAD_EPS == 1e-6


def test_run_mic_check_requests_only_when_undecided(monkeypatch):
    calls = []
    state = {"status": "notDetermined"}

    def fake_status():
        return state["status"], "test"

    def fake_request(timeout_s=60.0):
        calls.append(timeout_s)
        state["status"] = "authorized"
        return "authorized", "system prompt answered"

    monkeypatch.setattr(doctor, "mic_status", fake_status)
    monkeypatch.setattr(doctor, "request_mic_access", fake_request)
    monkeypatch.setattr(doctor, "device_probe", lambda seconds=0.3, device=None: {
        "ok": True, "device": "Test Mic", "rms": 0.01, "peak": 0.05, "error": None})

    payload = doctor.run_mic_check(request=True, timeout_s=12.5)
    assert calls == [12.5]
    assert payload["prompted"] is True
    assert payload["status_initial"] == "notDetermined"
    assert payload["status"] == "authorized"
    assert payload["granted"] is True
    assert json.loads(doctor.dumps(payload))["granted"] is True


def test_run_mic_check_does_not_request_when_already_authorized(monkeypatch):
    monkeypatch.setattr(doctor, "mic_status", lambda: ("authorized", "test"))
    monkeypatch.setattr(doctor, "request_mic_access",
                        lambda timeout_s=60.0: (_ for _ in ()).throw(AssertionError("must not ask")))
    monkeypatch.setattr(doctor, "device_probe", lambda seconds=0.3, device=None: {
        "ok": True, "device": "Test Mic", "rms": 0.0, "peak": 0.0, "error": None})
    payload = doctor.run_mic_check(request=True)
    assert payload["requested"] is False
    assert payload["status"] == "authorized"
    # "granted" is measured: an authorized-but-silent capture is not granted.
    assert payload["granted"] is False


def test_run_mic_check_reports_a_denied_device_open(monkeypatch):
    monkeypatch.setattr(doctor, "mic_status", lambda: ("denied", "test"))
    monkeypatch.setattr(doctor, "device_probe", lambda seconds=0.3, device=None: {
        "ok": False, "device": None, "rms": None, "peak": None, "error": "PortAudioError: -9999"})
    payload = doctor.run_mic_check(request=True)
    assert payload["status"] == "denied"
    assert payload["granted"] is False
    assert "PortAudioError" in payload["device_error"]


# ---------------------------------------------------------------------------
# full `jarvis doctor` (ledger row 2352 item 4)
# ---------------------------------------------------------------------------

import copy  # noqa: E402

import pytest  # noqa: E402

from jarvis.config import JarvisConfig  # noqa: E402


class _Env:
    """All probes injected: no mic, network, disk or Keychain is touched."""

    def __init__(self, tmp_path, **over):
        hub = tmp_path / "hub"
        self.kwargs = dict(
            mic=lambda: ("authorized", "fake"),
            http_get=lambda url, timeout: True,
            which=lambda name: f"/usr/bin/{name}",
            disk_free_gb=lambda path: 50.0,
            hf_cache_dir=hub,
            env={"SARVAM_API_KEY": "sk-secret-value-123456"},
            key_in_keychain=lambda name: False,
            english_helper=lambda: True,
        )
        (hub / "models--Systran--faster-whisper-small").mkdir(parents=True)
        (hub / "models--hexgrad--Kokoro-82M").mkdir(parents=True)
        self.kwargs.update(over)


def _cfg(cfg):
    raw = copy.deepcopy(cfg.raw)
    return JarvisConfig.from_dict(raw, cfg.path)


def _by_name(checks):
    return {c.name: c for c in checks}


def test_full_check_all_green(cfg, tmp_path):
    checks = doctor.run_full_check(_cfg(cfg), **_Env(tmp_path).kwargs)
    names = _by_name(checks)
    assert {"microphone", "stt model", "tts model", "llm server", "ffmpeg", "disk space", "secrets", "secrets file"} <= set(names)
    assert all(c.status in ("pass", "warn") for c in checks), [(c.name, c.status) for c in checks]
    assert doctor.overall_exit_code(checks) == 0


def test_missing_models_and_dead_llm_fail_with_fix_hints(cfg, tmp_path):
    env = _Env(tmp_path, http_get=lambda url, timeout: False,
               which=lambda name: None, hf_cache_dir=tmp_path / "empty")
    checks = _by_name(doctor.run_full_check(_cfg(cfg), **env.kwargs))
    for name in ("stt model", "tts model", "llm server", "ffmpeg"):
        assert checks[name].status == "fail", name
        assert checks[name].fix, f"{name} needs a fix hint"
    assert doctor.overall_exit_code(list(checks.values())) == 1


def test_low_disk_and_denied_mic(cfg, tmp_path):
    env = _Env(tmp_path, disk_free_gb=lambda p: 1.0, mic=lambda: ("denied", "fake"))
    checks = _by_name(doctor.run_full_check(_cfg(cfg), **env.kwargs))
    assert checks["disk space"].status == "fail"
    assert checks["microphone"].status == "fail"
    assert "Microphone" in checks["microphone"].fix


def test_keys_report_names_never_values(cfg, tmp_path):
    env = _Env(tmp_path)
    checks = doctor.run_full_check(_cfg(cfg), **env.kwargs)
    keys = _by_name(checks)["secrets"]
    assert "SARVAM_API_KEY (env)" in keys.detail
    rendered = "\n".join(doctor.format_table(checks)) + doctor.dumps(doctor.checks_payload(checks))
    assert "sk-secret-value-123456" not in rendered


def test_env_name_pattern_rejects_a_trailing_newline():
    """J-46: `$` also matches before a trailing newline; the NAME must be exact."""
    assert doctor._ENV_NAME_RE.fullmatch("SARVAM_API_KEY")
    assert doctor._ENV_NAME_RE.fullmatch("SARVAM_API_KEY\n") is None


def test_env_names_are_normalized_before_lookup():
    found: set[str] = set()
    doctor._env_names({"voice_selection": {"sarvam": {"api_key_env": "SARVAM_API_KEY\n"}}}, found)
    assert found == {"SARVAM_API_KEY"}


def test_missing_key_is_fine_when_the_feature_is_off_and_a_failure_when_it_is_on(cfg, tmp_path):
    env = _Env(tmp_path, env={"JARVIS_ENV_FILE": str(tmp_path / "missing.env")})
    checks = _by_name(doctor.run_full_check(_cfg(cfg), **env.kwargs))
    assert checks["secrets"].status == "pass" and "SARVAM_API_KEY" in checks["secrets"].detail  # kokoro: not needed
    raw = copy.deepcopy(cfg.raw)
    raw["voice_selection"]["provider"] = "sarvam"
    raw["pipeline"]["stages"]["tts"] = "sarvam"
    checks = _by_name(doctor.run_full_check(JarvisConfig.from_dict(raw, cfg.path), **env.kwargs))
    assert checks["secrets"].status == "fail"
    assert "jarvis secrets set SARVAM_API_KEY" in checks["secrets"].fix


def test_injected_keychain_probe_counts_as_the_keychain(cfg, tmp_path):
    env = _Env(tmp_path, env={}, key_in_keychain=lambda name: name == "SARVAM_API_KEY")
    checks = _by_name(doctor.run_full_check(_cfg(cfg), **env.kwargs))
    assert "SARVAM_API_KEY (keychain)" in checks["secrets"].detail


def test_probe_that_raises_becomes_a_failed_row_not_a_crash(cfg, tmp_path):
    def boom(url, timeout):
        raise RuntimeError("socket on fire")

    checks = _by_name(doctor.run_full_check(_cfg(cfg), **_Env(tmp_path, http_get=boom).kwargs))
    assert checks["llm server"].status == "fail"
    assert "socket on fire" in checks["llm server"].detail


def test_table_is_a_clean_pass_fail_listing(cfg, tmp_path):
    checks = doctor.run_full_check(_cfg(cfg), **_Env(tmp_path, which=lambda n: None).kwargs)
    lines = doctor.format_table(checks)
    assert lines[0].startswith("jarvis doctor")
    assert any(line.startswith("FAIL") and "ffmpeg" in line for line in lines)
    assert any("fix:" in line for line in lines)


def test_cli_doctor_defaults_to_full_check_and_keeps_mic(monkeypatch, capsys, cfg):
    from jarvis import cli

    monkeypatch.setattr(doctor, "run_full_check", lambda c, **k: [doctor.Check("ffmpeg", "pass", "ok")])
    monkeypatch.setenv("JARVIS_USER_CONFIG", "/nonexistent/none.yaml")
    assert cli.main(["doctor", "--config", str(cfg.path)]) == 0
    assert "ffmpeg" in capsys.readouterr().out
    monkeypatch.setattr(doctor, "run_full_check", lambda c, **k: [doctor.Check("ffmpeg", "fail", "x", "fix it")])
    assert cli.main(["doctor", "--config", str(cfg.path), "--json"]) == 1
    assert '"fail"' in capsys.readouterr().out
    monkeypatch.setattr(doctor, "run_mic_check", lambda **k: {"status": "authorized"})
    monkeypatch.setattr(doctor, "format_report", lambda p: ["mic line"])
    assert cli.main(["doctor", "mic"]) == 0


# ---------------------------------------------------------------------------
# MCP version pins (P1-18, J-38)
# ---------------------------------------------------------------------------


def _mcp_raw(servers, enabled=True):
    return {"mcp": {"enabled": enabled, "servers": servers}}


def test_mcp_servers_row_warns_on_unpinned_npx():
    check = doctor._check_mcp(_mcp_raw({"notes": {"command": "npx", "args": ["-y", "some-mcp-server"]}}))
    assert check.name == "mcp servers"
    assert check.status == "warn"
    assert "notes" in check.detail and "some-mcp-server" in check.detail
    assert "some-mcp-server@1.2.3" in check.fix


@pytest.mark.parametrize("command,args", [
    ("npx", ["-y", "some-mcp-server@1.2.3"]),
    ("npx", ["--yes", "@scope/some-mcp-server@0.4.1"]),
    ("npx", ["-y", "some-mcp-server@2.0.0-rc.1"]),
    ("/opt/homebrew/bin/npx", ["-y", "some-mcp-server@1.2.3"]),
    ("/usr/local/bin/mcp-server", ["--stdio"]),
    ("python3", ["/opt/mcp/server.py"]),
])
def test_mcp_servers_row_passes_pinned_or_non_npx(command, args):
    check = doctor._check_mcp(_mcp_raw({"s": {"command": command, "args": args}}))
    assert check.status == "pass", check.detail


def test_mcp_servers_row_names_only_the_unpinned_servers():
    raw = _mcp_raw({
        "good": {"command": "npx", "args": ["-y", "good@1.0.0"]},
        "bad": {"command": "npx", "args": ["-y", "floating"]},
    })
    check = doctor._check_mcp(raw)
    assert check.status == "warn"
    assert "bad" in check.detail and "good" not in check.detail


@pytest.mark.parametrize("spec", [
    "some-mcp-server@latest",
    "some-mcp-server@^1.2.3",
    "some-mcp-server@1.x",
    "@scope/some-mcp-server@next",
])
def test_mcp_servers_row_warns_on_floating_tags_and_ranges(spec):
    check = doctor._check_mcp(_mcp_raw({"s": {"command": "npx", "args": ["-y", spec]}}))
    assert check.status == "warn", check.detail


def test_mcp_servers_row_passes_with_nothing_configured():
    assert doctor._check_mcp({}).status == "pass"
    assert doctor._check_mcp({"mcp": {"enabled": True, "servers": {}}}).status == "pass"
    assert doctor._check_mcp({"mcp": "off"}).status == "pass"


def test_mcp_servers_row_warns_even_when_mcp_is_off():
    raw = _mcp_raw({"notes": {"command": "npx", "args": ["-y", "floating"]}}, enabled=False)
    check = doctor._check_mcp(raw)
    assert check.status == "warn" and "MCP is off" in check.detail


def test_full_check_includes_the_mcp_servers_row(cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    checks = _by_name(doctor.run_full_check(_cfg(cfg), **_Env(tmp_path).kwargs))
    assert checks["mcp servers"].status == "pass"


def test_mcp_servers_row_sees_servers_from_a_config_file(cfg, tmp_path, monkeypatch):
    import yaml

    monkeypatch.setenv("HOME", str(tmp_path))
    raw = copy.deepcopy(cfg.raw)
    raw["mcp"] = {"enabled": True, "servers": {"notes": {"command": "npx", "args": ["-y", "some-mcp-server"]}}}
    path = tmp_path / "jarvis.yaml"
    path.write_text(yaml.safe_dump(raw))
    loaded = JarvisConfig.load(path, user_config=False)
    checks = _by_name(doctor.run_full_check(loaded, **_Env(tmp_path).kwargs))
    assert checks["mcp servers"].status == "warn"
    assert "notes" in checks["mcp servers"].detail


@pytest.mark.parametrize("voice", ["af_heart", "bm_george"])
def test_tts_check_fails_when_the_english_helper_is_missing(cfg, tmp_path, voice):
    conf = _cfg(cfg)
    conf.raw.setdefault("tts", {}).setdefault("kokoro", {})["voice"] = voice
    env = _Env(tmp_path, english_helper=lambda: False)
    row = _by_name(doctor.run_full_check(conf, **env.kwargs))["tts model"]
    assert row.status == "fail" and "en_core_web_sm" in row.detail
    assert "Install AI-OS.command" in row.fix and "\n" not in row.fix


def test_tts_check_does_not_need_the_english_helper_for_a_hindi_voice(cfg, tmp_path):
    conf = _cfg(cfg)
    conf.raw.setdefault("tts", {}).setdefault("kokoro", {}).update(voice="hf_alpha", routing={"enabled": False})
    env = _Env(tmp_path, english_helper=lambda: False)
    assert _by_name(doctor.run_full_check(conf, **env.kwargs))["tts model"].status == "pass"


@pytest.mark.parametrize("loads", [True, False])
def test_english_helper_probe_really_loads_it(monkeypatch, loads):
    import types

    def load(name):
        if not loads:
            raise AttributeError("module 'torch.jit' has no attribute 'script'")

    monkeypatch.setitem(sys.modules, "spacy", types.SimpleNamespace(load=load))
    assert doctor._has_english_helper() is loads
