"""Row 2400 lane K4: are the local model server and voice models the pinned ones? Offline, never downloads."""

import json

import pytest

from jarvis import cli, doctor_updates as du

OLLAMA = {"stage": "ollama_native", "base_url": "http://localhost:11434", "model": "qwen3:8b"}
SPLASH = {"stage": "openai_compatible", "base_url": "http://127.0.0.1:8000/v1", "model": "unsloth/Qwen4-35B"}


def raw(profile, active="p", pins=None, whisper="small"):
    return {"llm": {"active_profile": active, "profiles": {active: profile}},
            "update": {"pins": pins or {}},
            "stt": {"faster_whisper": {"model": whisper}},
            "tts": {"kokoro": {"model_repo": "hexgrad/Kokoro-82M"}}}


def fetcher(table):
    def fetch(url, timeout):
        for key, value in table.items():
            if url.endswith(key):
                return value
        return None
    return fetch


def by_name(checks):
    return {c.name: c for c in checks}


def test_compare_versions():
    assert du.compare_versions("0.13.0", "0.12.9") == 1
    assert du.compare_versions("0.9", "0.10") == -1
    assert du.compare_versions("v1.2.3", "1.2.3") == 0
    assert du.compare_versions("garbage", "1.0") is None


def test_ollama_older_than_pin_is_newer_available(tmp_path):
    f = fetcher({"/api/version": {"version": "0.12.0"}, "/api/tags": {"models": [{"name": "qwen3:8b"}]}})
    c = by_name(du.run(raw(OLLAMA, pins={"ollama": "0.13.0"}), fetch_json=f, hf_cache_dir=tmp_path))
    assert c["llm server"].status == "newer_available" and "0.12.0" in c["llm server"].detail and "0.13.0" in c["llm server"].detail
    assert c["llm model"].status == "current"


def test_ollama_current_and_newer_than_pin(tmp_path):
    f = fetcher({"/api/version": {"version": "0.13.0"}, "/api/tags": {"models": []}})
    assert by_name(du.run(raw(OLLAMA, pins={"ollama": "0.13.0"}), fetch_json=f, hf_cache_dir=tmp_path))["llm server"].status == "current"
    f = fetcher({"/api/version": {"version": "0.14.1"}, "/api/tags": {"models": []}})
    assert by_name(du.run(raw(OLLAMA, pins={"ollama": "0.13.0"}), fetch_json=f, hf_cache_dir=tmp_path))["llm server"].status == "newer_than_pin"


def test_no_pin_means_unknown_not_a_guess(tmp_path):
    f = fetcher({"/api/version": {"version": "0.12.0"}, "/api/tags": {"models": []}})
    c = by_name(du.run(raw(OLLAMA), fetch_json=f, hf_cache_dir=tmp_path))
    assert c["llm server"].status == "unknown" and "0.12.0" in c["llm server"].detail


def test_model_missing_from_server_list(tmp_path):
    f = fetcher({"/api/version": {"version": "0.13.0"}, "/api/tags": {"models": [{"name": "other:1b"}]}})
    c = by_name(du.run(raw(OLLAMA, pins={"ollama": "0.13.0"}), fetch_json=f, hf_cache_dir=tmp_path))
    assert c["llm model"].status == "missing" and "qwen3:8b" in c["llm model"].detail


def test_server_not_running(tmp_path):
    c = by_name(du.run(raw(OLLAMA), fetch_json=lambda u, t: None, hf_cache_dir=tmp_path))
    assert c["llm server"].status == "not_running"


def test_openai_compatible_server_lists_models(tmp_path):
    f = fetcher({"/v1/models": {"data": [{"id": "unsloth/Qwen4-35B"}]}})
    c = by_name(du.run(raw(SPLASH), fetch_json=f, hf_cache_dir=tmp_path))
    assert c["llm server"].status == "unknown" and c["llm model"].status == "current"


def test_only_loopback_servers_are_probed(tmp_path):
    calls = []
    remote = {"stage": "openai_compatible", "base_url": "https://api.example.com/v1", "model": "x"}
    c = by_name(du.run(raw(remote), fetch_json=lambda u, t: calls.append(u), hf_cache_dir=tmp_path))
    assert calls == [] and c["llm server"].status == "skipped"


def make_hf(tmp_path, repo, sha):
    d = tmp_path / ("models--" + repo.replace("/", "--"))
    (d / "refs").mkdir(parents=True)
    (d / "refs" / "main").write_text(sha + "\n")
    (d / "snapshots" / sha).mkdir(parents=True)


def test_voice_models_compare_cached_revision_to_pin(tmp_path):
    make_hf(tmp_path, "hexgrad/Kokoro-82M", "aaa111")
    make_hf(tmp_path, "Systran/faster-whisper-small", "bbb222")
    pins = {"kokoro_revision": "aaa111", "whisper_revision": "zzz999"}
    c = by_name(du.run(raw(OLLAMA, pins=pins), fetch_json=lambda u, t: None, hf_cache_dir=tmp_path))
    assert c["voice model (tts)"].status == "current"
    assert c["speech model (stt)"].status == "differs" and "bbb222" in c["speech model (stt)"].detail
    assert c["speech model (stt)"].status != "newer_available"  # offline we cannot say which is newer


def test_voice_model_not_downloaded_and_unpinned(tmp_path):
    c = by_name(du.run(raw(OLLAMA), fetch_json=lambda u, t: None, hf_cache_dir=tmp_path))
    assert c["voice model (tts)"].status == "not_downloaded"
    make_hf(tmp_path, "hexgrad/Kokoro-82M", "aaa111")
    c = by_name(du.run(raw(OLLAMA), fetch_json=lambda u, t: None, hf_cache_dir=tmp_path))
    assert c["voice model (tts)"].status == "unknown" and "aaa111" in c["voice model (tts)"].detail


def test_nothing_is_downloaded_or_written(tmp_path, monkeypatch):
    import urllib.request

    def boom(*a, **k):
        raise AssertionError("network used")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    cache = tmp_path / "cache"
    cache.mkdir()
    du.run(raw(OLLAMA), fetch_json=lambda u, t: None, hf_cache_dir=cache)
    assert list(cache.iterdir()) == []


def test_a_broken_probe_becomes_a_row_not_a_crash(tmp_path):
    def bad(url, timeout):
        raise RuntimeError("boom")

    c = by_name(du.run(raw(OLLAMA), fetch_json=bad, hf_cache_dir=tmp_path))
    assert c["llm server"].status == "not_running"


def test_cli_env_json(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "none.yaml"))
    monkeypatch.setattr(du, "_fetch_json", lambda url, timeout: None)
    monkeypatch.setattr(du, "_hf_cache", lambda: tmp_path)
    import yaml

    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump(raw(OLLAMA)))
    assert cli.main(["update", "env", "--config", str(cfg), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert {c["name"] for c in data["checks"]} >= {"llm server", "voice model (tts)"} and "downloaded nothing" in data["note"].lower()
    assert cli.main(["update", "env", "--config", str(cfg)]) == 0
    assert "llm server" in capsys.readouterr().out
