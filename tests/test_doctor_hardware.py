"""P3-14 (C-OJ-11): hardware-aware first-run advice in doctor.

Every probe is fake: RAM/disk come from the test, no sysctl, no download and no
real `~/.jarvis` read. The estimates are this app's own model table.
"""

import copy
import json

import pytest

from jarvis import doctor, doctor_hardware
from jarvis.config import JarvisConfig


def raw_with_flag(cfg, flag=True):
    raw = copy.deepcopy(cfg.raw)
    raw.setdefault("doctor", {})["hardware_advice"] = flag
    return raw


def run_check(cfg, *, flag=True, stats=(16.0, 100.0), tmp_path):
    raw = raw_with_flag(cfg, flag)
    return doctor.run_full_check(
        JarvisConfig.from_dict(raw, cfg.path),
        mic=lambda: ("authorized", "test"),
        http_get=lambda url, timeout: True,
        which=lambda name: "/usr/bin/" + name,
        disk_free_gb=lambda path: 100.0,
        hf_cache_dir=tmp_path,
        env={},
        key_in_keychain=lambda name: False,
        hardware_stats=stats,
    )


def by_name(checks):
    return {check.name: check for check in checks}


# ---------- the flag ----------


def test_the_shipped_config_ships_the_advice_off(shipped_cfg):
    assert shipped_cfg.raw["doctor"]["hardware_advice"] is False
    assert doctor_hardware.advice_enabled(shipped_cfg.raw) is False


def test_the_flag_accepts_a_quoted_true_but_not_a_mapping():
    assert doctor_hardware.advice_enabled({"doctor": {"hardware_advice": "true"}}) is True
    assert doctor_hardware.advice_enabled({"doctor": {"hardware_advice": {"x": 1}}}) is False
    assert doctor_hardware.advice_enabled({}) is False


# ---------- download estimate ----------


def test_the_shipped_models_estimate_is_the_sum_of_its_parts(shipped_cfg):
    estimate = doctor_hardware.estimate_download(shipped_cfg.raw)
    parts = dict(estimate.parts)
    assert parts["faster-whisper small"] == doctor_hardware.WHISPER_DOWNLOAD_MB["small"]
    assert parts["Kokoro"] == doctor_hardware.KOKORO_DOWNLOAD_MB
    assert parts["wake word"] == doctor_hardware.WAKE_WORD_DOWNLOAD_MB
    assert estimate.total_mb == sum(parts.values())
    assert estimate.total_mb == 818
    assert estimate.unknown == ()


def test_the_estimate_skips_stages_this_config_does_not_use(shipped_cfg):
    raw = copy.deepcopy(shipped_cfg.raw)
    raw["pipeline"]["stages"]["stt"] = "sarvam"
    raw["pipeline"]["stages"]["tts"] = "sarvam"
    raw["wake"]["wake_word"]["enabled"] = False
    estimate = doctor_hardware.estimate_download(raw)
    assert estimate.total_mb == 0
    assert estimate.parts == ()


def test_whisper_sizes_are_ordered_and_are_our_own_table():
    sizes = doctor_hardware.WHISPER_DOWNLOAD_MB
    assert sizes["tiny"] < sizes["base"] < sizes["small"] < sizes["medium"] < sizes["large-v3"]
    names = [tier.name for tier in doctor_hardware.PROFILE_TIERS]
    assert len(names) == len(set(names))
    assert names == ["quality", "balanced", "light", "minimal"]
    for tier in doctor_hardware.PROFILE_TIERS:
        assert tier.stt_model in sizes


def test_an_unknown_model_is_named_instead_of_silently_counted(shipped_cfg):
    raw = copy.deepcopy(shipped_cfg.raw)
    raw["stt"]["faster_whisper"]["model"] = "distil-large-v3"
    estimate = doctor_hardware.estimate_download(raw)
    assert estimate.parts  # Kokoro and wake still counted
    assert any("distil-large-v3" in item for item in estimate.unknown)


# ---------- profile suggestion ----------


@pytest.mark.parametrize(
    "ram_gb,expected",
    [
        (64.0, "quality"),
        (32.0, "quality"),
        (31.9, "balanced"),
        (16.0, "balanced"),
        (15.9, "light"),
        (8.0, "light"),
        (7.9, "minimal"),
        (4.0, "minimal"),
        (None, "balanced"),
    ],
)
def test_the_suggested_profile_follows_ram(ram_gb, expected):
    assert doctor_hardware.suggest_tier(ram_gb).name == expected


def test_every_tier_names_a_model_from_the_estimate_table():
    for tier in doctor_hardware.PROFILE_TIERS:
        assert tier.stt_model in doctor_hardware.WHISPER_DOWNLOAD_MB
        assert tier.note


@pytest.mark.parametrize("gib,expected", [(8, 8.0), (16, 16.0), (24, 24.0), (32, 32.0)])
def test_ram_is_reported_in_the_size_apple_sells(gib, expected):
    assert doctor_hardware.total_ram_gb(read_bytes=lambda: gib * 1024 ** 3) == expected


def test_an_unreadable_ram_probe_is_none_not_zero():
    assert doctor_hardware.total_ram_gb(read_bytes=lambda: None) is None
    assert doctor_hardware.total_ram_gb(read_bytes=lambda: 0) is None


def test_the_ram_tiers_match_apple_sizes():
    assert doctor_hardware.suggest_tier(doctor_hardware.total_ram_gb(read_bytes=lambda: 8 * 1024 ** 3)).name == "light"
    assert doctor_hardware.suggest_tier(doctor_hardware.total_ram_gb(read_bytes=lambda: 16 * 1024 ** 3)).name == "balanced"


# ---------- advice rows ----------


def test_a_fitting_machine_passes_and_names_ram_disk_and_download(shipped_cfg):
    advice = doctor_hardware.advise(shipped_cfg.raw, ram_gb=16.0, free_disk_gb=100.0)
    assert advice.status == "pass"
    assert "16.0 GB RAM" in advice.detail
    assert "100.0 GB free" in advice.detail
    assert "818 MB" in advice.detail
    assert "suggested profile: balanced (small)" in advice.detail
    assert advice.suggested_llm_profile == "splash"
    assert advice.fix == ""


def test_low_ram_warns_and_names_a_lighter_model(shipped_cfg):
    advice = doctor_hardware.advise(shipped_cfg.raw, ram_gb=6.0, free_disk_gb=100.0)
    assert advice.status == "warn"
    assert advice.suggested_profile == "minimal"
    assert advice.suggested_stt_model == "tiny"
    assert "stt.faster_whisper.model" in advice.fix
    assert "tiny" in advice.fix


def test_below_the_floor_fails(shipped_cfg):
    advice = doctor_hardware.advise(shipped_cfg.raw, ram_gb=3.0, free_disk_gb=100.0)
    assert advice.status == "fail"
    assert "floor" in advice.fix


def test_too_little_disk_fails_with_the_number(shipped_cfg):
    advice = doctor_hardware.advise(shipped_cfg.raw, ram_gb=16.0, free_disk_gb=0.5)
    assert advice.status == "fail"
    assert "free at least 2.8 GB" in advice.fix


def test_disk_just_above_the_estimate_only_warns(shipped_cfg):
    advice = doctor_hardware.advise(shipped_cfg.raw, ram_gb=16.0, free_disk_gb=3.0)
    assert advice.status == "warn"
    assert "only 3.0 GB free" in advice.fix


def test_unknown_ram_is_a_warning_not_a_crash(shipped_cfg):
    advice = doctor_hardware.advise(shipped_cfg.raw, ram_gb=None, free_disk_gb=100.0)
    assert advice.status == "warn"
    assert "RAM unknown" in advice.detail
    assert "sysctl" in advice.fix
    assert advice.suggested_profile == "balanced"


def test_splash_is_swapped_for_ollama_below_16gb(shipped_cfg):
    low = doctor_hardware.advise(shipped_cfg.raw, ram_gb=8.0, free_disk_gb=100.0)
    assert low.suggested_llm_profile == "ollama"
    assert "Splash" in low.fix
    roomy = doctor_hardware.advise(shipped_cfg.raw, ram_gb=16.0, free_disk_gb=100.0)
    assert roomy.suggested_llm_profile == "splash"


def test_the_advice_is_json_serializable(shipped_cfg):
    payload = doctor_hardware.advise(shipped_cfg.raw, ram_gb=8.0, free_disk_gb=12.5).to_dict()
    assert json.loads(json.dumps(payload))["suggested_profile"] == "light"
    assert payload["ram_gb"] == 8.0
    assert payload["estimated_download_mb"] == 818


# ---------- doctor wiring ----------


def test_no_hardware_row_while_the_flag_is_off(shipped_cfg, tmp_path):
    checks = by_name(run_check(shipped_cfg, flag=False, tmp_path=tmp_path))
    assert "hardware" not in checks


def test_the_hardware_row_appears_when_the_flag_is_on(shipped_cfg, tmp_path):
    checks = by_name(run_check(shipped_cfg, flag=True, stats=(16.0, 100.0), tmp_path=tmp_path))
    row = checks["hardware"]
    assert row.status == "pass"
    assert "16.0 GB RAM" in row.detail
    assert "818 MB" in row.detail
    assert "balanced" in row.detail


def test_the_hardware_row_carries_the_fix_for_a_low_ram_machine(shipped_cfg, tmp_path):
    checks = by_name(run_check(shipped_cfg, flag=True, stats=(6.0, 100.0), tmp_path=tmp_path))
    row = checks["hardware"]
    assert row.status == "warn"
    assert "tiny" in row.fix


def test_a_missing_ram_probe_does_not_fail_the_doctor_run(shipped_cfg, tmp_path):
    checks = by_name(run_check(shipped_cfg, flag=True, stats=(None, 100.0), tmp_path=tmp_path))
    assert checks["hardware"].status == "warn"
    assert "RAM unknown" in checks["hardware"].detail


def test_the_row_formats_like_every_other_check(shipped_cfg, tmp_path):
    checks = run_check(shipped_cfg, flag=True, stats=(16.0, 100.0), tmp_path=tmp_path)
    table = "\n".join(doctor.format_table(checks))
    assert "PASS  hardware" in table
    payload = doctor.checks_payload(checks)
    assert any(check["name"] == "hardware" for check in payload["checks"])
