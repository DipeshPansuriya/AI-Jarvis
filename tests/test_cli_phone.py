"""Row 2368 H4: `jarvis phone pair|devices|revoke` through the real cli.main entry point."""

import json
import os
from pathlib import Path

import pytest

from jarvis import cli, phone


_FP = "ab" * 32


def _redeem(store, cid, code, now=None, **kwargs):
    """What the phone page does: hello, the person confirms the short fingerprint, then complete."""
    store.server_proof(cid, "n" * 16, _FP, now=now)
    store.confirm(cid, code, phone.short_fingerprint(_FP), _FP, now=now)
    return store.redeem(cid, code, now=now, **kwargs)

CONFIG = str(Path(__file__).resolve().parents[1] / "config" / "jarvis.yaml")


@pytest.fixture()
def home(tmp_path, monkeypatch):
    user = tmp_path / "user.yaml"
    user.write_text("phone:\n  enabled: true\n  port: 28743\n")
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(user))
    monkeypatch.setenv(phone.PHONE_DIR_ENV, str(tmp_path / "phone"))
    return tmp_path


def test_shipped_config_has_phone_off_and_lan_off():
    from jarvis.config import JarvisConfig

    cfg = phone.PhoneConfig.from_raw(JarvisConfig.load(CONFIG, user_config=False).raw)
    assert cfg.enabled is False and cfg.allow_lan is False and cfg.problems == ()
    text = Path(CONFIG).read_text()
    assert "security review pending" in text


def test_phone_help_is_registered(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["phone", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "pair" in out and "devices" in out and "revoke" in out


def test_pair_refuses_when_phone_is_off(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "none.yaml"))
    monkeypatch.setenv(phone.PHONE_DIR_ENV, str(tmp_path / "phone"))
    assert cli.main(["phone", "pair", "--config", CONFIG]) == 1
    assert "phone.enabled" in capsys.readouterr().err
    assert not (tmp_path / "phone" / "tls").exists()  # nothing created while OFF


def test_pair_json_makes_a_working_one_time_code(home, capsys):
    assert cli.main(["phone", "pair", "--config", CONFIG, "--name", "My Phone", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["url"].startswith("https://127.0.0.1:28743/phone#cid=")
    assert data["ttl_s"] == 120 and data["lan"] is False
    store = phone.PhoneStore()
    token, dev = _redeem(store, data["cid"], data["code"])
    assert dev["name"] == "My Phone"
    with pytest.raises(phone.PairError):
        _redeem(store, data["cid"], data["code"])


def test_pair_prints_url_fingerprint_expiry_and_loopback_note(home, capsys):
    assert cli.main(["phone", "pair", "--config", CONFIG, "--no-qr"]) == 0
    out = capsys.readouterr().out
    assert "https://127.0.0.1:28743/phone#cid=" in out
    assert "2 minutes" in out and "once" in out
    assert "loopback" in out  # tells the user this cannot reach a phone yet


def test_pair_draws_a_qr_when_package_is_installed(home, capsys):
    pytest.importorskip("qrcode")
    assert cli.main(["phone", "pair", "--config", CONFIG]) == 0
    out = capsys.readouterr().out
    assert "█" in out or "▀" in out or "▄" in out  # block characters


def test_pair_without_qrcode_package_still_prints_the_url(home, capsys, monkeypatch):
    monkeypatch.setattr(phone, "qr_text", lambda url: None)
    assert cli.main(["phone", "pair", "--config", CONFIG]) == 0
    out = capsys.readouterr().out
    assert "https://127.0.0.1:28743/phone#cid=" in out and "jarvis[phone]" in out


def test_devices_lists_without_secrets_and_revoke_works(home, capsys):
    store = phone.PhoneStore()
    toks = []
    for name in ("alpha", "beta"):
        cid, code = store.create_code(name)
        toks.append(_redeem(store, cid, code)[0])
    assert cli.main(["phone", "devices"]) == 0
    out = capsys.readouterr().out
    assert "alpha" in out and "beta" in out
    assert all(t.split(".", 1)[1] not in out for t in toks)
    assert cli.main(["phone", "devices", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["name"] for r in rows] == ["alpha", "beta"] and "token_hash" not in json.dumps(rows)
    assert cli.main(["phone", "revoke", "alpha"]) == 0
    assert store.verify_token(toks[0]) is None and store.verify_token(toks[1]) is not None
    assert cli.main(["phone", "revoke", "nobody"]) == 1
    assert cli.main(["phone", "revoke", "--all"]) == 0
    assert store.verify_token(toks[1]) is None


def test_revoke_needs_a_target(home, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["phone", "revoke"])
    assert exc.value.code != 0


def test_other_commands_unaffected(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["mcp", "--help"])
    assert exc.value.code == 0


# ---- row 2378 Lane P ---------------------------------------------------------------------------


def test_pair_output_shows_the_short_fingerprint_to_compare(home, capsys):
    assert cli.main(["phone", "pair", "--config", CONFIG, "--no-qr"]) == 0
    out = capsys.readouterr().out
    import re

    groups = re.search(r"COMPARE THIS.*\n\s+((?:[0-9a-f]{4} ){5}[0-9a-f]{4})\n", out)
    assert groups, out
    assert "They match" in out and "do not pair" in out
    full = re.search(r"Full SHA-256.*: ((?:[0-9a-f]{2}:){31}[0-9a-f]{2})", out)
    assert full and full.group(1).replace(":", "").startswith(groups.group(1).replace(" ", ""))


def test_pair_json_carries_the_short_fingerprint(home, capsys):
    assert cli.main(["phone", "pair", "--config", CONFIG, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["fingerprint_short"] == phone.short_fingerprint(data["fingerprint"])
    assert data["fingerprint"].startswith(data["fingerprint_short"].replace(" ", ""))


def test_devices_shows_the_idle_expiry_when_it_comes_first(home, capsys):
    store = phone.PhoneStore()
    cid, code = store.create_code("idle phone")
    _redeem(store, cid, code, ttl_s=30 * 86400, idle_s=2 * 86400)
    row = store.list_devices()[0]
    assert row["idle_expires"] < row["expires"]
    from jarvis import cli_phone

    assert cli_phone._effective_expiry(row) == row["idle_expires"]
    assert cli.main(["phone", "devices"]) == 0
    assert "idle phone" in capsys.readouterr().out
