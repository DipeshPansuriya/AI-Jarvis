"""The AI Agent allowlist: routing, target validation, execution, denials.

No display, no network, no real launches: ``agent._run`` is replaced so the
tests prove *which argv would run* and *what is refused*, never that a app
actually opened. The UI-level confirmation gate is tested in
tests/test_desktop_qt.py (Cancel must not execute; Run must).
"""

import pytest

from jarvis import agent, i18n


# -- catalog ----------------------------------------------------------------


def test_allowlist_is_exactly_the_six_documented_actions():
    assert [a.id for a in agent.ALLOWED] == [
        "launch_app",
        "open_url",
        "open_file",
        "system_status",
        "calendar_today",
        "email_unread",
    ]
    assert all(a.param in (None, "app", "url", "path") for a in agent.ALLOWED)


def test_every_allowed_and_disabled_action_has_localized_text():
    for language in ("en", "hi_en"):
        for action in agent.ALLOWED:
            for suffix in ("label", "what", "hint"):
                key = f"agent.action.{action.id}.{suffix}"
                assert key in i18n.STRINGS[language], key
                assert i18n.t(key, language) != key
        for _key, reason in agent.DISABLED:
            assert reason in i18n.STRINGS[language], reason
            assert i18n.t(reason, language) != reason


def test_disabled_actions_are_not_in_the_allowlist():
    ids = {action.id for action in agent.ALLOWED}
    for blocked, _reason in agent.DISABLED:
        assert blocked not in ids
    for forbidden in (
        "send_message",
        "send_email",
        "purchase",
        "change_permissions",
        "delete",
        "delete_file",
        "run_shell",
        "write_file",
    ):
        assert forbidden not in ids


# -- routing ----------------------------------------------------------------


@pytest.mark.parametrize(
    "text,action_id",
    [
        ("open Safari", "launch_app"),
        ("launch Spotify", "launch_app"),
        ("start Notes", "launch_app"),
        ("focus Terminal", "launch_app"),
        ("open https://example.com", "open_url"),
        ("open http://localhost:8000/docs", "open_url"),
        ("go to example.com", "open_url"),
        ("open /etc/hosts", "open_file"),
        ("open ~/Desktop/report.pdf", "open_file"),
        ("open the file notes.txt", "open_file"),
        ("show system status", "system_status"),
        ("how's the mac?", "system_status"),
        ("uptime", "system_status"),
        ("show today's calendar", "calendar_today"),
        ("what's on my calendar today", "calendar_today"),
        ("unread email", "email_unread"),
        ("how many unread emails", "email_unread"),
        ("any mail in my inbox", "email_unread"),
    ],
)
def test_route_allowlisted_intents(text, action_id):
    intent = agent.route(text)
    assert intent.kind == agent.ACTION
    assert intent.action_id == action_id, text


@pytest.mark.parametrize(
    "text,reason",
    [
        ("send an email to Bob", "agent.disabled.send_message"),
        ("text mom", "agent.disabled.send_message"),
        ("call me back", "agent.disabled.send_message"),
        ("buy milk", "agent.disabled.purchase"),
        ("order a coffee", "agent.disabled.purchase"),
        ("change permissions for Photos", "agent.disabled.permissions"),
        ("grant access to the microphone", "agent.disabled.permissions"),
        ("delete my file", "agent.disabled.delete"),
        ("remove that event", "agent.disabled.delete"),
        ("uninstall Slack", "agent.disabled.delete"),
        ("dance", "agent.unknown"),
        ("what's the weather", "agent.unknown"),
        ("", "agent.unknown"),
    ],
)
def test_route_denies_or_reports_unknown(text, reason):
    intent = agent.route(text)
    assert intent.kind in (agent.DENIED, agent.UNKNOWN), text
    assert intent.reason == reason, text
    assert intent.action_id == "", text


def test_deny_patterns_are_anchored_not_filename_matching():
    # A filename containing "delete" is an open, not a deletion request.
    intent = agent.route("open notes_delete_me.txt")
    assert intent.kind == agent.ACTION
    assert intent.action_id == "open_file"
    # ...but a leading delete verb still wins.
    assert agent.route("delete notes_delete_me.txt").kind == agent.DENIED


def test_route_handles_extra_whitespace_and_case():
    intent = agent.route("   OPEN   Safari  ")
    assert intent.action_id == "launch_app"
    assert intent.params["app"] == "Safari"


# -- target validation ------------------------------------------------------


def test_check_target_accepts_an_app_and_rejects_injection_shapes():
    ok, detail = agent.check_target("launch_app", {"app": "Safari"})
    assert ok is True and detail == ""
    for bad in ("", "  ", "-n", "a\nb", "a\tb", "x" * 400):
        ok, detail = agent.check_target("launch_app", {"app": bad})
        assert ok is False, bad
        assert detail


def test_check_target_only_allows_http_and_https_urls():
    ok, _ = agent.check_target("open_url", {"url": "https://example.com/a?b=c"})
    assert ok is True
    for url in ("file:///etc/passwd", "javascript:alert(1)", "ftp://x/y", "http://", ""):
        ok, detail = agent.check_target("open_url", {"url": url})
        assert ok is False, url
        assert detail


def test_check_target_requires_an_existing_regular_file(tmp_path):
    existing = tmp_path / "note.txt"
    existing.write_text("hi")
    ok, detail = agent.check_target("open_file", {"path": str(existing)})
    assert ok is True and detail == str(existing)
    ok, _ = agent.check_target("open_file", {"path": str(tmp_path / "missing.txt")})
    assert ok is False and "no such file" in _
    ok, _ = agent.check_target("open_file", {"path": str(tmp_path)})
    assert ok is False and "not a file" in _


def test_check_target_rejects_unknown_actions():
    ok, detail = agent.check_target("send_email", {"to": "x"})
    assert ok is False and detail == "unknown action"


# -- execution (no real processes) -----------------------------------------


def test_execute_builds_argument_lists_without_a_shell(monkeypatch):
    calls = []

    def fake_run(argv):
        calls.append(argv)
        return 0, ""

    monkeypatch.setattr(agent, "_run", fake_run)

    result = agent.execute("launch_app", {"app": "Safari"})
    assert result.ok is True
    assert calls[-1][-1] == "Safari"
    assert calls[-1][0] in ("open", "xdg-open")  # no shell, one target argument
    assert len(calls[-1]) == 3

    result = agent.execute("open_url", {"url": "https://example.com"})
    assert result.ok is True
    assert calls[-1][-1] == "https://example.com"

    result = agent.execute("open_file", {"path": "/etc/hosts"})
    assert result.ok is True
    assert calls[-1][-1] == "/etc/hosts"


def test_execute_refuses_unlisted_actions_and_invalid_targets(monkeypatch):
    def boom(_argv):
        raise AssertionError("must not run a disallowed action")

    monkeypatch.setattr(agent, "_run", boom)
    result = agent.execute("delete_file", {"path": "/tmp/x"})
    assert result.ok is False and "not an allowlisted action" in result.detail
    result = agent.execute("open_url", {"url": "file:///etc/passwd"})
    assert result.ok is False and "http" in result.detail


def test_execute_reports_failure_cleanly(monkeypatch):
    monkeypatch.setattr(agent, "_run", lambda argv: (127, "boom"))
    result = agent.execute("launch_app", {"app": "Nope"})
    assert result.ok is False
    assert "could not launch Nope" in result.detail


def test_execute_logged_writes_intent_and_outcome(monkeypatch):
    lines = []
    voice = []

    def fake_execute(action_id, params=None, **kwargs):
        return agent.Result(True, action_id, ("Safari launched",))

    monkeypatch.setattr(agent, "execute", fake_execute)
    agent.execute_logged(
        "launch_app",
        {"app": "Safari"},
        log=lines.append,
        voice_log=voice.append,
        config_path="config/jarvis.yaml",
    )
    assert any("action launch_app" in line for line in lines)
    assert any("launch_app ok" in line for line in lines)
    assert any("launch_app" in line for line in voice)


# -- read-only actions ------------------------------------------------------


def test_system_status_returns_lines_and_never_raises(monkeypatch):
    def fake_run(argv):
        return 0, {
            "uptime": "up 3 days",
            "df": "Filesystem Size Used Avail Use% Mounted\n/dev/sd0  460Gi 10Gi 400Gi 3% /",
            "pmset": "Now drawing from 'Power Adapter'\n -InternalBattery-0 87% charging",
            "ps": "/bin/zsh\n/usr/bin/python3\n",
        }.get(argv[0], "")

    monkeypatch.setattr(agent, "_run", fake_run)
    result = agent.execute("system_status")
    assert result.ok is True
    text = " ".join(result.lines)
    assert "uptime" in text and "disk /" in text and "battery" in text
    assert "running processes: 2" in text


def test_calendar_today_reports_when_disabled(monkeypatch, tmp_path):
    import jarvis.calendar as calendar_module

    monkeypatch.setattr(calendar_module, "build_calendar_backend", lambda cfg: None)
    result = agent.execute("calendar_today")
    assert result.ok is False
    assert "calendar is not enabled" in result.detail


def test_email_unread_reports_when_disabled(monkeypatch, tmp_path):
    import jarvis.mail as mail_module

    monkeypatch.setattr(mail_module, "build_email_backend", lambda cfg: None)
    result = agent.execute("email_unread")
    assert result.ok is False
    assert "email is not enabled" in result.detail
