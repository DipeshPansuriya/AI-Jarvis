"""Row 2385 W2 item 4: resolve a spoken app name against the running and installed apps (fake lists, no OS)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

from jarvis.desktop_control import (  # noqa: E402
    ActingLock, AppMatch, CommandResult, DesktopController, resolve_app,
)
from test_desktop_control_undo import RichRunner  # noqa: E402

RUNNING = ["Finder", "Safari", "Google Chrome", "Spotify"]
INSTALLED = ["Safari", "Google Chrome", "Chrome Remote Desktop", "Spotify", "Visual Studio Code", "Xcode",
             "Notes", "Notion", "WhatsApp", "System Settings", "Microsoft Word", "Mail", "Mailchimp Desktop"]


def names(m: AppMatch):
    return m.name, m.kind


# ---------- the matcher ----------


@pytest.mark.parametrize("spoken", ["safari", "SAFARI", "Safari", "  safari  ", "Safari.app", "s a f a r i"])
def test_exact_match_ignores_case_spacing_and_dot_app(spoken):
    assert names(resolve_app(spoken, RUNNING, INSTALLED)) == ("Safari", "exact")


def test_spacing_and_punctuation_are_ignored():
    assert names(resolve_app("visual studio code", RUNNING, INSTALLED)) == ("Visual Studio Code", "exact")
    assert names(resolve_app("visualstudiocode", RUNNING, INSTALLED)) == ("Visual Studio Code", "exact")
    assert names(resolve_app("Google-Chrome", RUNNING, INSTALLED)) == ("Google Chrome", "exact")


def test_exact_match_keeps_the_real_name_not_the_spoken_case():
    assert resolve_app("gOoGlE cHrOmE", RUNNING, INSTALLED).name == "Google Chrome"


def test_a_typo_resolves_to_the_one_close_app():
    m = resolve_app("safri", RUNNING, INSTALLED)
    assert names(m) == ("Safari", "fuzzy")


def test_a_partial_name_with_one_candidate_resolves():
    assert names(resolve_app("spotif", RUNNING, INSTALLED)) == ("Spotify", "fuzzy")
    assert names(resolve_app("whats", ["Finder"], INSTALLED)) == ("WhatsApp", "fuzzy")


def test_ambiguous_returns_candidates_instead_of_guessing():
    m = resolve_app("code", [], INSTALLED)
    assert m.kind == "ambiguous" and set(m.candidates) == {"Visual Studio Code", "Xcode"}
    assert m.name == ""
    m = resolve_app("not", [], INSTALLED)
    assert m.kind == "ambiguous" and set(m.candidates) == {"Notes", "Notion"}


def test_exact_beats_longer_names_that_start_with_it():
    assert names(resolve_app("mail", [], INSTALLED)) == ("Mail", "exact")


def test_one_running_candidate_wins_over_installed_ones():
    m = resolve_app("chrome", RUNNING, INSTALLED)
    assert names(m) == ("Google Chrome", "fuzzy")  # Chrome Remote Desktop is installed but not running


def test_two_running_candidates_stay_ambiguous():
    m = resolve_app("chrome", ["Google Chrome", "Chrome Remote Desktop"], INSTALLED)
    assert m.kind == "ambiguous"


def test_unknown_name_is_none_and_short_strings_never_fuzzy_match():
    assert resolve_app("blorptastic", RUNNING, INSTALLED).kind == "none"
    assert resolve_app("ab", RUNNING, INSTALLED).kind == "none"
    assert resolve_app("", RUNNING, INSTALLED).kind == "none"


def test_empty_pool_is_none_so_the_caller_can_try_the_given_name():
    assert resolve_app("Safari", [], []).kind == "none"


@pytest.mark.parametrize("spoken,expected", [
    ("सफारी", "Safari"), ("सफ़ारी", "Safari"), ("क्रोम", "Google Chrome"), ("गूगल क्रोम", "Google Chrome"),
    ("स्पॉटिफाई", "Spotify"), ("व्हाट्सएप", "WhatsApp"), ("वाट्सएप", "WhatsApp"), ("नोट्स", "Notes"),
    ("मेल", "Mail"), ("एक्सकोड", "Xcode"), ("सेटिंग्स", "System Settings"),
])
def test_hindi_transliterations_of_common_apps(spoken, expected):
    m = resolve_app(spoken, RUNNING, INSTALLED)
    assert m.name == expected and m.kind in ("exact", "alias")


def test_hindi_alias_without_the_app_in_the_lists_still_names_the_english_app():
    m = resolve_app("सफारी", [], [])
    assert names(m) == ("Safari", "alias")


def test_hinglish_spellings():
    for spoken in ("watsapp", "whatsap", "whats app"):
        assert resolve_app(spoken, ["Finder"], INSTALLED).name == "WhatsApp"


def test_match_records_what_was_spoken():
    assert resolve_app("सफारी", RUNNING, INSTALLED).spoken == "सफारी"


def test_pool_entries_with_odd_characters_are_never_offered():
    m = resolve_app("evil", [], ['Evil"; do shell script "id', "Evil App"])
    assert m.name == "Evil App" or m.kind in ("none", "fuzzy")
    assert '"' not in m.name and not any('"' in c for c in m.candidates)


# ---------- wired into the controller ----------


def make(running=("Finder", "Safari", "Google Chrome"), installed=INSTALLED):
    runner = RichRunner(running=running, front="Safari", windows=[("Safari", "Docs"), ("Google Chrome", "Tab")])
    c = DesktopController(runner, acting_lock=ActingLock(), sleep=lambda s: None, app_lister=lambda: list(installed))
    return c, runner


def test_open_app_resolves_a_hindi_name_to_the_real_app():
    c, runner = make(running=("Finder",))
    res = c.open_app("सफारी")
    assert res.ok, res.detail
    assert ["open", "-a", "Safari"] in runner.calls
    assert any("सफारी" in e and "Safari" in e for e in res.evidence)


def test_open_app_resolves_case_and_spacing():
    c, runner = make(running=("Finder",))
    c.open_app("google chrome")
    assert ["open", "-a", "Google Chrome"] in runner.calls
    c.open_app("visualstudiocode")
    assert ["open", "-a", "Visual Studio Code"] in runner.calls


def test_open_app_ambiguous_returns_candidates_and_launches_nothing():
    c, runner = make(running=("Finder",))
    res = c.open_app("code")
    assert res.ok is False and "Visual Studio Code" in res.detail and "Xcode" in res.detail
    assert set(res.data["candidates"]) == {"Visual Studio Code", "Xcode"}
    assert not any(call[:2] == ["open", "-a"] for call in runner.calls)


def test_open_app_unknown_name_still_goes_to_macos_to_say_not_found():
    c, runner = make(running=("Finder",))
    runner.launch_fails = True
    res = c.open_app("Blorptastic")
    assert res.ok is False
    assert ["open", "-a", "Blorptastic"] in runner.calls


def test_focus_window_resolves_a_running_app_name():
    c, runner = make()
    res = c.focus_window("chrome")
    assert any(call[0] == "osascript" and 'application "Google Chrome"' in call[2] for call in runner.calls)
    assert res.ok


def test_focus_ambiguous_does_not_touch_the_os():
    c, runner = make(running=("Finder", "Google Chrome", "Chrome Remote Desktop"))
    res = c.focus_window("chrome")
    assert res.ok is False and "Chrome Remote Desktop" in res.detail
    assert not any(call[0] == "osascript" and "activate" in call[2] for call in runner.calls)


def test_close_window_resolves_the_app_but_still_needs_confirmation():
    c, runner = make()
    res = c.close_window("सफारी", "Docs", confirmed=False)
    assert res.cancelled
    res = c.close_window("सफारी", "Docs", confirmed=True)
    assert res.ok and ("Safari", "Docs") not in runner.windows


def test_hostile_names_are_still_rejected_before_any_matching():
    c, runner = make()
    for bad in ('Safari"; do shell script "id', "-n", "../x", "Safari\nid", "a" * 90, "सफारी; rm"):
        assert c.open_app(bad).outcome == "failed", bad
        assert c.focus_window(bad).outcome == "failed", bad
    assert not any(call[:2] == ["open", "-a"] for call in runner.calls)


def test_resolve_app_is_public_for_tools():
    c, _ = make()
    m = c.resolve_app("क्रोम")
    assert m.name == "Google Chrome"


def test_running_list_unreadable_falls_back_to_the_given_name():
    def runner(argv, timeout=20.0):
        if argv[:2] == ["osascript", "-e"] and "every application process" in argv[2]:
            return CommandResult(list(argv), 1, stderr="not allowed")
        return CommandResult(list(argv), 0, "")

    c = DesktopController(runner, acting_lock=ActingLock(), sleep=lambda s: None, app_lister=lambda: [])
    assert c.resolve_app("Safari").name == "Safari"


# ---------- wave-1 review fixes (row 2395: rows 13 and the QA low finding) ----------

HELPERS = ["Code Helper", "Code Helper (Renderer)", "Code Helper (GPU)", "Google Chrome Helper",
           "Google Chrome Helper (Renderer)", "Slack Helper (Plugin)", "Safari Networking Renderer"]


def test_helper_processes_are_never_candidates():
    # QA: resolve_app('code', running=[Visual Studio Code, Xcode, Code Helper]) listed 'Code Helper'
    m = resolve_app("code", ["Visual Studio Code", "Xcode", "Code Helper"], [])
    assert "Code Helper" not in m.candidates
    assert set(m.candidates) == {"Visual Studio Code", "Xcode"}
    m = resolve_app("chrome", ["Google Chrome", *HELPERS], [])
    assert names(m) == ("Google Chrome", "fuzzy")  # the helpers no longer make it ambiguous
    for helper in HELPERS:
        assert resolve_app(helper, [helper], []).kind == "none", helper  # not even an exact match


def test_a_real_app_with_helper_like_words_in_the_middle_is_kept():
    m = resolve_app("gpu monitor", ["GPU Monitor", "Finder"], [])
    assert names(m) == ("GPU Monitor", "exact")


@pytest.mark.parametrize("verb", ["close", "quit", "close_window", "quit_app"])
def test_destructive_verbs_need_an_exact_or_alias_match(verb):
    assert names(resolve_app("safari", RUNNING, INSTALLED, verb=verb)) == ("Safari", "exact")
    assert names(resolve_app("सफारी", RUNNING, INSTALLED, verb=verb)) == ("Safari", "exact")
    assert names(resolve_app("सफारी", [], [], verb=verb)) == ("Safari", "alias")
    # 'chrome' is only a partial name: opening may guess, closing must ask
    m = resolve_app("chrome", RUNNING, INSTALLED, verb=verb)
    assert m.kind == "ambiguous" and m.name == "" and "Google Chrome" in m.candidates
    m = resolve_app("safri", RUNNING, INSTALLED, verb=verb)  # a typo is never enough to close something
    assert m.kind == "ambiguous" and m.name == ""


@pytest.mark.parametrize("verb", ["open", "focus", "focus_window", "open_app"])
def test_open_and_focus_keep_the_fuzzy_match(verb):
    assert names(resolve_app("chrome", RUNNING, INSTALLED, verb=verb)) == ("Google Chrome", "fuzzy")


def test_the_default_verb_is_the_old_fuzzy_behaviour():
    assert names(resolve_app("chrome", RUNNING, INSTALLED)) == ("Google Chrome", "fuzzy")


def test_close_window_with_a_partial_name_asks_instead_of_closing():
    c, runner = make()
    res = c.close_window("chrome", "Tab", confirmed=True)
    assert res.ok is False and "Google Chrome" in res.detail  # 'which one?'
    assert not any(call[0] == "osascript" and "close window" in call[2] for call in runner.calls)


def test_close_window_with_the_exact_name_still_works():
    c, runner = make()
    assert c.close_window("Google Chrome", "Tab", confirmed=True).ok
    assert ("Google Chrome", "Tab") not in runner.windows


def test_focus_window_with_a_partial_name_still_works_after_the_change():
    c, _ = make()
    assert c.focus_window("chrome").ok


def test_the_controller_never_lists_a_helper_as_a_running_candidate():
    c, _ = make(running=("Finder", "Visual Studio Code", "Xcode", "Code Helper"), installed=[])
    m = c.resolve_app("code")
    assert m.kind == "ambiguous" and "Code Helper" not in m.candidates
