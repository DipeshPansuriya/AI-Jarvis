from jarvis.pronunciation import PronunciationTable


def test_whole_word_replacement_is_case_sensitive():
    table = PronunciationTable({"SQL": "sequel", "macOS": "mac O S"})
    assert table.apply("Run the SQL query on macOS.") == "Run the sequel query on mac O S."


def test_does_not_touch_substrings():
    table = PronunciationTable({"AI": "A I"})
    assert table.apply("MAIL said AI is here") == "MAIL said A I is here"


def test_longest_key_wins():
    table = PronunciationTable({"AI": "A I", "AI-OS": "A I O S"})
    assert table.apply("Open AI-OS now") == "Open A I O S now"


def test_empty_table_is_identity():
    assert PronunciationTable({}).apply("Hello") == "Hello"
    assert PronunciationTable(None).apply("Hello") == "Hello"


def test_from_config_reads_overrides_and_enabled_flag():
    cfg = {"voice": {"pronunciation": {"enabled": True, "overrides": {"Kokoro": "Ko-ko-ro"}}}}
    assert PronunciationTable.from_config(cfg).apply("Kokoro speaks") == "Ko-ko-ro speaks"
    cfg["voice"]["pronunciation"]["enabled"] = False
    assert PronunciationTable.from_config(cfg).apply("Kokoro speaks") == "Kokoro speaks"
    assert PronunciationTable.from_config({}).apply("x") == "x"


def test_bad_entries_are_skipped_not_fatal():
    table = PronunciationTable({"": "x", "ok": None, 5: "five", "good": "better"})
    assert table.apply("good ok") == "better ok"
