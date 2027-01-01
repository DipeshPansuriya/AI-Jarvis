from jarvis.text_redact import REDACTED, redact_free_text


def test_known_token_shapes_are_redacted():
    text = "key sk-abcdefghijklmnop1234 gh=ghp_abcdefghijklmnopqrstuv AKIAABCDEFGHIJKLMNOP"
    out = redact_free_text(text)
    assert "sk-abcdef" not in out and "ghp_" not in out and "AKIA" not in out
    assert REDACTED in out


def test_key_value_pairs_and_bearer_and_private_key():
    out = redact_free_text("password = hunter2pass\nAuthorization: Bearer abcdefghijklmnopqrstuv\n"
                           "-----BEGIN PRIVATE KEY-----\nMIIabc\n-----END PRIVATE KEY-----")
    assert "hunter2pass" not in out and "abcdefghijklmnop" not in out and "MIIabc" not in out


def test_plain_text_untouched():
    assert redact_free_text("The bridge is open.") == "The bridge is open."


# ---- Lane E hardening (row 2357): N3 / N4 / NEW-01, hostile values ----
import json  # noqa: E402

import pytest  # noqa: E402

from jarvis.text_redact import redact_value, scrub  # noqa: E402

HOSTILE = [
    ("my api_key: sk-abcdefghijklmnop1234567890 please", "sk-abcdefghijklmnop"),
    ("password=hunter2hunter2", "hunter2hunter2"),
    ("Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123", "abcdefghijklmnopqrstuv"),
    ("bare sk-abcdefghijklmnopqrstuv1234 inside", "sk-abcdefghijklmnopqrstuv1234"),
    ("token=abcd1234efgh", "abcd1234efgh"),
    ("stripe sk_" + "live_4eC39HqLyjWDarjtT1zdp7dc", "4eC39HqLyjWDarjtT1zdp7dc"),
    ("google AIzaSyA-1234567890abcdefghijklmnopqrstuv", "AIzaSyA-1234567890"),
    ("hf_abcdefghijklmnopqrstuvwxyz012345", "hf_abcdefghijklmnop"),
    ("ghp_abcdefghijklmnopqrstuvwxyz0123456789", "ghp_abcdefghijklmnop"),
    ("slack xoxb-1234567890-abcdefghij", "xoxb-1234567890"),
    ("Authorization: Basic dXNlcjpwYXNzd29yZA==", "dXNlcjpwYXNzd29yZA"),
    ('passphrase: "correct horse battery staple"', "horse battery"),
    ("password='my secret phrase here'", "secret phrase"),
    ("my password is hunter2", "hunter2"),
    ("The passcode is 482913 ok", "482913"),
]


@pytest.mark.parametrize("text,secret", HOSTILE)
def test_hostile_secret_shapes_are_scrubbed(text, secret):
    out = scrub(text)
    assert secret not in out and REDACTED in out


def test_scrub_keeps_env_secret_and_plain_text():
    assert "topsecretvalue" not in scrub("the value is topsecretvalue", ["topsecretvalue"])
    assert scrub("Basic information about the bridge is open.") == "Basic information about the bridge is open."
    assert scrub("I like skateboarding and task-management") == "I like skateboarding and task-management"


def test_redact_value_walks_nested_trace_structures_and_stays_json():
    trace = [{"name": "t", "args": {"k": ["sk-abcdefghijklmnopqrstuv1234", 5]}, "n": None}]
    out = redact_value(trace)
    assert "sk-abcdef" not in json.dumps(out)
    assert out[0]["args"]["k"][1] == 5 and out[0]["n"] is None


# ---- lane X1 (row 2394): reviewer's hostile inputs, honest limits ----


@pytest.mark.parametrize("text,leak", [
    ("pass word: hunter2", "hunter2"),
    ("my pass word is hunter2x", "hunter2x"),
    ("Pass-Word = hunter2", "hunter2"),
    ("token=abc", "abc"),
    ("TOKEN: xyz", "xyz"),
    ("sk-\u200babcdefghijklmnopqrstuvwx", "abcdefghijkl"),          # zero-width split key
    ("gh\u200dp_abcdefghijklmnopqrstuvwxyz1234", "abcdefghijkl"),
    ("\uff53\uff4b-abcdefghijklmnopqrstuvwx", "abcdefghijkl"),     # fullwidth sk-
    ("api\u200b_key = abcdefgh12345", "abcdefgh12345"),
])
def test_review_row3_false_negatives_are_closed(text, leak):
    out = redact_free_text(text)
    assert leak not in out and REDACTED in out, out
    assert leak not in scrub(text)


def test_text_that_needed_no_redaction_keeps_its_exact_bytes():
    hindi = "\u0915\u094d\u200d\u0937 \u0928\u092e\u0938\u094d\u0924\u0947 \u2014 caf\u00e9 \uff21"
    assert redact_free_text(hindi) == hindi
    assert scrub(hindi) == hindi


def test_the_limits_are_stated_in_the_docstrings():
    from jarvis import text_redact as tr

    doc = (tr.__doc__ + tr.redact_free_text.__doc__ + tr.scrub.__doc__).lower()
    for word in ("best-effort", "not", "email", "base64"):
        assert word in doc
