"""Row 2417 (lane S2): R7 trailing-newline names, R8 hex/base64 scrub, R21 .env parser and lock. Fakes and temp paths only."""

import base64
import fcntl
import os
import subprocess
import threading
import time

import pytest

from jarvis import keychain, secrets, settings, update


# -- R7: `$` accepted a trailing newline; names go on the stdin of `security -i` -----------------------------------

@pytest.mark.parametrize("bad", ["FOO\n", "ACCT\n", "A B", "", "1ABC", "A\nB", "A\r"])
def test_secret_names_use_fullmatch(bad):
    assert not secrets.valid_name(bad)


def test_valid_names_still_pass():
    assert secrets.valid_name("FAL_KEY") and secrets.valid_name("_x9")


def test_keychain_add_refuses_a_newline_in_service_or_account():
    calls = []

    def runner(argv, **kw):
        calls.append((argv, kw))
        return subprocess.CompletedProcess(argv, 0, "", "")

    store = keychain.SecurityKeychain(runner=runner)
    for service, account in (("AI-OS", "ACCT\n"), ("AI-OS\n", "ACCT"), ("AI-OS", "ACCT\nadd-generic-password -s x")):
        with pytest.raises(keychain.KeychainError):
            store.add(service, account, "abcdefgh12345678")
    assert calls == []  # nothing reached the (fake) security binary


def test_settings_env_name_and_update_refs_use_fullmatch():
    assert settings.ENV_NAME_RE.fullmatch("FOO\n") is None and settings.ENV_NAME_RE.fullmatch("FOO")
    assert update._valid_refs("origin\n", "main") and update._valid_refs("origin", "main\n")
    assert update._valid_refs("origin", "main") == ""


# -- R8: scrub the hex (both cases) and base64 forms -------------------------------------------------------------

SECRET = "sk-Test_Value-1234567890"


def forms():
    raw = SECRET.encode()
    return [raw.hex(), raw.hex().upper(), base64.b64encode(raw).decode(), base64.urlsafe_b64encode(raw).decode(),
            base64.b64encode(raw).decode().rstrip("=")]


@pytest.mark.parametrize("form", forms())
def test_keychain_failure_text_hides_every_encoding(form):
    proc = subprocess.CompletedProcess(["security"], 1, "", f"could not add -X {form} and plain {SECRET}")
    err = keychain.SecurityKeychain._failure(proc, "add-generic-password", SECRET)
    assert SECRET not in str(err) and form not in str(err) and "***" in str(err)


def test_security_i_echoing_the_hex_command_never_reaches_the_error():
    seen = {}

    def runner(argv, **kw):
        seen["cmd"] = kw.get("input", "")
        if argv[1:2] == ["-i"]:
            return subprocess.CompletedProcess(argv, 1, "", f"security: bad command: {seen['cmd']}")
        return subprocess.CompletedProcess(argv, 44, "", "could not be found")

    with pytest.raises(keychain.KeychainError) as caught:
        keychain.SecurityKeychain(runner=runner).add("AI-OS", "FAL_KEY", SECRET)
    text = str(caught.value)
    assert SECRET not in text and SECRET.encode().hex() not in text and SECRET.encode().hex().upper() not in text


def test_scrub_text_removes_hex_and_base64_too():
    for form in forms():
        out = secrets.scrub_text(f"leak {form} end", SECRET)
        assert form not in out and secrets.REDACTED in out


def test_cli_set_failure_prints_no_encoded_secret(capsys, tmp_path):
    from jarvis import cli_secrets

    class Boom:
        def add(self, service, account, password):
            raise keychain.KeychainError(f"security failed -X {password.encode().hex().upper()} / {password.encode().hex()}")

        def contains(self, *a):
            return False

    code = cli_secrets.main(["secrets", "set", "FAL_KEY"], backend=Boom(), env_file=str(tmp_path / ".env"),
                            environ={}, read_value=lambda prompt: SECRET)
    out = capsys.readouterr()
    assert code == 1
    for text in (out.err, out.out):
        assert SECRET.encode().hex().upper() not in text and SECRET.encode().hex() not in text and SECRET not in text


# -- R21: .env parser --------------------------------------------------------------------------------------------

def parse(text, tmp_path):
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return secrets.read_dotenv(path)


def test_export_with_a_tab_is_the_plain_key(tmp_path):
    assert parse("export\tKEY=1\nexport   OTHER=2\n", tmp_path) == {"KEY": "1", "OTHER": "2"}


def test_escaped_double_quotes_survive(tmp_path):
    assert parse('A="a\\"b"\nB="x\\\\y"\n', tmp_path) == {"A": 'a"b', "B": "x\\y"}


def test_single_quotes_are_literal(tmp_path):
    assert parse("A='a\\b'\nB='it said \"hi\"'\n", tmp_path) == {"A": "a\\b", "B": 'it said "hi"'}


def test_multiline_quoted_value_is_kept_whole(tmp_path):
    got = parse('PEM="-----BEGIN KEY-----\nabc\ndef\n-----END KEY-----"\nNEXT=ok\n', tmp_path)
    assert got["PEM"] == "-----BEGIN KEY-----\nabc\ndef\n-----END KEY-----" and got["NEXT"] == "ok"


def test_unclosed_quote_does_not_swallow_the_file(tmp_path):
    got = parse('BAD="never closed\nGOOD=1\n', tmp_path)
    assert got["GOOD"] == "1"


def test_comments_blank_lines_and_inline_comments(tmp_path):
    text = "# KEY=hidden\n\n   # indented\nA=1 # note\nB='2 # kept' # note\nC=\"3\"   # note\nD=a#b\n"
    assert parse(text, tmp_path) == {"A": "1", "B": "2 # kept", "C": "3", "D": "a#b"}


def test_crlf_files(tmp_path):
    path = tmp_path / ".env"
    path.write_bytes(b"A=1\r\nB='two'\r\nC=\"x\r\ny\"\r\n")
    assert secrets.read_dotenv(path) == {"A": "1", "B": "two", "C": "x\ny"}


def test_bad_key_names_are_skipped(tmp_path):
    assert parse("1BAD=x\nA-B=y\nGOOD=z\n", tmp_path) == {"GOOD": "z"}


def test_write_keeps_a_multiline_value_and_replaces_by_name(tmp_path):
    path = tmp_path / ".env"
    path.write_text('PEM="line1\nline2"\nA=old\n# note\nA=dup\n', encoding="utf-8")
    secrets.write_dotenv("A", "new", path)
    text = path.read_text()
    assert text == 'PEM="line1\nline2"\nA=new\n# note\n'
    assert secrets.read_dotenv(path) == {"PEM": "line1\nline2", "A": "new"}
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    secrets.write_dotenv("PEM", "single", path)
    assert path.read_text() == "PEM=single\nA=new\n# note\n"


def test_remove_drops_the_whole_multiline_entry(tmp_path):
    path = tmp_path / ".env"
    path.write_text('PEM="a\nb"\nA=1\n', encoding="utf-8")
    assert secrets.remove_dotenv("PEM", path) is True
    assert path.read_text() == "A=1\n"
    assert secrets.remove_dotenv("PEM", path) is False


def test_written_values_read_back(tmp_path):
    path = tmp_path / ".env"
    for value in ["plain", "has space", "it's", 'say "hi"', "back\\slash", "# not a comment", "a b # c"]:
        secrets.write_dotenv("V", value, path)
        assert secrets.read_dotenv(path)["V"] == value


def test_write_waits_for_the_lock_and_never_loses_an_update(tmp_path):
    path = tmp_path / ".env"
    path.write_text("A=1\n")
    lock = path.with_name(".env.lock")  # the sidecar lock file
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    done = threading.Event()

    def writer():
        secrets.write_dotenv("B", "2", path)
        done.set()

    thread = threading.Thread(target=writer)
    thread.start()
    assert not done.wait(0.4)  # blocked by our lock
    assert path.read_text() == "A=1\n"
    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)
    assert done.wait(5)
    thread.join()
    assert secrets.read_dotenv(path) == {"A": "1", "B": "2"}


def test_many_writers_lose_nothing(tmp_path):
    path = tmp_path / ".env"
    names = [f"KEY_{i}" for i in range(12)]
    errors = []

    def writer(name):
        try:
            for round_ in range(5):
                secrets.write_dotenv(name, f"v{round_}", path)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(n,)) for n in names]
    deadline = time.monotonic() + 30
    for t in threads:
        t.start()
    for t in threads:
        t.join(max(0.1, deadline - time.monotonic()))
    assert not errors
    assert secrets.read_dotenv(path) == {n: "v4" for n in names}
