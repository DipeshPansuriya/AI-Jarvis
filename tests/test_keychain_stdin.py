"""The Keychain write never puts the secret in argv (row 2397 follow-up).

`security add-generic-password -w VALUE` shows VALUE in `ps` to any same-user process. The writer now sends
`add-generic-password ... -X <hex>` on stdin of `security -i`. A fake runner stands in for /usr/bin/security;
the real Keychain is never touched (live behaviour UNVERIFIED).
"""

import subprocess

import pytest

from jarvis import keychain
from jarvis.keychain import SecurityKeychain

SECRET = "sk_zz-fake-value-0123456789"


class FakeSecurity:
    """Understands just enough of `security -i` and `find-generic-password -w` to round-trip a value."""

    def __init__(self, add_rc=0, add_err="", store=True):
        self.calls = []  # (argv, input)
        self.items = {}
        self.add_rc, self.add_err, self.store = add_rc, add_err, store

    def __call__(self, argv, **kw):
        self.calls.append((list(argv), kw.get("input")))
        if argv[1:] == ["-i"]:
            parts = kw["input"].split()
            assert parts[0] == "add-generic-password"
            if self.add_rc == 0 and self.store:
                svc, acct, hexed = parts[parts.index("-s") + 1], parts[parts.index("-a") + 1], parts[parts.index("-X") + 1]
                self.items[(svc, acct)] = bytes.fromhex(hexed).decode()
            return subprocess.CompletedProcess(argv, self.add_rc, "", self.add_err)
        if argv[1] == "find-generic-password":
            key = (argv[argv.index("-s") + 1], argv[argv.index("-a") + 1])
            if key in self.items:
                return subprocess.CompletedProcess(argv, 0, self.items[key] + "\n", "")
            return subprocess.CompletedProcess(argv, 44, "", "security: The specified item could not be found.")
        raise AssertionError(argv)


def test_add_sends_the_value_on_stdin_as_hex_never_in_argv():
    fake = FakeSecurity()
    kc = SecurityKeychain(runner=fake)
    kc.add("AI-OS", "FAL_KEY", SECRET)
    for argv, _ in fake.calls:
        assert not any(SECRET in a or SECRET.encode().hex() in a for a in argv)
    argv, stdin = fake.calls[0]
    assert argv == ["/usr/bin/security", "-i"]
    assert SECRET not in stdin  # not even in plain text on stdin
    assert stdin.endswith("\n") and "-w" not in stdin.split() and "-X" in stdin.split()
    assert "-U" in stdin.split() and "AI-OS" in stdin.split() and "FAL_KEY" in stdin.split()
    assert kc.get("AI-OS", "FAL_KEY") == SECRET


def test_add_reads_back_and_fails_loudly_when_nothing_was_stored():
    fake = FakeSecurity(store=False)  # security -i exits 0 but the item is not there
    with pytest.raises(keychain.KeychainError) as err:
        SecurityKeychain(runner=fake).add("AI-OS", "FAL_KEY", SECRET)
    assert SECRET not in str(err.value)


def test_add_failure_text_hides_the_value():
    fake = FakeSecurity(add_rc=1, add_err=f"security: bad thing near {SECRET}")
    with pytest.raises(keychain.KeychainError) as err:
        SecurityKeychain(runner=fake).add("AI-OS", "FAL_KEY", SECRET)
    assert SECRET not in str(err.value)


@pytest.mark.parametrize("bad", ["", "has\nnewline-value", "non-ascii-é-value", "ctrl\x01char"])
def test_values_that_cannot_be_written_safely_are_refused_without_running_security(bad):
    fake = FakeSecurity()
    with pytest.raises(keychain.KeychainError):
        SecurityKeychain(runner=fake).add("AI-OS", "FAL_KEY", bad)
    assert fake.calls == []


@pytest.mark.parametrize("service,account", [("AI OS", "FAL_KEY"), ("AI-OS", "A;B"), ("AI-OS", "-x"), ("AI-OS", "a\nb"), ("AI-OS", "")])
def test_service_and_account_are_validated_before_they_reach_stdin(service, account):
    fake = FakeSecurity()
    with pytest.raises(keychain.KeychainError):
        SecurityKeychain(runner=fake).add(service, account, SECRET)
    assert fake.calls == []


def test_values_with_quotes_spaces_and_dollar_survive_because_they_are_hex():
    fake = FakeSecurity()
    kc = SecurityKeychain(runner=fake)
    tricky = 'a "b" c\\d $e `f` \'g\' ;h'
    kc.add("AI-OS", "FAL_KEY", tricky)
    assert kc.get("AI-OS", "FAL_KEY") == tricky
    assert tricky not in fake.calls[0][1]
