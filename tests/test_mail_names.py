"""J-47: mail account and password-env names must match exactly.

The patterns used to end in `$`, which also matches before a trailing newline.
Pure validation only: no IMAP connection, no credentials.
"""

import pytest

from jarvis import mail
from jarvis.mail import MailConfigError, mail_account_from_mapping


def _account(**over):
    item = {
        "name": "work",
        "backend": "imap",
        "imap": {
            "host": "imap.example.com",
            "username": "user@example.com",
            "password_env": "MAIL_PASS_WORK",
        },
    }
    item.update(over)
    return item


def test_account_and_env_patterns_reject_a_trailing_newline():
    assert mail.ACCOUNT_NAME_RE.fullmatch("work.2")
    assert mail.ACCOUNT_NAME_RE.fullmatch("work.2\n") is None
    assert mail.ENV_NAME_RE.fullmatch("MAIL_PASS_WORK")
    assert mail.ENV_NAME_RE.fullmatch("MAIL_PASS_WORK\n") is None


def test_a_newline_inside_a_name_is_still_rejected():
    with pytest.raises(MailConfigError, match="account name"):
        mail_account_from_mapping(_account(name="work\nadmin"))
    imap = {**_account()["imap"], "password_env": "MAIL\nPASS"}
    with pytest.raises(MailConfigError, match="password_env"):
        mail_account_from_mapping(_account(imap=imap))


def test_the_mapping_trims_a_trailing_newline_before_the_check():
    """The value is stripped first, so no newline can survive into the account."""
    imap = {**_account()["imap"], "password_env": "MAIL_PASS_WORK\n"}
    account = mail_account_from_mapping(_account(name="work\n", imap=imap))
    assert account.name == "work"
    assert account.password_env == "MAIL_PASS_WORK"


def test_channel_env_name_pattern_rejects_a_trailing_newline():
    """J-50: `channels/base.py` carried the same `$` pattern."""
    from jarvis.channels import base as channels_base

    assert channels_base._ENV_NAME.fullmatch("TG_BOT_TOKEN")
    assert channels_base._ENV_NAME.fullmatch("TG_BOT_TOKEN\n") is None
