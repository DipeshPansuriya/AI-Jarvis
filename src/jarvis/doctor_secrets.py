"""`jarvis doctor` checks for secrets (row 2397, lane K1). Names and states only, never values.

* ``secrets file``: the project ``.env`` (if there is one) is mode 600 and git-ignored.
* ``secrets``: every secret the config needs for a feature that is switched ON is set, in the
  environment, the Keychain or the project ``.env``; the ones for features that are off are listed as
  optional and never fail the check.

Wiring in doctor.py ``run_full_check`` (one line, inside the function so there is no import cycle)::

    from . import doctor_secrets
    ...
    probes += [("secrets file", lambda: doctor_secrets.check_env_file()),
               ("secrets", lambda: doctor_secrets.check_keys(raw))]

or simply ``out.extend(doctor_secrets.run_checks(raw))``; it replaces the older ``keys`` probe.
"""

from __future__ import annotations

from collections.abc import Mapping

from . import secrets
from .doctor_check import Check


def check_env_file(path=None, runner=None) -> Check:
    target = secrets.dotenv_path() if path is None else path
    try:
        problems = secrets.dotenv_problems(target, runner=runner)
    except Exception as exc:  # noqa: BLE001
        return Check("secrets file", "warn", f"could not inspect the project .env ({type(exc).__name__})")
    try:
        exists = target.exists()
    except OSError:
        exists = False
    if not exists:
        return Check("secrets file", "pass", "no project .env (secrets live in the Keychain or the environment)")
    kinds = {k for k, _ in problems}
    if "not_ignored" in kinds:
        msg = next(m for k, m in problems if k == "not_ignored")
        return Check("secrets file", "fail", "the project .env could be committed to git", msg)
    if "mode" in kinds:
        msg = next(m for k, m in problems if k == "mode")
        return Check("secrets file", "warn", "the project .env is readable by other users", msg)
    return Check("secrets file", "pass", "the project .env is mode 600 and git-ignored")


def _s(raw: Mapping, *path, default=None):
    node = raw
    for key in path:
        if not isinstance(node, Mapping):
            return default
        node = node.get(key)
    return default if node is None else node


def required_names(raw) -> dict[str, str]:
    """name -> why, for every secret a switched-on feature needs (from the config)."""
    raw = raw if isinstance(raw, Mapping) else {}
    need: dict[str, str] = {}
    if str(_s(raw, "voice_selection", "provider", default="")) == "sarvam" and _s(raw, "voice_selection", "sarvam", "enabled", default=True):
        need[str(_s(raw, "voice_selection", "sarvam", "api_key_env", default="SARVAM_API_KEY"))] = "voice.provider is sarvam"
    if _s(raw, "email", "enabled", default=False) and str(_s(raw, "email", "backend", default="")) == "imap":
        need[str(_s(raw, "email", "imap", "password_env", default="JARVIS_EMAIL_PASSWORD"))] = "email is on (imap)"
    if _s(raw, "media", "enabled", default=False) and str(_s(raw, "media", "backend", default="")) == "fal":
        env = _s(raw, "media", "api_key_env") or _s(raw, "media", "fal", "api_key_env") or "FAL_KEY"
        need[str(env)] = "media is on (fal)"
    if _s(raw, "channels", "telegram", "enabled", default=False) is True:
        need[str(_s(raw, "channels", "telegram", "token_env", default="TELEGRAM_BOT_TOKEN"))] = "the Telegram channel is on"
    return {k: v for k, v in need.items() if secrets.valid_name(k)}


def check_keys(raw=None, **resolver) -> Check:
    need = required_names(raw)
    names = secrets.export_names(raw)
    resolver.setdefault("env_file", None)
    present, optional, missing = [], [], []
    for name in names:
        source = secrets.where_is(name, **resolver)
        if source != "missing":
            present.append(f"{name} ({source})")
        elif name in need:
            missing.append(name)
        else:
            optional.append(name)
    detail = "set: " + (", ".join(present) or "none")
    if optional:
        detail += "; not set (that feature is off): " + ", ".join(optional)
    if missing:
        detail += "; MISSING for a feature that is on: " + ", ".join(f"{n} ({need[n]})" for n in missing)
        fix = "Run: " + "; ".join(f"jarvis secrets set {n}" for n in missing) + ". Names only are shown here, never values."
        return Check("secrets", "fail", detail, fix)
    return Check("secrets", "pass", detail)


def run_checks(raw=None, **resolver) -> list[Check]:
    out = []
    for name, probe in (("secrets file", check_env_file), ("secrets", lambda: check_keys(raw, **resolver))):
        try:
            out.append(probe())
        except Exception as exc:  # noqa: BLE001 - a probe that raises becomes a failed row, like doctor does
            out.append(Check(name, "fail", f"{type(exc).__name__}: {exc}", "Run `jarvis secrets list` and report the error"))
    return out
