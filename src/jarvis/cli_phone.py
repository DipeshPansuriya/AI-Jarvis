"""`jarvis phone pair|devices|revoke` (row 2368, Lane H4). Same shape as cli_mcp.py: ``COMMANDS``, ``register``, ``run``.

  jarvis phone pair [--name N] [--config F] [--json] [--no-qr]   one-time code (2 min, works once) + QR + the
                                                                 fingerprint to compare with the phone (mandatory)
  jarvis phone devices [--json]                                  paired phones (never shows tokens)
  jarvis phone revoke ID|NAME | --all                            end one or every session

The phone server itself runs inside `jarvis ui` when `phone.enabled: true` (default OFF, loopback only).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from . import phone
from .config import ConfigError, JarvisConfig

COMMANDS = frozenset({"phone"})


def _fmt_ts(value: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(value or 0)))


def _cmd_pair(args) -> int:
    cfg = phone.PhoneConfig.from_raw(JarvisConfig.load(args.config).raw)
    for problem in cfg.problems:
        print(f"warning: {problem}", file=sys.stderr)
    if not cfg.enabled:
        print("error: the phone dashboard is OFF; set phone.enabled: true in the config first", file=sys.stderr)
        return 1
    try:
        payload = phone.pairing_payload(cfg, name=args.name)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    fp = payload["fingerprint"]
    print(f"Pair a phone as {payload['name']!r}. The code works once and expires in {payload['ttl_s'] // 60} minutes.")
    print(f"Open this on the phone (scan the QR with its camera):\n  {payload['url']}")
    print()
    print("COMPARE THIS with the phone screen (pairing does not finish until you tap 'They match'):")
    print(f"    {payload['fingerprint_short']}")
    print("Tap 'They match' only if all six groups are identical. If they differ, stop: do not pair.")
    print("Full SHA-256 (your browser's certificate details show the same): " + ":".join(fp[i : i + 2] for i in range(0, 64, 2)))
    print()
    if not payload["lan"]:
        print(
            "Note: phone.allow_lan is false, so the server listens on loopback only (127.0.0.1) and a phone "
            "cannot reach it yet. LAN access stays off until the security review passes."
        )
    if not args.no_qr:
        art = phone.qr_text(payload["url"])
        if art:
            print(art)
        else:
            print("(QR not shown: install the optional package with  pip install 'jarvis[phone]'  or type the URL.)")
    print("Start the server with:  jarvis ui   (the phone server runs inside it while phone.enabled is true)")
    return 0


def _effective_expiry(row: dict) -> float:
    """The earlier of the hard maximum age and the idle limit (the phone must pair again then)."""
    return min(float(row["expires"]), float(row.get("idle_expires") or row["expires"]))


def _cmd_devices(args) -> int:
    rows = phone.PhoneStore().list_devices()
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    if not rows:
        print("No paired phones.")
        return 0
    print(f"{'ID':<10} {'NAME':<24} {'PAIRED':<17} {'EXPIRES':<17} LAST SEEN")
    for r in rows:
        print(f"{r['id']:<10} {r['name']:<24} {_fmt_ts(r['created']):<17} {_fmt_ts(_effective_expiry(r)):<17} {_fmt_ts(r['last_seen'])}")
    return 0


def _cmd_revoke(args) -> int:
    store = phone.PhoneStore()
    if args.all:
        count = store.revoke_all()
        print(f"Revoked {count} phone(s).")
        return 0
    count = store.revoke(args.target)
    if not count:
        print(f"error: no paired phone matches {args.target!r} (see `jarvis phone devices`)", file=sys.stderr)
        return 1
    print(f"Revoked {count} phone(s).")
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("phone", help="phone dashboard: pair a phone (QR), list devices, revoke (default OFF)")
    phone_sub = parser.add_subparsers(dest="phone_cmd", required=True)
    pair = phone_sub.add_parser("pair", help="make a one-time pairing code and QR (valid 2 minutes, works once)")
    pair.add_argument("--config", default="config/jarvis.yaml")
    pair.add_argument("--name", default="phone", help="device name shown in `devices` (set here, not by the phone)")
    pair.add_argument("--json", action="store_true")
    pair.add_argument("--no-qr", action="store_true")
    dev = phone_sub.add_parser("devices", help="list paired phones (no tokens are ever shown)")
    dev.add_argument("--json", action="store_true")
    rev = phone_sub.add_parser("revoke", help="end one phone's session (by id or name) or all of them")
    group = rev.add_mutually_exclusive_group(required=True)
    group.add_argument("target", nargs="?", help="device id or name")
    group.add_argument("--all", action="store_true")


def run(args: argparse.Namespace) -> int:
    try:
        return {"pair": _cmd_pair, "devices": _cmd_devices, "revoke": _cmd_revoke}[args.phone_cmd](args)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    """Standalone: ``python -m jarvis.cli_phone pair``."""
    parser = argparse.ArgumentParser(prog="jarvis")
    sub = parser.add_subparsers(dest="cmd", required=True)
    register(sub)
    return run(parser.parse_args(["phone", *(argv if argv is not None else sys.argv[1:])]))


if __name__ == "__main__":
    raise SystemExit(main())
