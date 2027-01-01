#!/usr/bin/env python
"""Real, local, read-only browser smoke test (no LLM, no cloud, no API key).

Opens two public pages through the full guard (domain policy, caps, audit,
login-wall stop, injection flagging), extracts title + first paragraph, and
saves a screenshot per page under ~/.jarvis/browser/.

    python scripts/smoke_browser.py [--config config/jarvis.yaml] [--shots DIR]

Nothing is clicked, typed or submitted: the session is read-only and the
approval path is never exercised here.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis.browser_guard import build_browser_session  # noqa: E402
from jarvis.config import ConfigError, JarvisConfig  # noqa: E402

URLS = ("https://example.com", "https://www.wikipedia.org")
FORBIDDEN_IN_AUDIT = ("password", "secret", "apikey", "api_key", "authorization")


def first_paragraph(text: str, min_chars: int = 40) -> str:
    for line in (text or "").splitlines():
        line = line.strip()
        if len(line) >= min_chars:
            return line
    return (text or "").strip().replace("\n", " ")[:200]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Read-only public-site browser smoke")
    parser.add_argument("--config", default="config/jarvis.yaml")
    parser.add_argument("--shots", default="~/.jarvis/browser/shots")
    args = parser.parse_args(argv)

    try:
        cfg = JarvisConfig.load(args.config)
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    browser_cfg = cfg.browser_cfg()
    browser_cfg.update(
        {"enabled": True, "backend": "browser_use", "dry_run": True, "headless": True}
    )
    session = build_browser_session(browser_cfg)
    if session is None:
        print("error: browser section is disabled", file=sys.stderr)
        return 1

    shots = Path(args.shots).expanduser()
    started = time.perf_counter()
    failures = 0
    try:
        for url in URLS:
            page_start = time.perf_counter()
            try:
                page = session.open(url, intent="smoke: read-only public page")
            except Exception as e:  # noqa: BLE001 - smoke must report, not crash
                failures += 1
                print(f"FAIL {url}: {type(e).__name__}: {e}", file=sys.stderr)
                continue
            open_s = time.perf_counter() - page_start
            paragraph = first_paragraph(page.text)
            slug = url.split("//", 1)[-1].replace("/", "_").strip("_") or "page"
            try:
                shot = session.screenshot(shots / f"{slug}.png", intent="smoke screenshot")
            except Exception as e:  # noqa: BLE001
                failures += 1
                print(f"FAIL screenshot {url}: {e}", file=sys.stderr)
                shot = "(none)"
            print(f"url: {page.url}")
            print(f"title: {page.title or '(no title)'}")
            print(f"text_chars: {len(page.text)}  links: {len(page.links)}")
            print(f"open_s: {open_s:.2f}")
            print(f"first_paragraph: {paragraph[:300]}")
            print(f"screenshot: {shot}")
            print(f"injection_flags: {list(page.injection_flags) or 'none'}")
            print("-")
    finally:
        session.close()
    total_s = time.perf_counter() - started

    audit_path = session.audit.path
    entries = session.audit.entries()
    audit_text = audit_path.read_text() if audit_path and audit_path.exists() else ""
    leaks = [word for word in FORBIDDEN_IN_AUDIT if word in audit_text.lower()]
    print(f"total_s: {total_s:.2f}")
    print(f"audit_entries: {len(entries)}  audit_path: {audit_path}")
    for entry in entries[-6:]:
        print(f"audit: {entry.get('action')} | {entry.get('result')} | {entry.get('url')}")
    print(f"audit_secret_scan: {'CLEAN' if not leaks else 'LEAK: ' + ', '.join(leaks)}")
    return 0 if not failures and not leaks else 1


if __name__ == "__main__":
    raise SystemExit(main())
