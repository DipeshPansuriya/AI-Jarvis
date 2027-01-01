"""Browser boundary (ADR phase 3, WP4a): one read-only interface, guard-gated.

Two adapters:

- `BrowserBackend` (ABC): `open(url) -> Page`, `extract(page, selector)`,
  `screenshot(page, path)`. Read-only by construction: no click/type/
  submit methods exist here. State-changing actions are an **opt-in
  `perform()` capability** that the guard layer calls only after explicit
  confirmation (same discipline as calendar's read-only interface).
- `FakeBrowserBackend`: deterministic fixture pages for tests and
  `browser.backend: fake`.
- `RealBrowserBackend`: browser-use 1.0.12 (MIT) driving a local Chrome/
  Chromium over raw CDP through the bundled `browser-harness` daemon
  (MIT). No LLM, no Browser Use Cloud, no API key: the adapter only uses
  the navigation/extraction helpers (`new_tab`, `goto_url`, `js`,
  `capture_screenshot`). A dedicated profile dir, headless by default,
  timeouts and text/link caps from config. Telemetry is forced off
  (`ANONYMIZED_TELEMETRY=false`, `BH_TELEMETRY=0`) before the import.
  Nothing here imports a browser library at module import time.

Domain policy, caps, audit, prompt-injection flagging, login-wall stops,
dry-run, and the approval flow all live in `browser_guard.py`; this
module never decides whether an action is allowed.

Page text is untrusted data (ADR §4/§7). `Page` carries
`injection_flags` from the shared scanner, and `rendered_text()` marks
the text as data before it enters LLM context. Page content cannot
change policy: the guard never reads `Page.text` to make a decision.
"""

import asyncio
import base64
import contextlib
import importlib.util
import io
import json
import os
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from .untrusted import mark_untrusted, scan_for_injection

DEFAULT_TEXT_CHAR_LIMIT = 4000
DEFAULT_PROFILE_DIR = "~/.jarvis/browser/profile"
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_TEXT_CHARS = 200_000
DEFAULT_MAX_LINKS = 100

# 1x1 transparent PNG, used by the fake backend for screenshot tests.
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


class BrowserError(RuntimeError):
    pass


@dataclass(frozen=True)
class PageLink:
    text: str
    href: str


@dataclass(frozen=True)
class Page:
    """One opened page. Frozen: page content can never mutate session state."""

    url: str
    title: str = ""
    text: str = ""
    links: tuple[PageLink, ...] = ()
    backend: str = ""
    injection_flags: tuple[str, ...] = ()
    # Addresses the browser actually connected to for the document(s) of this
    # page, when the backend can see them (DNS-rebinding re-check in the guard).
    peer_ips: tuple[str, ...] = field(default=(), compare=False)
    # Optional element map used by the fake backend's selector support.
    elements: tuple[tuple[str, str], ...] = field(default=(), repr=False, compare=False)

    def __post_init__(self):
        parts = urlsplit(str(self.url or ""))
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"Page.url must be an http(s) URL, got {self.url!r}")
        object.__setattr__(self, "links", tuple(self.links))
        object.__setattr__(self, "injection_flags", tuple(self.injection_flags))
        object.__setattr__(self, "peer_ips", tuple(self.peer_ips))
        object.__setattr__(self, "elements", tuple(self.elements))

    def element(self, selector: str) -> str | None:
        for key, value in self.elements:
            if key == selector:
                return value
        return None

    def rendered_text(self, char_limit: int = DEFAULT_TEXT_CHAR_LIMIT) -> str:
        """Text bounded and marked as untrusted data for LLM context."""
        body = self.text or ""
        limit = max(1, int(char_limit))
        if len(body) > limit:
            body = body[:limit].rstrip() + f"…[truncated {len(self.text) - limit} chars]"
        return mark_untrusted(body, self.injection_flags)

    def summary_line(self) -> str:
        return f"{self.title or '(no title)'} <{self.url}> — {len(self.text)} chars, {len(self.links)} links"


class BrowserBackend(ABC):
    """Read-only browser interface. No click/type/submit methods exist here."""

    name = "abstract"
    read_only = True

    @abstractmethod
    def open(self, url: str) -> Page:
        """Open a URL and return title, text and links (no interaction)."""

    @abstractmethod
    def extract(self, page: Page, selector: str | None = None) -> str:
        """Return text from the page, optionally narrowed by a selector."""

    @abstractmethod
    def screenshot(self, page: Page, path: str | Path) -> Path:
        """Save a screenshot to `path` and return it."""

    def available(self) -> bool:
        return True

    def close(self) -> None:
        """Optional cleanup hook; no-op for stateless backends."""


def _links_from_rows(rows) -> tuple[PageLink, ...]:
    out = []
    for row in rows or []:
        if isinstance(row, PageLink):
            out.append(row)
        elif isinstance(row, dict):
            out.append(PageLink(text=str(row.get("text") or ""), href=str(row.get("href") or "")))
        elif isinstance(row, (tuple, list)) and len(row) == 2:
            out.append(PageLink(text=str(row[0]), href=str(row[1])))
        else:
            raise BrowserError(f"invalid link fixture: {row!r}")
    return tuple(out)


class FakeBrowserBackend(BrowserBackend):
    """Deterministic fixture pages. Used by tests and `browser.backend: fake`."""

    name = "fake"
    read_only = True

    def __init__(self, pages: dict[str, dict] | None = None, screenshot_bytes: bytes | None = None):
        self._pages: dict[str, dict] = {}
        for url, page in (pages or {}).items():
            self.add_page(url, **(page or {}))
        self._screenshot_bytes = screenshot_bytes or _TINY_PNG
        self.performed: list[dict] = []  # opt-in action capability, guard-gated

    def add_page(
        self,
        url: str,
        title: str = "",
        text: str = "",
        links=None,
        elements: dict[str, str] | None = None,
    ) -> None:
        self._pages[str(url)] = {
            "title": str(title or ""),
            "text": str(text or ""),
            "links": _links_from_rows(links),
            "elements": {str(k): str(v) for k, v in (elements or {}).items()},
        }

    def urls(self) -> list[str]:
        return sorted(self._pages)

    def _lookup(self, url: str) -> tuple[str, dict]:
        key = str(url or "").strip()
        if key in self._pages:
            return key, self._pages[key]
        alternate = key.rstrip("/") if key.endswith("/") else key + "/"
        if alternate in self._pages:
            return alternate, self._pages[alternate]
        raise BrowserError(
            f"fake browser has no page for {key!r}; known pages: {self.urls()}"
        )

    def open(self, url: str) -> Page:
        key, page = self._lookup(url)
        links = page["links"]
        return Page(
            url=key,
            title=page["title"],
            text=page["text"],
            links=links,
            backend=self.name,
            injection_flags=tuple(scan_for_injection(page["text"])),
            elements=tuple(sorted(page["elements"].items())),
        )

    def extract(self, page: Page, selector: str | None = None) -> str:
        if not selector:
            return page.text
        if selector.startswith("text:"):
            needle = selector[len("text:"):].strip().casefold()
            if not needle:
                raise BrowserError("text: selector needs a search term")
            lines = [
                line.strip()
                for line in (page.text or "").splitlines()
                if needle in line.casefold()
            ]
            return "\n".join(line for line in lines if line)
        found = page.element(selector)
        if found is not None:
            return found
        raise BrowserError(
            f"fake backend has no element {selector!r} on {page.url}; fixtures can "
            f"define elements or use a text:<substring> selector"
        )

    def screenshot(self, page: Page, path: str | Path) -> Path:
        dest = Path(path).expanduser()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self._screenshot_bytes)
        return dest

    # -- opt-in action capability (guard-gated; NOT part of the ABC) ------

    def perform(self, action: str, page: Page, target: str = "", text: str = "") -> str:
        """Record a confirmed action. Only the guard layer calls this."""
        self.performed.append(
            {"action": action, "url": page.url, "target": target, "chars": len(text or "")}
        )
        if action == "type":
            return f"typed {len(text or '')} characters into {target or 'the page'} on {page.url} (fake)"
        return f"{action} {target or ''} on {page.url} (fake)".replace("  ", " ").strip()


class _HarnessDriver:
    """Sync façade over browser-use 1.0 + browser-harness (local, no LLM).

    browser-use 1.0 drives Chrome over raw CDP through the `browser-harness`
    daemon. Its agent layer needs a model; the navigation helpers do not:
    `new_tab` / `goto_url` / `js` / `capture_screenshot` are plain functions.
    This class starts `Browser("chromium")` on a dedicated profile dir from a
    private event-loop thread and then calls those helpers directly. It never
    constructs an `Agent`, never talks to Browser Use Cloud, and forces both
    telemetry switches off before the import.
    """

    _TELEMETRY_ENV = {"ANONYMIZED_TELEMETRY": "false", "BH_TELEMETRY": "0"}
    _INSTALL_HINT = (
        "browser automation needs browser-use (MIT), which is not installed in this "
        "venv. Install the extra with: uv pip install --python .venv/bin/python "
        "'browser-use==1.0.12' (or uv sync --all-extras on a fresh checkout), or set "
        "browser.backend: fake to keep the boundary offline."
    )

    def __init__(
        self,
        profile_dir: str = DEFAULT_PROFILE_DIR,
        headless: bool = True,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
        max_links: int = DEFAULT_MAX_LINKS,
        chrome_path: str | None = None,
        modules: dict | None = None,
    ):
        self.profile_dir = str(Path(profile_dir).expanduser())
        self.headless = bool(headless)
        self.timeout_s = max(1.0, float(timeout_s))
        self.max_text_chars = max(1000, int(max_text_chars))
        self.max_links = max(0, int(max_links))
        self.chrome_path = str(chrome_path) if chrome_path else None
        self._modules = modules  # test seam: {"browser_use": module, "helpers": module}
        self._helpers = None
        self._browser = None
        self._loop = None
        self._thread = None
        self._tab = None
        self._tabs: dict[str, str] = {}

    # -- lifecycle --------------------------------------------------------

    def available(self) -> bool:
        if self._modules is not None:
            return bool(self._modules.get("browser_use") and self._modules.get("helpers"))
        try:
            return importlib.util.find_spec("browser_use") is not None
        except (ImportError, ValueError):
            return False

    def _load(self) -> tuple:
        if self._modules is not None:
            browser_use = self._modules.get("browser_use")
            helpers = self._modules.get("helpers")
            if browser_use is None or helpers is None:
                raise BrowserError(self._INSTALL_HINT)
            return browser_use, helpers
        # Local only: no telemetry, no cloud, no API key. Set before the import
        # because both libraries read these at import/first-use time.
        for key, value in self._TELEMETRY_ENV.items():
            os.environ[key] = value
        try:
            import browser_use  # noqa: F401  (MIT)
            from browser_harness import helpers  # noqa: F401  (MIT)
        except ImportError as e:
            raise BrowserError(self._INSTALL_HINT) from e
        return browser_use, helpers

    def _loop_main(self) -> None:
        assert self._loop is not None
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _await(self, coro, timeout_s: float):
        loop = self._loop
        if loop is None:
            raise BrowserError("browser event loop is not running")
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        try:
            return future.result(timeout=timeout_s)
        except TimeoutError:
            future.cancel()
            raise BrowserError(f"browser operation timed out after {timeout_s:g}s")

    def start(self) -> None:
        if self._browser is not None:
            return
        browser_use, helpers = self._load()
        profile = Path(self.profile_dir)
        try:
            profile.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise BrowserError(
                f"cannot create the dedicated browser profile dir {profile}: {e}"
            ) from e
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop_main, name="jarvis-browser", daemon=True
        )
        self._thread.start()
        try:
            options = {"headless": self.headless, "user_data_dir": str(profile)}
            if self.chrome_path:
                options["executable_path"] = self.chrome_path
            browser = browser_use.Browser("chromium", **options)
            env = self._await(browser.start(), self.timeout_s + 15)
        except BrowserError:
            self._teardown()
            raise
        except Exception as e:  # missing Chrome, a locked profile, a daemon error
            self._teardown()
            raise BrowserError(
                f"could not start the local browser (Chrome/Chromium, "
                f"profile {profile}): {e}"
            ) from e
        self._browser = browser
        self._helpers = helpers
        self._helpers.use_browser(env.get("BU_NAME") or "default")

    def _teardown(self) -> None:
        self._browser = None
        self._helpers = None
        self._tab = None
        self._tabs.clear()
        loop, thread = self._loop, self._thread
        self._loop = self._thread = None
        if loop is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(loop.stop)
            if thread is not None:
                thread.join(timeout=5)
            with contextlib.suppress(RuntimeError):
                loop.close()

    def close(self) -> None:
        browser = self._browser
        if browser is not None and self._loop is not None:
            with contextlib.suppress(Exception):
                self._await(browser.stop(), self.timeout_s + 10)
        self._teardown()

    # -- helpers ----------------------------------------------------------

    def _require(self):
        if self._browser is None or self._helpers is None:
            self.start()
        return self._helpers

    def _tab_for(self, page_url: str) -> str:
        tab = self._tabs.get(str(page_url or "")) or self._tab
        if not tab:
            raise BrowserError("no browser tab is open; call open() first")
        return tab

    def _js(self, expression: str, tab: str | None = None):
        helpers = self._require()
        try:
            return helpers.js(expression, target_id=tab) if tab else helpers.js(expression)
        except RuntimeError as e:
            raise BrowserError(f"page script failed: {e}") from e

    @staticmethod
    def _json(blob) -> object:
        if isinstance(blob, (dict, list)):
            return blob
        try:
            return json.loads(str(blob or ""))
        except (TypeError, ValueError):
            return None

    # -- read path --------------------------------------------------------

    def open(self, url: str) -> dict:
        helpers = self._require()
        try:
            # One tab per opened page, so a later screenshot/extract of an
            # earlier page shows that page, not whatever replaced it. The
            # guard's max_pages cap bounds how many tabs a session can open.
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                tab = helpers.new_tab()
            self._tab = tab
            self._drain_events(helpers)  # drop stale events; only this navigation's remain
            navigation = helpers.goto_url(url)
            if isinstance(navigation, dict) and navigation.get("errorText"):
                raise BrowserError(
                    f"navigation to {url} failed: {navigation['errorText']}"
                )
            helpers.wait_for_load(self.timeout_s)
            peer_ips = self._peer_ips(helpers)
            info = helpers.page_info()
        except BrowserError:
            raise
        except RuntimeError as e:
            raise BrowserError(f"could not open {url}: {e}") from e
        if not isinstance(info, dict) or "dialog" in info:
            raise BrowserError(
                f"{url} opened a native browser dialog; Jarvis will not dismiss it "
                f"(it could confirm something). Close it yourself and retry."
            )
        final_url = str(info.get("url") or url)
        title = str(info.get("title") or "")
        if final_url.startswith("chrome-error:"):
            raise BrowserError(f"navigation to {url} ended on a Chrome error page")
        text = self._js("document.body ? document.body.innerText : ''")
        text = str(text or "")
        if len(text) > self.max_text_chars:
            extra = len(text) - self.max_text_chars
            text = text[: self.max_text_chars].rstrip() + f"…[truncated {extra} chars]"
        links_blob = self._js(self._links_js())
        rows = self._json(links_blob) or []
        links = []
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, (list, tuple)) or len(row) != 2:
                continue
            label, href = str(row[0] or "").strip(), str(row[1] or "").strip()
            if href.startswith(("http://", "https://")):
                links.append(PageLink(text=label, href=href))
        tab = self._tab
        self._tabs[final_url] = tab
        return {
            "tab": tab, "url": final_url, "title": title, "text": text,
            "links": tuple(links), "peer_ips": peer_ips,
        }

    @staticmethod
    def _drain_events(helpers) -> list:
        drain = getattr(helpers, "drain_events", None)
        if drain is None:
            return []
        try:
            return list(drain() or [])
        except Exception:  # noqa: BLE001 - best effort: no event feed means no peer check
            return []

    def _peer_ips(self, helpers) -> tuple[str, ...]:
        """Server addresses of the document responses (redirect hops included).

        CDP `Network.responseReceived.response.remoteIPAddress` is the address
        Chrome really connected to, which is what DNS rebinding changes.
        """
        ips = []
        for event in self._drain_events(helpers):
            if not isinstance(event, dict) or event.get("method") != "Network.responseReceived":
                continue
            params = event.get("params") or {}
            if params.get("type") != "Document":
                continue
            ip = str((params.get("response") or {}).get("remoteIPAddress") or "").strip()
            if ip and ip not in ips:
                ips.append(ip)
        return tuple(ips)

    def _links_js(self) -> str:
        limit = self.max_links
        return (
            "JSON.stringify([...document.querySelectorAll('a[href]')]"
            f".slice(0, {limit}).map(a => [ (a.innerText || a.getAttribute('aria-label')"
            " || a.title || '').trim(), a.href ]))"
        )

    def text(self, page_url: str) -> str:
        tab = self._tab_for(page_url)
        return str(self._js("document.body ? document.body.innerText : ''", tab) or "")

    def extract(self, page_url: str, selector: str | None = None) -> str:
        tab = self._tab_for(page_url)
        if not selector:
            return self.text(page_url)
        if selector.startswith("text:"):
            needle = selector[len("text:"):].strip().casefold()
            if not needle:
                raise BrowserError("text: selector needs a search term")
            lines = [
                line.strip()
                for line in self.text(page_url).splitlines()
                if needle in line.casefold()
            ]
            return "\n".join(line for line in lines if line)
        expression = (
            "(()=>{const e=document.querySelector(%s);"
            "return e ? (e.innerText || e.textContent || '') : null})()"
            % json.dumps(selector)
        )
        value = self._js(expression, tab)
        if value is None:
            raise BrowserError(f"no element matches {selector!r} on {page_url}")
        return str(value)

    def screenshot(self, page_url: str, path: str | Path) -> Path:
        helpers = self._require()
        tab = self._tab_for(page_url)
        dest = Path(path).expanduser()
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise BrowserError(f"cannot create screenshot dir {dest.parent}: {e}") from e
        try:
            if tab != self._tab:
                helpers.switch_tab(tab)
                self._tab = tab
            saved = helpers.capture_screenshot(str(dest))
        except RuntimeError as e:
            raise BrowserError(f"screenshot failed: {e}") from e
        saved_path = Path(str(saved or dest)).expanduser()
        if not saved_path.is_file() or saved_path.stat().st_size == 0:
            raise BrowserError(f"screenshot was not written to {saved_path}")
        return saved_path

    # -- approved actions (only the guard's confirm() calls this) ----------

    _RESOLVE_JS = r"""
const t = %s;
const norm = s => (s || '').replace(/\s+/g, ' ').trim().toLowerCase();
let el = null;
try { el = t ? document.querySelector(t) : null; } catch (e) { el = null; }
if (!el && t) {
  const nodes = [...document.querySelectorAll(
    'a,button,input,textarea,select,label,[role="button"],[role="link"],[role="tab"]')];
  el = nodes.find(e => norm(e.innerText || e.value ||
    e.getAttribute('aria-label') || e.title) === norm(t)) || null;
}
"""

    def perform(self, action: str, page_url: str, target: str = "", text: str = "") -> str:
        helpers = self._require()
        tab = self._tab_for(page_url)
        action = str(action or "").strip().lower()
        if action == "submit" and not target:
            try:
                helpers.press_key("Enter")
            except RuntimeError as e:
                raise BrowserError(f"submit failed: {e}") from e
            return f"submit (Enter) on {page_url} (live)"
        resolve = self._RESOLVE_JS % json.dumps(str(target or ""))
        if action == "click":
            body = (
                "if (!el) return JSON.stringify({ok:false,reason:'not-found'});"
                "el.scrollIntoView({block:'center'});el.click();"
                "return JSON.stringify({ok:true,tag:el.tagName.toLowerCase()});"
            )
        elif action == "type":
            body = (
                "if (!el) return JSON.stringify({ok:false,reason:'not-found'});"
                "if (!('value' in el) && !el.isContentEditable)"
                " return JSON.stringify({ok:false,reason:'not-editable'});"
                "el.focus();"
                "if ('value' in el) el.value = %s; else el.textContent = %s;"
                "el.dispatchEvent(new Event('input',{bubbles:true}));"
                "el.dispatchEvent(new Event('change',{bubbles:true}));"
                "return JSON.stringify({ok:true,chars:%d});"
                % (json.dumps(text or ""), json.dumps(text or ""), len(text or ""))
            )
        elif action == "submit":
            body = (
                "if (!el) return JSON.stringify({ok:false,reason:'not-found'});"
                "if (el.requestSubmit) el.requestSubmit();"
                "else if (el.form && el.form.requestSubmit) el.form.requestSubmit();"
                "else el.click();"
                "return JSON.stringify({ok:true,tag:el.tagName.toLowerCase()});"
            )
        else:
            raise BrowserError(
                f"unknown browser action {action!r} (known: click, type, submit)"
            )
        expression = "(()=>{%s%s})()" % (resolve, body)
        try:
            result = self._json(self._js(expression, tab)) or {}
        except BrowserError:
            raise
        if not isinstance(result, dict) or not result.get("ok"):
            reason = (result or {}).get("reason") if isinstance(result, dict) else ""
            raise BrowserError(
                f"could not {action} {target!r} on {page_url}"
                + (f": {reason}" if reason else "")
            )
        if action == "type":
            return (
                f"typed {len(text or '')} characters into {target} on {page_url} (live)"
            )
        return f"{action} {target or ''} on {page_url} (live)".replace("  ", " ").strip()


class RealBrowserBackend(BrowserBackend):
    """browser-use 1.0 adapter: local Chrome, read-only by default.

    All policy, caps, audit and approval decisions stay in
    `browser_guard.py`; this class only maps the backend interface onto
    the browser-use/browser-harness helpers and shapes the `Page` DTO.
    """

    name = "browser_use"
    read_only = True

    def __init__(self, cfg: dict | None = None, driver=None, modules: dict | None = None):
        cfg = dict(cfg or {})
        self.profile_dir = str(Path(cfg.get("profile_dir") or DEFAULT_PROFILE_DIR).expanduser())
        self.headless = bool(cfg.get("headless", True))
        self.timeout_s = float(cfg.get("timeout_s") or DEFAULT_TIMEOUT_S)
        self.max_text_chars = int(cfg.get("max_text_chars") or DEFAULT_MAX_TEXT_CHARS)
        self.max_links = int(cfg.get("max_links") or DEFAULT_MAX_LINKS)
        if driver is not None:
            self._driver = driver
        else:
            self._driver = _HarnessDriver(
                profile_dir=self.profile_dir,
                headless=self.headless,
                timeout_s=self.timeout_s,
                max_text_chars=self.max_text_chars,
                max_links=self.max_links,
                chrome_path=cfg.get("chrome_path"),
                modules=modules,
            )

    def available(self) -> bool:
        return bool(self._driver.available())

    def open(self, url: str) -> Page:
        try:
            data = self._driver.open(url)
        except BrowserError:
            raise
        except Exception as e:  # never leak a traceback into the voice loop
            raise BrowserError(f"browser-use could not open {url}: {e}") from e
        text = str(data.get("text") or "")
        return Page(
            url=str(data.get("url") or url),
            title=str(data.get("title") or ""),
            text=text,
            links=tuple(data.get("links") or ()),
            backend=self.name,
            injection_flags=tuple(scan_for_injection(text)),
            peer_ips=tuple(data.get("peer_ips") or ()),
        )

    def extract(self, page: Page, selector: str | None = None) -> str:
        try:
            return self._driver.extract(page.url, selector)
        except BrowserError:
            raise
        except Exception as e:
            raise BrowserError(f"browser-use extract failed: {e}") from e

    def screenshot(self, page: Page, path: str | Path) -> Path:
        try:
            return self._driver.screenshot(page.url, path)
        except BrowserError:
            raise
        except Exception as e:
            raise BrowserError(f"browser-use screenshot failed: {e}") from e

    # -- opt-in action capability (guard-gated; NOT part of the ABC) ------

    def perform(self, action: str, page: Page, target: str = "", text: str = "") -> str:
        """Execute one action the guard already approved with a one-time token."""
        try:
            return self._driver.perform(action, page.url, target, text)
        except BrowserError:
            raise
        except Exception as e:
            raise BrowserError(f"browser-use {action} failed: {e}") from e

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._driver.close()


def build_browser_backend(browser_cfg: dict) -> BrowserBackend | None:
    """Build from the `browser` config section; None when disabled."""
    if not browser_cfg.get("enabled", False):
        return None
    name = browser_cfg.get("backend", "fake")
    if name == "fake":
        pages = (browser_cfg.get("fake") or {}).get("pages") or {}
        return FakeBrowserBackend(pages)
    if name == "browser_use":
        return RealBrowserBackend(browser_cfg)
    raise BrowserError(f"unknown browser.backend: {name!r} (known: fake, browser_use)")
