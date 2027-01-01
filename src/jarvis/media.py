"""Hosted media generation (ADR phase 3, WP6a): fal adapter behind a MediaBackend.

One `MediaBackend` interface, provider-specific adapters. Phase 3.1 ships
`FalMediaBackend` only (stdlib `urllib`; **no new Python dependency**).

Safety and cost invariants, enforced in code before any network call:

- **Pre-flight estimate** from the requested parameters and a config
  price table (FLUX.1 schnell: per megapixel, rounded up; Wan 2.6:
  per second by resolution tier). A request whose estimate exceeds the
  per-request cap is refused.
- **Monthly ceiling**: usage is appended to a local JSONL log; when the
  month's recorded spend plus this estimate exceeds
  `media.caps.monthly_usd`, the request is refused with a clear
  "budget reached" error. Alert note at `alert_fraction` (default 80%).
- **Post-flight usage log**: provider, model, params, estimated and
  actual USD, local path, request id. Failures are logged with cost 0.
- The API key is read from an environment variable named in config
  (`media.fal.api_key_env`, default `FAL_KEY`); it is never logged,
  returned, or written to the repo.

Live fal is **blocked** on this account (HTTP 403 "User is locked.
Reason: Exhausted balance"). Tests are mocked; there is no retry/spend
path in this module. See `docs/research/media-inbox-trymindhub.md` for
the manual fallback convention.
"""

import json
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

from . import egress, keychain

DEFAULT_INBOX = "~/.jarvis/media/inbox"
DEFAULT_USAGE_LOG = "~/.jarvis/media/usage.jsonl"
MEDIA_KINDS = ("image", "video")
PRICING_MODES = ("per_megapixel", "per_second")


class MediaError(RuntimeError):
    pass


@dataclass(frozen=True)
class MediaRequest:
    """One generation request; provider-agnostic."""

    prompt: str
    kind: str = "image"
    width: int | None = None
    height: int | None = None
    seconds: float | None = None
    seed: int | None = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if not (self.prompt or "").strip():
            raise MediaError("prompt must not be empty")
        if self.kind not in MEDIA_KINDS:
            raise MediaError(f"unknown media kind: {self.kind!r} (known: {MEDIA_KINDS})")
        for name in ("width", "height"):
            value = getattr(self, name)
            if value is not None and int(value) <= 0:
                raise MediaError(f"{name} must be positive")
        if self.seconds is not None and float(self.seconds) <= 0:
            raise MediaError("seconds must be positive")


@dataclass(frozen=True)
class CostEstimate:
    usd: float
    kind: str
    model: str
    basis: str
    billable_units: float
    unit: str


@dataclass(frozen=True)
class MediaResult:
    path: Path
    kind: str
    model: str
    estimate_usd: float
    actual_usd: float
    request_id: str = ""
    budget_note: str = ""


class FalPricing:
    """Config-driven price table (USD). Prices move; re-check before spend."""

    def __init__(self, cfg: dict):
        self.mode = str(cfg.get("mode", ""))
        self.usd_per_mp = float(cfg.get("usd_per_mp", 0) or 0)
        self.usd_per_second = float(cfg.get("usd_per_second", 0) or 0)
        self.tiers = sorted(
            [dict(t) for t in (cfg.get("tiers") or [])],
            key=lambda t: float(t.get("max_height", 0)),
        )
        if self.mode not in PRICING_MODES:
            raise MediaError(f"unknown pricing mode: {self.mode!r} (known: {PRICING_MODES})")

    def estimate(
        self, request: MediaRequest, model: str, width: int, height: int, seconds: float
    ) -> CostEstimate:
        if self.mode == "per_megapixel":
            megapixels = max(1, -(-int(width) * int(height) // 1_000_000))  # ceil to 1 MP
            usd = round(megapixels * self.usd_per_mp, 6)
            return CostEstimate(
                usd=usd,
                kind=request.kind,
                model=model,
                basis=f"{width}x{height} -> {megapixels} MP x ${self.usd_per_mp:.4f}/MP",
                billable_units=float(megapixels),
                unit="megapixels",
            )
        # per_second: first tier whose max_height covers the request.
        rate = self.usd_per_second
        tier_height = None
        for tier in self.tiers:
            if height <= float(tier.get("max_height", 0)):
                rate = float(tier.get("usd_per_s", rate))
                tier_height = int(tier.get("max_height"))
                break
        if rate <= 0:
            raise MediaError(
                f"no per-second price tier covers height {height}px; "
                f"configure media.fal.video.pricing.tiers"
            )
        usd = round(float(seconds) * rate, 6)
        tier_note = f"{tier_height}p tier" if tier_height else "flat rate"
        return CostEstimate(
            usd=usd,
            kind=request.kind,
            model=model,
            basis=f"{seconds:g}s x ${rate:.4f}/s ({tier_note})",
            billable_units=float(seconds),
            unit="seconds",
        )


class UsageLog:
    """Append-only JSONL usage log + monthly totals (local, no telemetry)."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()

    def record(
        self,
        *,
        provider: str,
        model: str,
        kind: str,
        params: dict,
        estimate_usd: float,
        actual_usd: float,
        path: str = "",
        request_id: str = "",
        status: str = "ok",
        error: str = "",
    ) -> dict:
        entry = {
            "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
            "provider": provider,
            "model": model,
            "kind": kind,
            "params": {k: v for k, v in params.items() if k != "prompt"},
            "estimate_usd": round(float(estimate_usd), 6),
            "actual_usd": round(float(actual_usd), 6),
            "status": status,
            "path": path,
            "request_id": request_id,
        }
        if error:
            entry["error"] = str(error)[:300]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
        return entry

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # tolerate a torn/corrupt line; never crash spending checks
            if isinstance(row, dict):
                out.append(row)
        return out

    def month_entries(self, now: datetime | None = None) -> list[dict]:
        month = (now or datetime.now().astimezone()).strftime("%Y-%m")
        return [e for e in self.entries() if str(e.get("ts", ""))[:7] == month]

    def month_total(self, now: datetime | None = None) -> float:
        total = 0.0
        for entry in self.month_entries(now):
            if entry.get("status") == "ok":
                total += float(entry.get("actual_usd") or 0.0)
        return round(total, 6)


class MediaBackend(ABC):
    """One interface, swappable providers (same discipline as ImageBackend)."""

    name = "abstract"
    provider = "abstract"

    @abstractmethod
    def estimate(self, request: MediaRequest) -> CostEstimate:
        """Pre-flight cost estimate; no network call."""

    @abstractmethod
    def generate(
        self, request: MediaRequest, output_path: str | Path | None = None
    ) -> MediaResult:
        """Generate one media file locally; caps enforced before spending."""

    def supports(self, kind: str) -> bool:
        return True

    def budget_status(self) -> dict | None:
        """Hosted providers report spend; local backends return None."""
        return None


class FalMediaBackend(MediaBackend):
    """fal.ai REST adapter: sync image (`fal.run`) + queued video (`queue.fal.run`).

    Endpoints, models and prices all come from config. Uses stdlib urllib
    only. `Authorization: Key <FAL_KEY>` is sent but never logged.
    """

    name = "fal"
    provider = "fal.ai"

    def __init__(self, cfg: dict, usage_log: UsageLog | None = None):
        # the shipped config names it under media.fal.api_key_env; the old top-level spelling still works
        self.api_key_env = str(
            cfg.get("api_key_env") or (cfg.get("fal") or {}).get("api_key_env") or "FAL_KEY"
        )
        self.inbox = Path(cfg.get("inbox_dir", DEFAULT_INBOX)).expanduser()
        fal = dict(cfg.get("fal") or {})
        self.image_cfg = dict(fal.get("image") or {})
        self.video_cfg = dict(fal.get("video") or {})
        self.video_enabled = bool(self.video_cfg.get("enabled", False))
        self.caps = dict(cfg.get("caps") or {})
        self.per_request = {
            str(k): float(v)
            for k, v in (self.caps.get("per_request_usd") or {}).items()
        }
        self.monthly_cap = float(self.caps.get("monthly_usd", 0) or 0)
        self.alert_fraction = float(self.caps.get("alert_fraction", 0.8))
        self.usage = usage_log or UsageLog(cfg.get("usage_log", DEFAULT_USAGE_LOG))
        self.image_pricing = FalPricing(self.image_cfg.get("pricing") or {})
        self.video_pricing = FalPricing(self.video_cfg.get("pricing") or {})
        self.image_endpoint = str(self.image_cfg.get("endpoint", "")).rstrip("/")
        self.video_endpoint = str(self.video_cfg.get("endpoint", "")).rstrip("/")
        self.image_model = str(self.image_cfg.get("model", "fal-ai/flux/schnell"))
        self.video_model = str(self.video_cfg.get("model", "fal-ai/wan/v2.6/text-to-video"))
        self.timeout_s = float(fal.get("timeout_s", 180))
        self.video_timeout_s = float(fal.get("video_timeout_s", 600))
        self.poll_interval_s = float(fal.get("poll_interval_s", 1.0))
        self._opener = urllib.request.urlopen  # test seam

    # -- defaults ---------------------------------------------------------

    def _prepare(self, request: MediaRequest) -> MediaRequest:
        if request.kind == "image":
            defaults = self.image_cfg.get("default_size") or {}
            width = int(request.width or defaults.get("width", 1024))
            height = int(request.height or defaults.get("height", 1024))
            return replace(request, width=width, height=height)
        defaults = self.video_cfg.get("default_size") or {}
        width = int(request.width or defaults.get("width", 1280))
        height = int(request.height or defaults.get("height", 720))
        seconds = float(request.seconds or self.video_cfg.get("default_seconds", 5))
        return replace(request, width=width, height=height, seconds=seconds)

    def supports(self, kind: str) -> bool:
        return kind == "image" or (kind == "video" and self.video_enabled)

    # -- cost -------------------------------------------------------------

    def estimate(self, request: MediaRequest) -> CostEstimate:
        req = self._prepare(request)
        if req.kind == "video":
            if not self.video_enabled:
                raise MediaError(
                    "video generation is disabled; set media.fal.video.enabled: true "
                    "(D11 scope decision) before requesting video"
                )
            return self.video_pricing.estimate(
                req, self.video_model, int(req.width), int(req.height), float(req.seconds)
            )
        return self.image_pricing.estimate(
            req, self.image_model, int(req.width), int(req.height), 0.0
        )

    def check_caps(self, estimate: CostEstimate) -> None:
        """Refuse before spending: per-request cap, then monthly ceiling."""
        cap = self.per_request.get(estimate.kind)
        if cap is None:
            raise MediaError(
                f"no per-request cap configured for {estimate.kind!r}; "
                f"set media.caps.per_request_usd.{estimate.kind}"
            )
        if estimate.usd > cap + 1e-9:
            raise MediaError(
                f"request would cost ${estimate.usd:.4f} ({estimate.basis}), above the "
                f"${cap:.2f} per-request cap for {estimate.kind}"
            )
        spent = self.usage.month_total()
        if self.monthly_cap <= 0:
            raise MediaError(
                "media.caps.monthly_usd must be positive; refusing to spend with no ceiling"
            )
        if spent + estimate.usd > self.monthly_cap + 1e-9:
            raise MediaError(
                f"monthly media budget reached: ${spent:.2f} of ${self.monthly_cap:.2f} "
                f"used this month; this request (${estimate.usd:.4f}) was refused"
            )

    def remaining_usd(self) -> float:
        return round(max(0.0, self.monthly_cap - self.usage.month_total()), 6)

    def budget_status(self) -> dict:
        used = self.usage.month_total()
        return {
            "provider": self.provider,
            "used_usd": used,
            "monthly_cap_usd": self.monthly_cap,
            "remaining_usd": self.remaining_usd(),
            "per_request_usd": dict(self.per_request),
            "alert_fraction": self.alert_fraction,
        }

    # -- generation -------------------------------------------------------

    def _api_key(self) -> str:
        from . import secrets

        try:
            found = secrets.get_secret(self.api_key_env)
        except (secrets.SecretError, keychain.KeychainError) as exc:
            raise MediaError(str(exc)) from None
        if found is None:
            raise MediaError(
                f"{self.api_key_env} is not set. Run `jarvis secrets set {self.api_key_env}` "
                f"(stored in the macOS Keychain) or export it, before using media.backend: fal "
                f"(never commit it)"
            )
        return found.reveal()

    def generate(
        self, request: MediaRequest, output_path: str | Path | None = None
    ) -> MediaResult:
        req = self._prepare(request)
        estimate = self.estimate(req)  # raises for disabled video
        self.check_caps(estimate)  # never spend past a cap
        key = self._api_key()
        params = self._params(req)
        try:
            if req.kind == "image":
                url, request_id = self._run_sync(req, params, key)
            else:
                url, request_id = self._run_queue(req, params, key)
            path = self._download(url, req, output_path, estimate.model)
        except MediaError as e:
            self.usage.record(
                provider=self.provider,
                model=estimate.model,
                kind=req.kind,
                params=params,
                estimate_usd=estimate.usd,
                actual_usd=0.0,
                status="failed",
                error=str(e),
            )
            raise
        self.usage.record(
            provider=self.provider,
            model=estimate.model,
            kind=req.kind,
            params=params,
            estimate_usd=estimate.usd,
            actual_usd=estimate.usd,  # fal does not return per-call billing; estimate is the record
            path=str(path),
            request_id=request_id,
        )
        total = self.usage.month_total()
        note = ""
        if total >= self.monthly_cap - 1e-9:
            note = f"monthly budget now reached (${total:.2f} of ${self.monthly_cap:.2f})"
        elif total >= self.monthly_cap * self.alert_fraction:
            note = f"budget warning: ${total:.2f} of ${self.monthly_cap:.2f} used this month"
        return MediaResult(
            path=path,
            kind=req.kind,
            model=estimate.model,
            estimate_usd=estimate.usd,
            actual_usd=estimate.usd,
            request_id=request_id,
            budget_note=note,
        )

    def _params(self, req: MediaRequest) -> dict:
        if req.kind == "image":
            cfg = self.image_cfg
            params = {
                "prompt": req.prompt,
                "image_size": {"width": int(req.width), "height": int(req.height)},
                "num_images": 1,
                "output_format": str(cfg.get("output_format", "png")),
            }
            if req.seed is not None:
                params["seed"] = int(req.seed)
        else:
            cfg = self.video_cfg
            params = {
                "prompt": req.prompt,
                "duration": req.seconds,
                "resolution": f"{int(req.height)}p",
            }
            if req.seed is not None:
                params["seed"] = int(req.seed)
        params.update(dict(cfg.get("extra_params") or {}))
        params.update(req.extra or {})
        return params

    # -- HTTP -------------------------------------------------------------

    def _request_json(
        self, url: str, key: str, payload: dict | None = None, timeout: float | None = None
    ) -> dict:
        headers = {"Authorization": f"Key {key}", "Accept": "application/json"}
        data = None
        method = "GET"
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(egress.scrub_payload(url, payload)).encode()  # best-effort scrub of known secret shapes, not a guarantee (see text_redact limits)
            method = "POST"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        got, ok = 0, False
        try:
            try:
                with self._opener(req, timeout=timeout or self.timeout_s) as r:
                    body = r.read().decode()
                got, ok = len(body), True
            finally:
                egress.record_egress("web", url, sent=len(data or b""), received=got, purpose="fal request", ok=ok)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            hint = ""
            low = detail.casefold()
            if e.code == 403 and ("locked" in low or "balance" in low):
                hint = (
                    " (fal account is locked or out of balance; top up and re-check "
                    "pricing before retrying - Jarvis will not retry or spend)"
                )
            raise MediaError(f"fal request failed: HTTP {e.code}{hint}: {detail}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise MediaError(f"fal request failed: {e}") from e
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as e:
            raise MediaError(f"fal returned non-JSON: {body[:200]}") from e
        if not isinstance(parsed, dict):
            raise MediaError(f"fal returned unexpected JSON: {str(parsed)[:200]}")
        return parsed

    def _run_sync(self, req: MediaRequest, params: dict, key: str) -> tuple[str, str]:
        if not self.image_endpoint:
            raise MediaError("media.fal.image.endpoint is not configured")
        data = self._request_json(self.image_endpoint, key, params)
        return self._extract_url(data, req.kind), str(data.get("request_id", ""))

    def _run_queue(self, req: MediaRequest, params: dict, key: str) -> tuple[str, str]:
        if not self.video_endpoint:
            raise MediaError("media.fal.video.endpoint is not configured")
        submitted = self._request_json(self.video_endpoint, key, params)
        request_id = str(submitted.get("request_id", ""))
        status_url = str(submitted.get("status_url", ""))
        response_url = str(submitted.get("response_url", ""))
        if not request_id or not status_url or not response_url:
            raise MediaError("fal queue submit response is missing request_id/status_url/response_url")
        deadline = time.monotonic() + self.video_timeout_s
        while time.monotonic() < deadline:
            status = str(self._request_json(status_url, key, timeout=10).get("status", ""))
            if status == "COMPLETED":
                result = self._request_json(response_url, key, timeout=30)
                return self._extract_url(result, req.kind), request_id
            if status in {"ERROR", "FAILED", "CANCELLED"}:
                raise MediaError(f"fal video job {request_id} ended with status {status}")
            time.sleep(self.poll_interval_s)
        raise MediaError(
            f"fal video job {request_id} did not finish within {self.video_timeout_s}s; "
            f"no local file was written"
        )

    @staticmethod
    def _extract_url(data: dict, kind: str) -> str:
        candidates = []
        video = data.get("video")
        if isinstance(video, dict):
            candidates.append(video.get("url"))
        for image in data.get("images") or []:
            if isinstance(image, dict):
                candidates.append(image.get("url"))
        output = data.get("output")
        if isinstance(output, dict):
            candidates.append(output.get("url"))
        for url in candidates:
            if url:
                return str(url)
        raise MediaError(f"fal result has no {kind} URL: keys={sorted(data)}")

    def _download(self, url: str, req: MediaRequest, output_path, model: str) -> Path:
        if output_path:
            dest = Path(output_path).expanduser()
        else:
            dest = self.inbox / "fal" / self._filename(req, url, model)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self._opener(url, timeout=self.timeout_s) as r:
                content_type = str(r.headers.get("Content-Type", ""))
                body = r.read()
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            egress.record_egress("web", url, purpose="fal download", ok=False)
            raise MediaError(f"failed to download generated media: {e}") from e
        egress.record_egress("web", url, received=len(body), purpose="fal download", ok=True)
        if not body:
            raise MediaError("fal returned an empty media file")
        if not dest.suffix:
            dest = dest.with_suffix(self._extension(content_type, url, req.kind))
        dest.write_bytes(body)
        return dest

    @staticmethod
    def _extension(content_type: str, url: str, kind: str) -> str:
        mapping = {
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/webp": ".webp",
            "video/mp4": ".mp4",
            "video/webm": ".webm",
        }
        base = content_type.split(";")[0].strip().lower()
        if base in mapping:
            return mapping[base]
        suffix = Path(url.split("?")[0]).suffix.lower()
        if suffix in {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".webm"}:
            return suffix
        return ".mp4" if kind == "video" else ".png"

    def _filename(self, req: MediaRequest, url: str, model: str) -> str:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        slug = re.sub(r"[^a-z0-9]+", "-", req.prompt.casefold()).strip("-")[:40] or "media"
        short = re.sub(r"[^a-z0-9]+", "-", model.rsplit("/", 1)[-1]).strip("-")
        return f"{stamp}_{slug}_{short}{self._extension('', url, req.kind)}"


def build_media_backend(media_cfg: dict) -> MediaBackend | None:
    """Build from the `media` config section; None when disabled."""
    if not media_cfg.get("enabled", False):
        return None
    name = media_cfg.get("backend", "fal")
    if name == "fal":
        return FalMediaBackend(media_cfg)
    raise MediaError(f"unknown media.backend: {name!r} (known: fal)")


def build_media_tools(backend: MediaBackend) -> list:
    """Video + budget tools. `generate_image` stays the local ImageBackend tool."""
    from .tool_spec import ToolSpec

    def _resolution(value: str) -> tuple[int, int]:
        table = {"720p": (1280, 720), "1080p": (1920, 1080)}
        if value not in table:
            raise MediaError(f"unsupported resolution {value!r} (known: 720p, 1080p)")
        return table[value]

    def generate_video(prompt: str, seconds: float = 5, resolution: str = "720p") -> str:
        if not backend.supports("video"):
            raise MediaError("video generation is disabled in media config")
        width, height = _resolution(resolution)
        result = backend.generate(
            MediaRequest(
                prompt=prompt, kind="video", width=width, height=height, seconds=float(seconds)
            )
        )
        bits = [f"video saved to {result.path}", f"estimated ${result.estimate_usd:.4f}"]
        status = backend.budget_status() or {}
        if status.get("remaining_usd") is not None:
            bits.append(f"${status['remaining_usd']:.2f} left this month")
        if result.budget_note:
            bits.append(result.budget_note)
        return "; ".join(bits)

    def media_budget() -> str:
        status = backend.budget_status()
        if not status:
            return "media budget: this backend does not report spend (local, unmetered)"
        caps = ", ".join(
            f"{kind} <= ${cap:.2f}"
            for kind, cap in sorted(status["per_request_usd"].items())
        )
        return (
            f"media budget: ${status['used_usd']:.2f} of "
            f"${status['monthly_cap_usd']:.2f} used this month; "
            f"per-request caps: {caps or 'none'}"
        )

    return [
        ToolSpec(
            name="generate_video",
            description=(
                "Generate a short video with the hosted media backend (cost-capped). "
                "Returns the local file path. Slow: may take a minute or more."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "seconds": {"type": "number", "description": "clip length (default 5)"},
                    "resolution": {"type": "string", "enum": ["720p", "1080p"]},
                },
                "required": ["prompt"],
            },
            handler=generate_video,
        ),
        ToolSpec(
            name="media_budget",
            description="Report this month's media spend against the configured ceiling.",
            parameters={"type": "object", "properties": {}},
            handler=media_budget,
        ),
    ]
