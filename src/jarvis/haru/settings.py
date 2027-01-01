"""``app.haru`` settings and the helper launch command.

The pilot is opt-in (``app.haru.enabled: false`` by default). When enabled the
app launches ``harud`` - a separate process with its own Python/MLX
environment - and talks to it over loopback. The helper environment is
deliberately not the app's: MLX and the 8-bit loader are not part of the app
runtime, and installing them there would put a 7 GB model footprint and a
Metal dependency into every app start.

Simplest reliable launch: the app runs
``<haru.python> -m jarvis.haru --model ... --reference ... --card ...``
with ``PYTHONPATH`` pointing at this checkout's ``src`` (so the helper uses
the same code as the UI), and supervises the process: connect on the
configured port, restart once on a clean "not running" at session start, and
kill it on shutdown. ``scripts/haru-pilot.sh`` can also start the helper by
hand; the app then connects to the already-running helper instead of
spawning one (``auto_start: false``).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import HaruUnavailable

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 47721
DEFAULT_MAX_RSS_MB = 9000          # spike peak 7.1-7.4 GB + headroom
DEFAULT_MONITOR_INTERVAL_S = 2.0


def _repo_src() -> Path:
    # src/jarvis/haru/settings.py -> repo/src
    return Path(__file__).resolve().parents[2]


@dataclass
class HaruSettings:
    enabled: bool = False
    python: str = ""                       # empty: HARU_PYTHON, ~/.haru-venv/bin/python, else sys.executable
    model_dir: str = ""                    # local dir with config.json/model.safetensors
    reference: str = ""                    # 3-180 s mono wav (the voice reference)
    card: str = ""                         # character card txt
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    auto_start: bool = True                # app spawns harud if the port is closed
    trigger: str = "ptt"                   # ptt (pilot default) | wake (16k tap, follow-up)
    loader: str = "eightbit"               # eightbit | official
    quantize: int = 8
    seed: int = 0
    speak_first: bool = False
    max_frames: int = 0                    # 0 = library default (60 min)
    haru_mlx_path: str = ""                # optional path to a haru_mlx checkout
    sample_rate: int = 24000
    frame_ms: float = 133.0
    max_process_rss_mb: int = DEFAULT_MAX_RSS_MB
    monitor_interval_s: float = DEFAULT_MONITOR_INTERVAL_S
    splash_action: str = "quit"            # quit | none (pilot: quit = unload Splash)
    splash_relaunch: bool = True
    timeout_s: float = 120.0               # helper start/ready budget
    log_dir: str = ""                      # empty = ~/.jarvis/haru
    extra_env: dict[str, str] = field(default_factory=dict)

    # ------------------------------------------------------------ paths

    @property
    def model_path(self) -> Path:
        return Path(self.model_dir).expanduser()

    @property
    def reference_path(self) -> Path:
        return Path(self.reference).expanduser()

    @property
    def card_path(self) -> Path:
        return Path(self.card).expanduser()

    @property
    def log_dir_path(self) -> Path:
        if self.log_dir:
            return Path(self.log_dir).expanduser()
        return Path.home() / ".jarvis" / "haru"

    # ------------------------------------------------------------ launch

    def resolved_python(self) -> str:
        if self.python:
            return self.python
        env_python = os.environ.get("HARU_PYTHON", "").strip()
        if env_python:
            return env_python
        candidate = Path.home() / ".haru-venv" / "bin" / "python"
        if candidate.exists():
            return str(candidate)
        return sys.executable

    def launch_command(self) -> list[str]:
        """The argv for a helper process; no shell, no secret values."""
        return [
            self.resolved_python(),
            "-m",
            "jarvis.haru",
            "--model",
            str(self.model_path),
            "--reference",
            str(self.reference_path),
            "--card",
            str(self.card_path),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--loader",
            self.loader,
            "--quantize",
            str(int(self.quantize)),
            "--seed",
            str(int(self.seed)),
            "--max-frames",
            str(int(self.max_frames)),
            "--max-rss-mb",
            str(int(self.max_process_rss_mb)),
        ]

    def environment(self) -> dict[str, str]:
        """Environment for the helper: this checkout's src first, then inherited."""
        env = os.environ.copy()
        src = _repo_src()
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(src) + (os.pathsep + existing if existing else "")
        if self.haru_mlx_path:
            env["HARU_MLX_PATH"] = self.haru_mlx_path
        env.update({k: str(v) for k, v in self.extra_env.items()})
        return env

    # ------------------------------------------------------------ validation

    def problems(self, *, check_files: bool = True) -> list[str]:
        """Human-readable configuration problems (empty means usable)."""
        problems: list[str] = []
        if not isinstance(self.port, int) or not (1 <= self.port <= 65535):
            problems.append(f"app.haru.port must be 1-65535 (got {self.port!r})")
        if self.loader not in ("eightbit", "official"):
            problems.append("app.haru.loader must be 'eightbit' or 'official'")
        if self.trigger not in ("ptt", "wake"):
            problems.append("app.haru.trigger must be 'ptt' or 'wake'")
        if self.splash_action not in ("quit", "none"):
            problems.append("app.haru.splash.action must be 'quit' or 'none'")
        if self.host not in ("127.0.0.1", "localhost", "::1"):
            problems.append("app.haru.host must be a loopback address (127.0.0.1, localhost or ::1)")
        if int(self.max_process_rss_mb) <= 0:
            problems.append("app.haru.max_process_rss_mb must be positive")
        if int(self.quantize) not in (8, 16):
            problems.append("app.haru.quantize must be 8 or 16 (4-bit collapses; see spike §7)")
        if self.sample_rate != 24000:
            problems.append("app.haru.sample_rate must be 24000 (Haru's rate)")
        if abs(float(self.frame_ms) - 133.0) > 1.0:
            problems.append("app.haru.frame_ms must be 133 (one 3200-sample frame)")
        if not self.enabled:
            return problems
        if not self.model_dir:
            problems.append("app.haru.model_dir is not set (path to the Haru checkpoint)")
        elif check_files and not self.model_path.is_dir():
            problems.append(f"app.haru.model_dir does not exist: {self.model_path}")
        if not self.reference:
            problems.append("app.haru.reference is not set (path to the voice reference wav)")
        elif check_files and not self.reference_path.is_file():
            problems.append(f"app.haru.reference does not exist: {self.reference_path}")
        if not self.card:
            problems.append("app.haru.card is not set (path to the character card txt)")
        elif check_files and not self.card_path.is_file():
            problems.append(f"app.haru.card does not exist: {self.card_path}")
        if check_files and self.model_dir and self.model_path.is_dir():
            if self.loader == "eightbit" and not (self.model_path / "load_haru_8bit.py").is_file():
                problems.append(
                    f"the 8-bit model directory needs load_haru_8bit.py next to model.safetensors: {self.model_path}"
                )
            if self.loader == "official" and not (self.model_path / "config.json").is_file():
                problems.append(f"official model dir needs config.json: {self.model_path}")
        return problems

    def ensure(self, *, check_files: bool = True) -> None:
        problems = self.problems(check_files=check_files)
        if problems:
            raise HaruUnavailable(
                "Haru pilot is not configured correctly: " + "; ".join(problems),
                code="config_invalid",
            )


def settings_from_config(raw: dict | None) -> HaruSettings:
    """Read and validate ``app.haru`` from a loaded config mapping.

    Missing block = disabled pilot with defaults. A wrong-typed block is a
    config error, not a silent disable: the user asked for Haru.
    """
    raw = raw or {}
    app = raw.get("app") or {}
    if not isinstance(app, dict):
        raise ValueError("app must be a mapping in the config")
    block = app.get("haru") or {}
    if block is None:
        block = {}
    if not isinstance(block, dict):
        raise ValueError("app.haru must be a mapping in the config")
    splash = block.get("splash") or {}
    if not isinstance(splash, dict):
        raise ValueError("app.haru.splash must be a mapping in the config")
    settings = HaruSettings(
        enabled=bool(block.get("enabled", False)),
        python=str(block.get("python") or ""),
        model_dir=str(block.get("model_dir") or ""),
        reference=str(block.get("reference") or ""),
        card=str(block.get("card") or ""),
        host=str(block.get("host") or DEFAULT_HOST),
        port=int(block.get("port", DEFAULT_PORT)),
        auto_start=bool(block.get("auto_start", True)),
        trigger=str(block.get("trigger") or "ptt"),
        loader=str(block.get("loader") or "eightbit"),
        quantize=int(block.get("quantize", 8)),
        seed=int(block.get("seed", 0)),
        speak_first=bool(block.get("speak_first", False)),
        max_frames=int(block.get("max_frames", 0)),
        haru_mlx_path=str(block.get("haru_mlx_path") or ""),
        sample_rate=int(block.get("sample_rate", 24000)),
        frame_ms=float(block.get("frame_ms", 133.0)),
        max_process_rss_mb=int(block.get("max_process_rss_mb", DEFAULT_MAX_RSS_MB)),
        monitor_interval_s=float(block.get("monitor_interval_s", DEFAULT_MONITOR_INTERVAL_S)),
        splash_action=str(splash.get("action") or "quit"),
        splash_relaunch=bool(splash.get("relaunch", True)),
        timeout_s=float(block.get("timeout_s", 120.0)),
        log_dir=str(block.get("log_dir") or ""),
        extra_env={str(k): str(v) for k, v in (block.get("extra_env") or {}).items()}
        if isinstance(block.get("extra_env"), dict)
        else {},
    )
    return settings


def helper_running(port: int, host: str = DEFAULT_HOST, timeout_s: float = 0.5) -> bool:
    """True if something is accepting a TCP connection on the helper port."""
    import socket

    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def fetch_model(repo_id: str = "nano16/Haru-4B-mlx-8bit", destination: str | Path = "", token: str | None = None) -> Path:
    """Download the 8-bit MLX conversion (Apache-2.0) with huggingface_hub.

    The spike measured HF egress at ~11 MB/s with 4-way ranges; this uses the
    hub's normal resumable download and is the pilot's one-time setup step.
    """
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:  # noqa: BLE001 - missing helper dependency
        raise HaruUnavailable(
            f"huggingface_hub is not installed in the helper environment: {exc}",
            code="model_unavailable",
        ) from exc
    dest = Path(destination).expanduser() if destination else Path.home() / ".cache" / "haru" / "Haru-4B-mlx-8bit"
    dest.parent.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(dest),
        allow_patterns=["*.json", "*.safetensors", "*.txt", "load_haru_8bit.py", "tokenizer.json"],
        token=token,
    )
    return Path(path)