"""Image generation backends (ADR phase 2, Decision 4, criterion 7).

One ImageBackend interface, two implementations selected by config
(`images.backend`):

- OllamaCliBackend: day-1 default, zero install. Shells out to
  `ollama run x/z-image-turbo "<prompt>"`. CLI-only and experimental
  (row 2113; no API endpoint per ollama issue #16061), hence the
  `experimental: true` flag in config and in the tool's confirmation.
  The CLI writes the PNG into the current working directory (or
  `images.output_dir` when configured); we locate the newest PNG after
  the run and return its path.
- ComfyUIBackend: HTTP backend (POST /prompt, poll /history), selected
  by config `images.backend: comfyui` + `images.comfyui.enabled`.
  ComfyUI Desktop is installed on this Mac but its server is not
  running, so the ComfyUI test skips cleanly when the server is absent
  (ADR criterion 7). GPL-3.0, separate process across an HTTP boundary;
  see LICENSES.md.

Both return the saved image file path; the generate_image tool names
that path in its confirmation so the spoken reply includes it.
"""

import json
import subprocess
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path

DEFAULT_OUTPUT_DIR = "~/.jarvis/images"


class ImageError(RuntimeError):
    pass


class ImageBackend(ABC):
    """One interface, swappable backends (same discipline as MemoryBackend)."""

    name = "abstract"
    experimental = False

    @abstractmethod
    def generate(self, prompt: str, output_path: str | Path | None = None) -> Path:
        """Generate one image; returns the saved file path."""


class OllamaCliBackend(ImageBackend):
    """`ollama run <model> "<prompt>"`, then pick up the saved PNG.

    The ollama CLI image models write the PNG to the working directory
    of the subprocess; we run it in `output_dir` and return the newest
    PNG that appeared. Experimental: CLI-only, quality/speed unverified
    on this hardware (row 2113).
    """

    name = "ollama_cli"
    experimental = True

    def __init__(self, cfg: dict):
        self.model = cfg.get("model", "x/z-image-turbo")
        self.binary = cfg.get("binary", "ollama")
        self.output_dir = Path(cfg.get("output_dir", DEFAULT_OUTPUT_DIR)).expanduser()
        self.timeout_s = float(cfg.get("timeout_s", 600))
        self.extra_args = list(cfg.get("extra_args", []))

    def generate(self, prompt: str, output_path: str | Path | None = None) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        before = {p.name: p.stat().st_mtime for p in self.output_dir.glob("*.png")}
        cmd = [self.binary, "run", self.model, prompt, *self.extra_args]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                cwd=str(self.output_dir),
            )
        except FileNotFoundError as e:
            raise ImageError(f"ollama binary not found: {self.binary}") from e
        except subprocess.TimeoutExpired as e:
            raise ImageError(f"ollama run timed out after {self.timeout_s}s") from e
        if proc.returncode != 0:
            raise ImageError(
                f"ollama run failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[:400]}"
            )
        if output_path:
            # CLI wrote to cwd (output_dir); move/rename to the requested path.
            newest = self._newest_png(before)
            if newest is None:
                raise ImageError("ollama run produced no PNG in the output dir")
            dest = Path(output_path).expanduser()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(newest.read_bytes())
            return dest
        newest = self._newest_png(before)
        if newest is None:
            raise ImageError("ollama run produced no PNG in the output dir")
        return newest

    def _newest_png(self, before: dict[str, float]) -> Path | None:
        candidates = [
            p for p in self.output_dir.glob("*.png")
            if before.get(p.name) != p.stat().st_mtime
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda p: p.stat().st_mtime)


class ComfyUIBackend(ImageBackend):
    """HTTP backend: POST /prompt, poll /history, return the saved path.

    ComfyUI is a separate process (GPL-3.0, see LICENSES.md). When its
    server is not running, `available()` is False and generate() raises
    a clear error; tests skip on availability (ADR criterion 7).
    """

    name = "comfyui"
    experimental = False

    def __init__(self, cfg: dict):
        self.base_url = cfg.get("base_url", "http://127.0.0.1:8188").rstrip("/")
        self.output_dir = Path(cfg.get("output_dir", DEFAULT_OUTPUT_DIR)).expanduser()
        self.timeout_s = float(cfg.get("timeout_s", 300))
        self.poll_interval_s = float(cfg.get("poll_interval_s", 1.0))
        # Workflow JSON template; {prompt} and {seed} are substituted.
        self.workflow = cfg.get("workflow")

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(self.base_url + "/system_stats", timeout=2) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError, TimeoutError):
            return False

    def generate(self, prompt: str, output_path: str | Path | None = None) -> Path:
        if not self.available():
            raise ImageError(
                f"ComfyUI server not reachable at {self.base_url}; "
                "start ComfyUI or switch images.backend to ollama_cli"
            )
        if not self.workflow:
            raise ImageError("images.comfyui.workflow must be configured (JSON with {prompt})")
        wf_raw = self.workflow if isinstance(self.workflow, str) else json.dumps(self.workflow)
        wf = json.loads(wf_raw.replace("{prompt}", json.dumps(prompt)).replace("{seed}", "0"))
        req = urllib.request.Request(
            self.base_url + "/prompt",
            data=json.dumps({"prompt": wf}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                data = json.loads(r.read().decode())
            prompt_id = data["prompt_id"]
        except (urllib.error.URLError, OSError, TimeoutError, KeyError, json.JSONDecodeError) as e:
            raise ImageError(f"ComfyUI /prompt failed: {e}") from e

        deadline = time.time() + self.timeout_s
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(
                    self.base_url + f"/history/{prompt_id}", timeout=5
                ) as r:
                    hist = json.loads(r.read().decode())
                entry = hist.get(prompt_id)
                if entry:
                    return self._collect_output(entry, output_path)
            except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError):
                pass  # not ready yet; poll again
            time.sleep(self.poll_interval_s)
        raise ImageError(f"ComfyUI generation timed out after {self.timeout_s}s")

    def _collect_output(self, entry: dict, output_path) -> Path:
        images = []
        for node_out in (entry.get("output") or {}).values():
            images.extend(node_out.get("images") or node_out.get("gifs") or [])
        if not images:
            raise ImageError("ComfyUI history entry has no image output")
        img = images[0]
        # ComfyUI saves into its own output dir; we copy it to ours.
        src = Path(img.get("full_path") or img["filename"])
        if not src.is_absolute():
            src = Path(img.get("folder", "")) / img["filename"]
        self.output_dir.mkdir(parents=True, exist_ok=True)
        dest = Path(output_path).expanduser() if output_path else self.output_dir / src.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.exists():
            dest.write_bytes(src.read_bytes())
        else:
            # Fall back to the /view endpoint when the server output dir
            # is not on this filesystem path.
            with urllib.request.urlopen(
                self.base_url
                + f"/view?filename={img['filename']}"
                + f"&subfolder={img.get('subfolder', img.get('folder', ''))}&type=output",
                timeout=10,
            ) as r:
                dest.write_bytes(r.read())
        return dest


def build_image_backend(images_cfg: dict) -> ImageBackend:
    """Select the backend by config (`images.backend`), per ADR criterion 7."""
    name = images_cfg.get("backend", "ollama_cli")
    if name == "ollama_cli":
        cfg = dict(images_cfg.get("ollama_cli", {}))
        cfg.setdefault("output_dir", images_cfg.get("output_dir", DEFAULT_OUTPUT_DIR))
        return OllamaCliBackend(cfg)
    if name == "comfyui":
        cfg = dict(images_cfg.get("comfyui", {}))
        cfg.setdefault("output_dir", images_cfg.get("output_dir", DEFAULT_OUTPUT_DIR))
        if not cfg.get("enabled", False):
            raise ImageError(
                "images.backend is 'comfyui' but images.comfyui.enabled is false; "
                "enable it or switch backend to ollama_cli"
            )
        return ComfyUIBackend(cfg)
    raise ImageError(f"unknown images.backend: {name!r} (known: ollama_cli, comfyui)")