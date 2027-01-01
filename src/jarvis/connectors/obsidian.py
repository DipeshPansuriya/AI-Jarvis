"""Obsidian vault (read-only): search/list/read markdown notes under one folder.

Safety: the vault root is resolved once; every path is resolved and must stay
inside it; symlinks (file or directory) are skipped, dot-folders (.obsidian,
.trash, .git) are skipped, only ``.md`` is read, and file count, bytes per file
and snippet length are capped.
"""

from __future__ import annotations

import os
from pathlib import Path

from .common import ConnectorError, clean_text, mark_untrusted


class ObsidianConnector:
    def __init__(self, vault: str | Path, max_files: int = 2000, max_file_bytes: int = 200_000,
                 max_results: int = 5, snippet_chars: int = 240):
        self.vault_raw = str(vault or "")
        self.max_files = max(1, int(max_files))
        self.max_file_bytes = max(100, int(max_file_bytes))
        self.max_results = max(1, int(max_results))
        self.snippet_chars = max(40, int(snippet_chars))

    @classmethod
    def from_config(cls, cfg: dict) -> "ObsidianConnector":
        return cls(
            cfg.get("vault_path", ""), max_files=cfg.get("max_files", 2000),
            max_file_bytes=cfg.get("max_file_bytes", 200_000), max_results=cfg.get("max_results", 5),
            snippet_chars=cfg.get("snippet_chars", 240),
        )

    def _root(self) -> Path:
        if not self.vault_raw.strip():
            raise ConnectorError("Obsidian vault is not configured: set connectors.obsidian.vault_path")
        root = Path(self.vault_raw).expanduser()
        if not root.is_dir():
            raise ConnectorError("Obsidian vault folder was not found")
        return root.resolve()

    def _read_text(self, path: Path) -> str:
        with path.open("rb") as handle:
            return handle.read(self.max_file_bytes).decode("utf-8", errors="replace")

    def _files(self, root: Path) -> list[Path]:
        found: list[Path] = []
        for current, dirs, names in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not os.path.islink(os.path.join(current, d)))
            for name in sorted(names):
                if name.startswith(".") or not name.lower().endswith(".md"):
                    continue
                path = Path(current, name)
                if path.is_symlink() or not path.is_file():
                    continue
                found.append(path)
                if len(found) >= self.max_files:
                    return found
        return found

    def search(self, query: str = "", limit: int | None = None) -> str:
        root = self._root()
        lim = max(1, min(int(limit or self.max_results), 50))
        q = str(query or "").strip().lower()[:200]
        hits: list[tuple[float, str, str]] = []
        for path in self._files(root):
            try:
                resolved = path.resolve()
                resolved.relative_to(root)
                mtime = resolved.stat().st_mtime
                text = self._read_text(resolved) if q else ""
            except (OSError, ValueError):
                continue
            rel = path.relative_to(root).as_posix()
            if not q:
                hits.append((mtime, rel, ""))
                continue
            low = text.lower()
            at = low.find(q)
            if at < 0 and q not in rel.lower():
                continue
            start = max(0, at - 60) if at >= 0 else 0
            snippet = " ".join(text[start:start + self.snippet_chars].split())
            hits.append((mtime, rel, snippet))
        hits.sort(key=lambda h: h[0], reverse=True)
        lines = [f"- {rel}: {snippet}".rstrip(": ") for _m, rel, snippet in hits[:lim]]
        return mark_untrusted("Obsidian vault", "\n".join(lines) or "No matching notes.")

    def read(self, rel_path: str) -> str:
        root = self._root()
        rel = str(rel_path or "").strip()
        parts = Path(rel).parts
        if (not rel or os.path.isabs(rel) or ".." in parts or any(p.startswith(".") for p in parts)
                or not rel.lower().endswith(".md")):
            raise ConnectorError("note path must be a relative .md path inside the vault")
        target = root.joinpath(*parts)
        cursor = root
        for part in parts:  # refuse symlinks anywhere along the path
            cursor = cursor / part
            if cursor.is_symlink():
                raise ConnectorError("symlinks are not followed inside the vault")
        try:
            resolved = target.resolve()
            resolved.relative_to(root)
        except (OSError, ValueError):
            raise ConnectorError("note path escapes the vault") from None
        if not resolved.is_file():
            raise ConnectorError("note not found")
        text = self._read_text(resolved)
        return mark_untrusted(f"Obsidian note {rel}", clean_text(text, 6000))
