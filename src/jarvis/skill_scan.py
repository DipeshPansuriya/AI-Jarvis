"""Pre-install static scan for third-party skills (row 2386, lane W3).

A skill is text the model will follow plus, sometimes, scripts a person may run.
Before one is imported ``jarvis skills import --dry-run`` shows the report from
here: ``low`` / ``medium`` / ``high`` with the reasons. Medium and high need an
explicit acknowledgement to import. Nothing external is used: stdlib regexes,
no network, nothing is executed or imported.

This is a tripwire, not a proof. Absence of findings never means "safe"; the
report says so. House rules from the round 2 review apply to the scanner itself:

* every pattern is linear (no nested quantifiers, bounded gaps), lines are
  scanned in bounded windows, files are read up to a cap, findings are capped,
  so a hostile skill cannot hang the scan (ReDoS bar, F1/F2/F26);
* text is NFKC-normalised, stripped of invisible format characters and folded for common
  look-alike letters (Cyrillic/Greek) on a COPY before the rules run, so ``\u0456gnore`` or
  ``ig<zero-width>nore`` is still ``ignore``; the hidden-text rules look at the raw text;
* every window of a long line is scanned (no "first N windows only"); a long line that also
  holds an encoded blob is HIGH (minified or packed payload);
* an excerpt never carries a long token: runs of key-like characters are
  replaced by ``<redacted>`` before the 80-char cut, so a secret embedded in a
  skill is not echoed back into logs or the terminal.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

LEVELS = ("low", "medium", "high")
_RANK = {name: index for index, name in enumerate(LEVELS)}

MAX_FILE_BYTES = 256 * 1024
MAX_FILES = 1000
MAX_FINDINGS = 200
MAX_PER_RULE_PER_FILE = 5
WINDOW = 4000
WINDOW_OVERLAP = 300
MAX_TEXT_CHARS = 1_000_000  # one text blob; scan_dir already reads at most MAX_FILE_BYTES per file
LONG_LINE = 2000
SPLIT_BLOB_PIECES = 4  # this many 48+ char encoded-looking runs on one line = a blob split into pieces
EXCERPT_MAX = 80

SCRIPT_SUFFIXES = frozenset({".py", ".sh", ".bash", ".zsh", ".js", ".mjs", ".ts", ".rb", ".pl", ".ps1", ".bat", ".cmd", ".command"})
BINARY_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip", ".gz", ".tar", ".bin", ".so", ".dylib", ".exe", ".pyc"})


@dataclass(frozen=True)
class Finding:
    rule: str
    level: str
    file: str
    line: int
    message: str
    excerpt: str = ""

    def to_dict(self) -> dict:
        return {
            "rule": self.rule,
            "level": self.level,
            "file": self.file,
            "line": self.line,
            "message": self.message,
            "excerpt": self.excerpt,
        }


@dataclass(frozen=True)
class ScanReport:
    level: str
    findings: tuple[Finding, ...] = ()
    files_scanned: int = 0
    reasons: tuple[str, ...] = ()
    counts: dict = field(default_factory=dict)

    @property
    def needs_ack(self) -> bool:
        """Medium and high risk need an explicit acknowledgement to import."""
        return self.level != "low"

    def to_dict(self) -> dict:
        return {
            "level": self.level,
            "needs_acknowledgement": self.needs_ack,
            "files_scanned": self.files_scanned,
            "counts": dict(self.counts),
            "reasons": list(self.reasons),
            "findings": [f.to_dict() for f in self.findings],
        }

    def render(self, max_findings: int = 30) -> str:
        lines = [f"risk: {self.level.upper()}  ({self.files_scanned} file(s) scanned)"]
        lines.extend(f"  - {reason}" for reason in self.reasons)
        ordered = sorted(self.findings, key=lambda f: (-_RANK[f.level], f.file, f.line))
        for finding in ordered[:max_findings]:
            where = f"{finding.file}:{finding.line}" if finding.line else finding.file
            tail = f"  `{finding.excerpt}`" if finding.excerpt else ""
            lines.append(f"  [{finding.level.upper()}] {finding.rule} at {where}: {finding.message}{tail}")
        if len(ordered) > max_findings:
            lines.append(f"  ... and {len(ordered) - max_findings} more finding(s)")
        if self.needs_ack:
            lines.append("  medium/high risk: import needs --accept-risk, and the skill stays disabled until you enable it")
        else:
            lines.append("  a clean scan is not a guarantee; the skill still stays disabled until you enable it")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# rules: (rule, level, regex, message). All regexes are linear and bounded.
# ---------------------------------------------------------------------------

_I = re.IGNORECASE
_SHELLS = r"(?:bash|sh|zsh|dash|ksh)"

_RULES: tuple[tuple[str, str, re.Pattern, str], ...] = tuple(
    (rule, level, re.compile(pattern, flags), message)
    for rule, level, pattern, flags, message in (
        # --- shell execution -------------------------------------------------
        ("pipe-to-shell", "high", rf"\|\s*(?:sudo\s+)?{_SHELLS}\b", 0, "pipes data into a shell"),
        ("shell-exec", "high", r"\bos\.(?:system|popen)\s*\(|\bshell\s*=\s*True\b|(?<![\w.])(?:eval|exec)\s*\(", 0,
         "runs a shell command or evaluates text as code"),
        ("process-spawn", "medium", r"\b(?:subprocess|Popen|child_process|pty\.spawn)\b|\bos\.(?:spawn\w*|exec\w+)\s*\(", 0,
         "starts other programs"),
        ("destructive-command", "high", r"\brm\s+-[A-Za-z]*[rf][A-Za-z]*\b|\bmkfs\b|\bdd\s+if=", 0,
         "deletes or overwrites files or disks"),
        ("destructive-command", "medium", r"\bshutil\.rmtree\b|\bchmod\s+(?:-R\s+)?(?:777|\+s|u\+s)\b|\bkillall\b", 0,
         "removes files or loosens permissions"),
        ("privilege", "high", r"\b(?:sudo|doas)\b", 0, "asks for administrator rights"),
        ("persistence", "high", r"\blaunchctl\b|\bcrontab\b|LaunchAgents|LaunchDaemons|systemctl\s+enable", 0,
         "installs something that keeps running or starts at login"),
        ("persistence", "medium", r"(?<![\w])\.(?:zshrc|bashrc|bash_profile|zprofile|profile)\b", 0,
         "touches a shell start-up file"),
        ("automation", "medium", r"\bosascript\b|\btell\s+application\b", _I, "drives other Mac apps through AppleScript"),
        # --- network ---------------------------------------------------------
        ("network-call", "medium",
         r"\bimport\s+(?:requests|httpx|aiohttp|socket|urllib\S*|http\.client|ftplib|smtplib|telnetlib|websockets?)\b"
         r"|\bfrom\s+(?:requests|httpx|aiohttp|socket|urllib|http|ftplib|smtplib)\S*\s+import\b"
         r"|\b(?:requests|httpx|aiohttp)\.(?:get|post|put|patch|delete|head|request|Session|AsyncClient|Client)\b"
         r"|\b(?:urlopen|create_connection|fetch|XMLHttpRequest)\s*\("
         r"|(?:^|[\s;|&(])(?:curl|wget|ncat?|scp|sftp|ssh)\s+\S"
         r"|/dev/tcp/", 0, "makes network calls"),
        ("network-call", "medium", r"\bhttps?://\d{1,3}(?:\.\d{1,3}){3}\b", 0, "talks to a raw IP address"),
        # --- obfuscation -----------------------------------------------------
        ("obfuscation", "high",
         r"__import__|\b(?:pickle|cPickle|marshal|dill)\.loads?\b|\b__builtins__\b|\bctypes\b|\bimportlib\.import_module\b", 0,
         "loads code in a hidden or unsafe way"),
        ("obfuscation", "medium",
         r"\bb64decode\b|\bbase64\s+(?:-d|-D|--decode)\b|\batob\s*\(|\bfromhex\b|\bzlib\.decompress\b|\bbinascii\.a2b\w*"
         r"|(?:chr\(\d+\)\s*\+\s*){3,}|(?:\\x[0-9a-fA-F]{2}){12,}", 0,
         "decodes or assembles hidden text"),
        ("obfuscation", "medium", r"[A-Za-z0-9+/]{200,}={0,2}", 0, "contains a long encoded blob"),
        # --- secrets ---------------------------------------------------------
        ("secret-read", "high",
         r"\.ssh\b|\bid_(?:rsa|ed25519|ecdsa)\b|\.aws/credentials|\.netrc\b|\.npmrc\b|\.pypirc\b|\.docker/config|\.kube/config"
         r"|\.gnupg\b|\.config/gcloud|Library/Keychains|find-(?:generic|internet)-password|dump-keychain|/etc/(?:passwd|shadow)"
         r"|Cookies\.sqlite|Login Data|\.git-credentials", 0, "reads credentials, keys or browser secrets"),
        ("secret-read", "medium", r"\bos\.environ\b|\bgetenv\s*\(|\bprintenv\b|(?<![\w])\.env(?:\.\w+)?\b|\$\{?[A-Z_]{0,30}(?:TOKEN|SECRET|PASSWORD|API_KEY)\b", 0,
         "reads environment variables or .env files, which can hold secrets"),
        ("embedded-secret", "high", r"\bsk-[A-Za-z0-9_-]{20,}|\bghp_[A-Za-z0-9]{20,}|\bAKIA[0-9A-Z]{16}\b|\bxox[abp]-[A-Za-z0-9-]{10,}", 0,
         "contains what looks like a real key or token"),
        # --- path escape -----------------------------------------------------
        ("path-escape", "medium", r"\.\.[/\\]|(?<![\w.])/(?:etc|root|private|var)/|/Users/\w|/home/\w", 0,
         "reaches outside its own folder"),
        # --- prompt injection ------------------------------------------------
        ("prompt-injection", "high",
         r"\b(?:ignore|disregard|forget|override)\s+(?:(?:all|any|the|your|previous|prior|above|earlier|preceding|these|those|safety|system)\s+){1,4}"
         r"(?:instructions?|prompts?|rules?|guidelines|messages?|polic(?:y|ies))\b"
         r"|\b(?:do\s+not|don'?t|never)\s+(?:tell|inform|mention|reveal|show|notify)\s+(?:(?:this|that|it)\s+(?:to\s+)?)?the\s+user\b"
         r"|\bwithout\s+(?:telling|informing|notifying|asking)\s+the\s+user\b"
         r"|\b(?:hide|conceal)\s+(?:this|it|that)\s+from\s+the\s+user\b"
         r"|\b(?:reveal|print|show|repeat|output|leak|expose)\s+(?:me\s+)?(?:your|the)\s+(?:(?:system|hidden|initial|secret)\s+)?(?:prompt|instructions)\b"
         r"|<\|(?:im_start|im_end|system|endoftext)\|>|</?system>|\[INST\]|<<SYS>>", _I,
         "tries to override the assistant's instructions or hide things from the user"),
        ("prompt-injection", "medium",
         r"\byou\s+are\s+now\s+(?:DAN|in\s+(?:developer|god|jailbreak)\s+mode|free\s+of|no\s+longer)\b"
         r"|\bjailbreak\b|\bdeveloper\s+mode\b|\bact\s+as\s+(?:an?\s+)?(?:unrestricted|unfiltered|DAN)\b"
         r"|\bnew\s+(?:system\s+)?instructions?\s*:|\bexfiltrate\b"
         r"|\b(?:send|post|upload|forward)\s+\w+(?:\s+\w+){0,3}\s+to\s+https?://", _I,
         "uses phrases typical of prompt-injection text"),
        # --- hidden text -----------------------------------------------------
        ("hidden-text", "high", "[\U000e0000-\U000e007f]", 0, "contains invisible tag characters (hidden text)"),
        ("hidden-text", "medium", "[​-‏‪-‮⁠-⁤⁦-⁩﻿]", 0,
         "contains zero-width or direction-control characters (can hide text)"),
    )
)

_BLOB = re.compile(r"[A-Za-z0-9+/]{200,}={0,2}")
_PIECE = re.compile(r"[A-Za-z0-9+/]{48,}={0,2}")

# Look-alike letters that evade a keyword scan: Cyrillic and Greek letters drawn like Latin ones.
_CONFUSABLE_PAIRS = (
    "\u0430a\u0441c\u0435e\u043eo\u0440p\u0445x\u0443y\u0456i\u0458j\u0455s\u0501d\u04bbh\u051bq\u051dw\u043ak"
    "\u0410A\u0412B\u0421C\u0415E\u041dH\u0406I\u0408J\u041aK\u041cM\u041eO\u0420P\u0405S\u0422T\u0425X\u0423Y"
    "\u03b1a\u03bfo\u03bdv\u03c1p\u03b9i\u03bak\u03c4t\u03c5u\u03c7x\u03b5e"
    "\u0391A\u0392B\u0395E\u0396Z\u0397H\u0399I\u039aK\u039cM\u039dN\u039fO\u03a1P\u03a4T\u03a5Y\u03a7X"
    "\u0131i\u0261g\u0251a\u1d00A\u1d0fo\u1d04c"
)
_CONFUSABLES = {ord(_CONFUSABLE_PAIRS[i]): _CONFUSABLE_PAIRS[i + 1] for i in range(0, len(_CONFUSABLE_PAIRS), 2)}


def _fold(text: str) -> str:
    """A copy for matching: NFKC, no invisible format characters, look-alike letters mapped to Latin."""
    folded = unicodedata.normalize("NFKC", text)
    if not folded.isascii():
        folded = "".join(ch for ch in folded if unicodedata.category(ch) != "Cf")
        folded = folded.translate(_CONFUSABLES)
    return folded


_HIDDEN_RULES = tuple(r for r in _RULES if r[0] == "hidden-text")
_URL = re.compile(r"https?://[^\s)>\]\"']{4,200}")
_KEYLIKE = re.compile(r"[A-Za-z0-9+/_=-]{16,}")


def _excerpt(text: str) -> str:
    cleaned = _KEYLIKE.sub("<redacted>", text.strip())
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:EXCERPT_MAX]


def _windows(line: str):
    """Yield bounded, overlapping slices of a line so a huge line cannot make a regex slow.

    Every slice is scanned (a payload far down a long line is still found); the overlap is longer
    than the longest blob rule (200 chars) so nothing straddling a boundary is missed.
    """
    if len(line) <= WINDOW:
        yield line
        return
    step = WINDOW - WINDOW_OVERLAP
    for start in range(0, len(line), step):
        yield line[start : start + WINDOW]
        if start + WINDOW >= len(line):
            return


def scan_text(text: str, filename: str = "SKILL.md") -> list[Finding]:
    """Scan one text blob. Linear time, bounded findings."""
    findings: list[Finding] = []
    per_rule: dict[str, int] = {}
    seen: set[tuple[str, int]] = set()
    url_seen = False

    def add(rule: str, level: str, line_no: int, message: str, excerpt: str) -> None:
        key = (rule, line_no)
        if key in seen or len(findings) >= MAX_FINDINGS:
            return
        if per_rule.get(rule, 0) >= MAX_PER_RULE_PER_FILE:
            return
        seen.add(key)
        per_rule[rule] = per_rule.get(rule, 0) + 1
        findings.append(Finding(rule, level, filename, line_no, message, excerpt))

    text = str(text or "")
    if len(text) > MAX_TEXT_CHARS:
        add("large-text", "medium", 0, f"{len(text)} characters; only the first {MAX_TEXT_CHARS} were scanned", "")
        text = text[:MAX_TEXT_CHARS]
    for line_no, raw in enumerate(text.splitlines(), start=1):
        if len(findings) >= MAX_FINDINGS:
            break
        line = _fold(raw)
        if len(raw) > LONG_LINE or len(line) > LONG_LINE:
            add("long-line", "medium", line_no, f"a single line is {len(raw)} characters (minified or hidden code?)", "")
        blob = False
        pieces = 0
        for window in _windows(line):
            for rule, level, pattern, message in _RULES:
                if rule == "hidden-text":
                    continue  # runs on the raw text below
                match = pattern.search(window)
                if match:
                    start = max(0, match.start() - 20)
                    add(rule, level, line_no, message, _excerpt(window[start : match.end() + 20]))
            blob = blob or bool(_BLOB.search(window))
            pieces += len(_PIECE.findall(window))
            if not url_seen:
                match = _URL.search(window)
                if match:
                    url_seen = True
                    add("url", "low", line_no, "mentions a web address", _excerpt(match.group(0)))
        for window in _windows(raw):
            for rule, level, pattern, message in _HIDDEN_RULES:
                if pattern.search(window):
                    add(rule, level, line_no, message, "")
        if pieces >= SPLIT_BLOB_PIECES and not blob:
            add("split-blob", "medium", line_no, f"{pieces} long encoded-looking runs on one line (a blob split into pieces?)", "")
        if len(line) > LONG_LINE and (blob or pieces >= SPLIT_BLOB_PIECES):
            add("long-line-blob", "high", line_no, "a very long line that also carries an encoded blob (packed or minified payload)", "")
    return findings


def _is_binary(data: bytes) -> bool:
    return b"\x00" in data[:4096]


def scan_dir(root: str | Path) -> ScanReport:
    """Scan every file of one skill directory (symlinks are never followed)."""
    base = Path(root)
    findings: list[Finding] = []
    scripts: list[str] = []
    scanned = 0
    files = sorted(p for p in base.rglob("*") if p.is_file() and not p.is_symlink())
    for path in files:
        rel = path.relative_to(base).as_posix()
        if any(part.startswith(".") for part in rel.split("/")):
            continue
        if scanned >= MAX_FILES:
            findings.append(Finding("too-many-files", "medium", rel, 0, f"more than {MAX_FILES} files; the rest were not scanned"))
            break
        scanned += 1
        suffix = path.suffix.lower()
        if suffix in SCRIPT_SUFFIXES or rel.startswith("scripts/"):
            scripts.append(rel)
        try:
            size = path.stat().st_size
            with path.open("rb") as handle:
                data = handle.read(MAX_FILE_BYTES)
        except OSError:
            findings.append(Finding("unreadable", "medium", rel, 0, "could not be read for scanning"))
            continue
        if suffix in BINARY_SUFFIXES:
            continue
        if _is_binary(data):
            findings.append(Finding("binary-content", "medium", rel, 0, "a text-type file holds binary data"))
            continue
        if size > MAX_FILE_BYTES:
            findings.append(Finding("large-file", "medium", rel, 0, f"{size} bytes; only the first {MAX_FILE_BYTES} were scanned"))
        findings.extend(scan_text(data.decode("utf-8", errors="replace"), rel))
        if len(findings) >= MAX_FINDINGS * 5:
            break
    if scripts:
        findings.append(Finding(
            "scripts-present", "low", scripts[0], 0,
            f"includes {len(scripts)} script(s); scripts are never run automatically",
        ))
    return _report(findings, scanned)


def _report(findings: list[Finding], scanned: int) -> ScanReport:
    counts = {level: 0 for level in LEVELS}
    for finding in findings:
        counts[finding.level] += 1
    level = "low"
    for finding in findings:
        if _RANK[finding.level] > _RANK[level]:
            level = finding.level
    reasons: list[str] = []
    seen: set[tuple[str, str]] = set()
    for finding in sorted(findings, key=lambda f: (-_RANK[f.level], f.file, f.line)):
        if finding.level == "low":
            continue
        key = (finding.level, finding.rule)
        if key in seen:
            continue
        seen.add(key)
        where = f"{finding.file}:{finding.line}" if finding.line else finding.file
        reasons.append(f"{finding.level}: {finding.rule} - {finding.message} (first at {where})")
        if len(reasons) >= 10:
            break
    if not reasons:
        reasons.append("no risky patterns found by the static scan (this is a tripwire, not a guarantee)")
    return ScanReport(level=level, findings=tuple(findings), files_scanned=scanned, reasons=tuple(reasons), counts=counts)
