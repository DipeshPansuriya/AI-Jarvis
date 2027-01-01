"""Small shared definitions live in leaf modules, so their users do not import big modules back."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "jarvis"

LEAVES = ["tool_spec", "redaction", "net_address", "basics", "doctor_check", "ui/fonts"]

# module -> modules it must not import, at load time or inside a function
NO_IMPORT = {
    **{name: ["tools"] for name in (
        "app_notes", "browser_guard", "calendar", "clipboard", "file_intelligence", "mail", "media",
        "screen", "skills", "timers", "capability_tools", "mcp_client")},
    "text_redact": ["dashboard_data"],
    "egress": ["browser_guard"],
    "doctor_secrets": ["doctor"],
    "secrets": ["channels.telegram"],
    "ui/agent_page": ["desktop_qt"],
    "ui/teams_page": ["desktop_qt"],
    "ui/things_page": ["desktop_qt"],
    "ui/settings_page": ["desktop_qt"],
}


def imported_modules(name: str) -> set[str]:
    """Names of the jarvis modules a module imports, relative to the package."""
    path = SRC / f"{name}.py"
    package = ["jarvis", *name.split("/")[:-1]]
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            module = ".".join(base + ([node.module] if node.module else []))
            found.add(module)
            found.update(f"{module}.{alias.name}" for alias in node.names)
    return {m.removeprefix("jarvis.") for m in found if m.startswith("jarvis.")}


@pytest.mark.parametrize("name", LEAVES)
def test_leaf_modules_import_nothing_from_the_package(name):
    assert imported_modules(name) == set()


@pytest.mark.parametrize("name", sorted(NO_IMPORT))
def test_module_does_not_import_back(name):
    assert imported_modules(name) & set(NO_IMPORT[name]) == set()
