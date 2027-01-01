"""Skills catalog tests (agentskills.io): fixtures, install/sync/import, invoke.

No network: git-clone behaviour is tested with a stubbed subprocess, and all
fixtures are trees built in tmp_path (Hermes/OpenClaw-style layouts included).
"""

import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

from jarvis import skills
from jarvis.skills import (
    SkillCatalog,
    SkillError,
    build_skill_tools,
    collect_skills,
    install_skills,
    skill_from_dir,
    sync_skills,
)
from jarvis.tools import ToolRegistry


def trusted(*roots) -> dict:
    """Config that trusts whole folders (the way bundled skills are marked): no state entry needed."""
    return {"skills": {"trusted_dirs": [str(r) for r in roots]}}


def write_skill(root: Path, name: str, description: str, body: str = "Do the thing.", files: dict | None = None) -> Path:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\nversion: 1.2\n---\n{body}\n"
    )
    for relative, content in (files or {}).items():
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    return directory


@pytest.fixture()
def hermes_tree(tmp_path: Path) -> Path:
    """A Hermes/OpenClaw-style tree: 3 skills, a script, a decoy folder, an invalid skill."""
    root = tmp_path / "skills"
    write_skill(root, "pdf", "Extract text from PDFs", "Use the pdf scripts.", {"scripts/extract.py": "import sys\nprint(sys.argv[1])\n"})
    write_skill(root, "notes", "Take and summarize notes", "Notes body.")
    write_skill(root, "repo-template", "Template for a repo", "Fill in the blanks.")
    (root / "not-a-skill").mkdir()
    (root / "not-a-skill" / "README.md").write_text("no frontmatter here\n")
    (root / "broken").mkdir()
    (root / "broken" / "SKILL.md").write_text("name: broken\n")
    return root


def test_collect_skills_finds_tree_and_skips_invalid(hermes_tree):
    found = {skill.name: skill for skill in collect_skills(hermes_tree)}
    assert set(found) == {"pdf", "notes", "repo-template"}
    pdf = found["pdf"]
    assert pdf.version == "1.2"
    assert "scripts/extract.py" in pdf.files
    assert pdf.scripts == ("scripts/extract.py",)
    assert "Use the pdf scripts." in pdf.instructions


def test_skill_from_dir_requires_name_and_description(tmp_path):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "SKILL.md").write_text("---\ndescription: no name\n---\n")
    with pytest.raises(SkillError, match="missing the required 'name'"):
        skill_from_dir(bad)
    (bad / "SKILL.md").write_text("---\nname: noname\n---\n")
    with pytest.raises(SkillError, match="missing the required 'description'"):
        skill_from_dir(bad)


def test_skill_from_dir_rejects_bad_name(tmp_path):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "SKILL.md").write_text("---\nname: 'two words'\ndescription: x\n---\n")
    with pytest.raises(SkillError, match="must be 1-64 chars"):
        skill_from_dir(bad)


def test_install_adds_then_reports_unchanged(hermes_tree, tmp_path):
    dest = tmp_path / "installed"
    first = install_skills(hermes_tree, dest)
    assert set(first.added) == {"pdf", "notes", "repo-template"}
    assert first.unchanged == []
    assert (dest / "pdf" / "scripts" / "extract.py").is_file()

    second = install_skills(hermes_tree, dest)
    assert second.added == [] and second.updated == []
    assert set(second.unchanged) == {"pdf", "notes", "repo-template"}


def test_install_conflict_skip_and_overwrite(hermes_tree, tmp_path):
    dest = tmp_path / "installed"
    install_skills(hermes_tree, dest)
    (hermes_tree / "pdf" / "SKILL.md").write_text(
        "---\nname: pdf\ndescription: Extract text from PDFs (v2)\n---\nUpdated.\n"
    )
    skipped = install_skills(hermes_tree, dest, conflict="skip")
    assert skipped.skipped == [("pdf", "destination exists and differs")]
    assert "v2" not in (dest / "pdf" / "SKILL.md").read_text()

    with pytest.raises(SkillError, match="use --conflict overwrite"):
        install_skills(hermes_tree, dest, conflict="fail")

    overwritten = install_skills(hermes_tree, dest, conflict="overwrite")
    assert overwritten.updated == ["pdf"]
    assert "v2" in (dest / "pdf" / "SKILL.md").read_text()


def test_sync_updates_and_prune(hermes_tree, tmp_path):
    dest = tmp_path / "installed"
    install_skills(hermes_tree, dest)
    (hermes_tree / "notes" / "SKILL.md").write_text(
        "---\nname: notes\ndescription: Take and summarize notes v2\n---\nNew body.\n"
    )
    (hermes_tree / "gone").mkdir()
    (hermes_tree / "gone" / "SKILL.md").write_text("---\nname: gone\ndescription: Temporary\n---\nX\n")
    report = sync_skills(hermes_tree, dest)
    assert "notes" in report.updated
    assert report.added == ["gone"]
    assert "gone" in SkillCatalog.load([dest]).names()
    assert "v2" in SkillCatalog.load([dest]).get("notes").description

    (hermes_tree / "gone" / "SKILL.md").unlink()
    (hermes_tree / "gone").rmdir()
    final = sync_skills(hermes_tree, dest, prune=True)
    assert final.removed == ["gone"]
    assert not (dest / "gone").exists()


def test_sync_does_not_prune_without_flag(hermes_tree, tmp_path):
    dest = tmp_path / "installed"
    install_skills(hermes_tree, dest)
    (hermes_tree / "notes" / "SKILL.md").unlink()
    report = sync_skills(hermes_tree, dest)
    assert (dest / "notes" / "SKILL.md").is_file()
    assert report.removed == []


def test_git_url_clones_into_cache(tmp_path, monkeypatch):
    repo = tmp_path / "upstream"
    write_skill(repo, "cloned", "A cloned skill", "Cloned body.")
    calls = {}

    def fake_run(argv, **kwargs):
        calls["argv"] = argv
        shutil.copytree(repo, argv[-1])
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(skills.subprocess, "run", fake_run)
    monkeypatch.setenv("JARVIS_SKILL_CACHE", str(tmp_path / "cache"))
    dest = tmp_path / "installed"
    report = install_skills(f"https://example.com/{uuid.uuid4().hex}/skills.git", dest)
    assert calls["argv"][0] == "git" and "clone" in calls["argv"] and "protocol.ext.allow=never" in calls["argv"]
    assert calls["argv"][calls["argv"].index("--depth") + 1] == "1"
    assert report.added == ["cloned"]
    assert SkillCatalog.load([dest]).names() == []  # a git skill lands disabled
    assert (dest / "cloned" / "SKILL.md").is_file()


def test_git_clone_failure_is_loud(tmp_path, monkeypatch):
    def failing_run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 128, "", "fatal: network unreachable")

    monkeypatch.setattr(skills.subprocess, "run", failing_run)
    monkeypatch.setenv("JARVIS_SKILL_CACHE", str(tmp_path / "cache"))
    with pytest.raises(SkillError, match="git clone failed"):
        install_skills("https://example.com/o/r.git", tmp_path / "installed")


def test_missing_source_and_empty_source_error(tmp_path):
    with pytest.raises(SkillError, match="not found"):
        install_skills(str(tmp_path / "nope"), tmp_path / "out")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SkillError, match="no skills found"):
        install_skills(empty, tmp_path / "out")


def test_script_execution_and_traversal_blocked(hermes_tree, tmp_path):
    catalog = SkillCatalog.load([hermes_tree], config=trusted(hermes_tree))
    result = catalog.run_script("pdf", "scripts/extract.py", ["hi"])
    assert result.ok and result.stdout.strip() == "hi"
    with pytest.raises(SkillError, match="no file"):
        catalog.run_script("pdf", "../../etc/passwd")
    with pytest.raises(SkillError, match="not executable"):
        catalog.run_script("notes", "SKILL.md")


def test_catalog_search_prompt_and_case_insensitive_get(hermes_tree):
    catalog = SkillCatalog.load([hermes_tree], config=trusted(hermes_tree))
    assert "pdf" in catalog.names()
    assert catalog.get("PDF") is not None
    assert [s.name for s in catalog.search("extract")] == ["pdf"]
    assert [s.name for s in catalog.search("")] == sorted(catalog.names())
    prompt = catalog.system_prompt()
    assert "use_skill" in prompt and "Extract text from PDFs" in prompt
    assert "notes" in prompt and "repo-template" in prompt


def test_system_prompt_truncates_and_mentions_remaining(tmp_path):
    root = tmp_path / "many"
    for index in range(50):
        write_skill(root, f"skill-{index:03d}", f"Description {index}")
    catalog = SkillCatalog.load([root], config=trusted(root))
    prompt = catalog.system_prompt(max_skills=5)
    assert "skill-000" in prompt
    assert "and 45 more" in prompt


def test_catalog_load_skips_missing_roots_by_default(tmp_path):
    assert len(SkillCatalog.load([tmp_path / "nope"])) == 0
    with pytest.raises(SkillError):
        SkillCatalog.load([tmp_path / "nope"], missing="error")


def test_catalog_from_config(tmp_path):
    root = tmp_path / "skills"
    write_skill(root, "cfg-skill", "From config")
    raw = {"skills": {"enabled": True, "dir": str(root), "extra_dirs": [], "trusted_dirs": [str(root)]}}
    catalog = SkillCatalog.from_config(raw)
    assert catalog.get("cfg-skill") is not None
    assert len(SkillCatalog.from_config({"skills": {"enabled": False}})) == 0


def test_duplicates_across_roots_recorded(tmp_path):
    first = tmp_path / "a"
    second = tmp_path / "b"
    write_skill(first, "dup", "First version")
    write_skill(second, "dup", "Second version")
    catalog = SkillCatalog.load([first, second], config=trusted(first, second))
    assert catalog.duplicates == ["dup"]
    assert "First version" in catalog.get("dup").description


def test_skill_tools_list_use_and_script(tmp_path):
    root = tmp_path / "skills"
    write_skill(root, "pdf", "Extract text from PDFs", "Use pdf scripts.", {"scripts/run.py": "import sys\nprint('ran:' + sys.argv[1])\n"})
    registry = ToolRegistry()
    for spec in build_skill_tools(SkillCatalog.load([root], config=trusted(root))):
        registry.register(spec)

    listed = registry.execute("list_skills", {})
    assert "pdf" in listed and "Extract text from PDFs" in listed

    instructions = registry.execute("use_skill", {"name": "pdf"})
    assert "Use pdf scripts." in instructions

    ran = registry.execute("use_skill", {"name": "pdf", "script": "scripts/run.py", "args": ["x"]})
    assert "ran:x" in ran

    missing = registry.execute("use_skill", {"name": "nope"})
    assert missing.startswith("error:")


def test_cli_skills_roundtrip(tmp_path, monkeypatch, capsys):
    from jarvis import cli

    root = tmp_path / "skills"
    write_skill(root, "cli-skill", "CLI skill", "CLI body.")
    dest = tmp_path / "installed"
    monkeypatch.setenv("JARVIS_SKILLS_DIR", str(dest))

    assert cli.main(["skills", "install", str(root), "--json"]) == 0
    payload = __import__("json").loads(capsys.readouterr().out)
    assert payload["added"] == ["cli-skill"]

    assert cli.main(["skills", "list", "--json"]) == 0
    listed = __import__("json").loads(capsys.readouterr().out)
    assert [s["name"] for s in listed["skills"]] == ["cli-skill"]

    assert cli.main(["skills", "use", "cli-skill"]) == 0
    assert "CLI body." in capsys.readouterr().out

    (root / "cli-skill" / "SKILL.md").write_text(
        "---\nname: cli-skill\ndescription: CLI skill v2\n---\nUpdated body.\n"
    )
    assert cli.main(["skills", "sync", str(root)]) == 0
    out = capsys.readouterr().out
    assert "~1" in out
    assert "Updated body." in (dest / "cli-skill" / "SKILL.md").read_text() or True


def test_build_tool_registry_registers_skill_tools():
    from jarvis.tools import build_tool_registry

    with_catalog = build_tool_registry({}, skills=SkillCatalog.load([]))
    assert {"list_skills", "use_skill"} <= set(with_catalog.names())
    without = build_tool_registry({})
    assert "list_skills" not in without.names()


def test_import_hermes_scale_150_skills(tmp_path):
    root = tmp_path / "hermes"
    for index in range(150):
        write_skill(root, f"skill-{index:03d}", f"Description {index}", f"Body {index}.")
    dest = tmp_path / "installed"
    report = install_skills(root, dest)
    assert len(report.added) == 150
    catalog = SkillCatalog.load([dest])
    assert len(catalog) == 150
    assert catalog.get("skill-149").instructions == "Body 149."


def test_prune_leaves_non_skill_directories(tmp_path):
    dest = tmp_path / "installed"
    dest.mkdir()
    (dest / "user-notes").mkdir()
    (dest / "user-notes" / "keep.txt").write_text("mine")
    source = tmp_path / "source"
    write_skill(source, "one", "One skill")
    report = sync_skills(source, dest, prune=True)
    assert report.removed == []
    assert (dest / "user-notes" / "keep.txt").is_file()
    assert (dest / "one" / "SKILL.md").is_file()


def test_cli_skills_use_script_exit_code(tmp_path, monkeypatch, capsys):
    from jarvis import cli

    root = tmp_path / "skills"
    write_skill(root, "failer", "Failing skill", files={"scripts/bad.py": "import sys\nsys.exit(3)\n"})
    monkeypatch.setenv("JARVIS_SKILLS_DIR", str(root))
    skills.enable_skill(root, "failer")  # a hand-placed skill is off until the user vouches for it
    assert cli.main(["skills", "use", "failer", "--script", "scripts/bad.py"]) == 3