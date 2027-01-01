"""Row 2400 lane K4: one version source (pyproject + git + build info)."""

import json
import subprocess

from jarvis import version


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t", "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
                        "HOME": str(repo)})


def make_repo(tmp_path, ver="1.2.3"):
    (tmp_path / "pyproject.toml").write_text(f'[project]\nname = "x"\nversion = "{ver}"\n')
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "add", "pyproject.toml")
    git(tmp_path, "commit", "-q", "-m", "first")
    return tmp_path


def test_pyproject_version_is_the_single_source(tmp_path):
    root = make_repo(tmp_path, "9.8.7")
    assert version.read_pyproject_version(root) == "9.8.7"
    assert version.get_version(root)["version"] == "9.8.7"


def test_git_commit_branch_and_dirty_flag(tmp_path):
    root = make_repo(tmp_path)
    info = version.get_version(root)
    assert info["branch"] == "main" and len(info["commit"]) >= 7 and info["dirty"] is False
    (root / "pyproject.toml").write_text('[project]\nname = "x"\nversion = "1.2.3"\n# change\n')
    assert version.get_version(root)["dirty"] is True


def test_no_git_falls_back_to_build_info_file(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\nversion = "2.0.0"\n')
    (tmp_path / ".build-info.json").write_text(json.dumps({"commit": "abc1234", "branch": "main", "built": "2026-12-16"}))
    info = version.get_version(tmp_path)
    assert info["commit"] == "abc1234" and info["source"] == "build-info"
    assert "2.0.0" in version.version_string(tmp_path) and "abc1234" in version.version_string(tmp_path)


def test_nothing_known_is_still_a_string(tmp_path):
    info = version.get_version(tmp_path)
    assert info["version"] and info["commit"] == ""
    assert isinstance(version.version_string(tmp_path), str)


def test_broken_build_info_is_ignored(tmp_path):
    (tmp_path / ".build-info.json").write_text("{not json")
    assert version.get_version(tmp_path)["commit"] == ""
