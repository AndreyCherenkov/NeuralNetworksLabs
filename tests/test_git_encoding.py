"""Regression coverage for local Windows code pages and exact patch bytes."""

import shutil
import subprocess
from pathlib import Path

import pytest

from src.core.identity import git, working_tree_diff


@pytest.mark.skipif(not shutil.which("git"), reason="Git is required for a real working tree")
def test_git_diff_is_byte_exact(tmp_path: Path, monkeypatch):
    folder = tmp_path / "Исследование"
    folder.mkdir()
    monkeypatch.chdir(folder)
    git("init", "-q")
    git("config", "core.autocrlf", "false")
    source = Path("src/model.py")
    source.parent.mkdir()
    source.write_bytes(b"# baseline\n")
    git("add", source.as_posix())
    git(
        "-c", "user.name=Tester", "-c", "user.email=test@localhost", "commit", "-qm", "baseline"
    )
    change = "# Изменение".encode() + b"\n# \x98\n"
    source.write_bytes(change)
    patch = working_tree_diff()
    assert Path(git("rev-parse", "--show-toplevel")).resolve() == folder.resolve()
    with pytest.raises(UnicodeDecodeError):
        patch.decode("cp1251")
    assert b"+# " + "Изменение".encode() in patch
    assert b"+# \x98\n" in patch
    subprocess.run(["git", "apply", "--reverse", "--check", "-"], input=patch, check=True)
