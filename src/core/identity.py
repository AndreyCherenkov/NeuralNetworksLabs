import subprocess
from pathlib import Path
from uuid import uuid4

from src.core.config_resolver import Config
from src.core.files import digest, file_hash


def git_bytes(*args: str) -> bytes:
    """Preserve patch contents independently of the system code page."""
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)


def git(*args: str) -> str:
    """Read Git metadata, retaining undecodable bytes in file names."""
    return git_bytes(*args).decode("utf-8", errors="surrogateescape").rstrip("\r\n")


def working_tree_diff() -> bytes:
    return git_bytes(
        "diff",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--binary",
        "HEAD",
        "--",
        "src",
        "configs",
        "pyproject.toml",
        "requirements.lock",
    )


def code_state() -> dict:
    paths = sorted(Path("src").rglob("*.py")) + [Path("configs/profile_specs.yml")]
    source_hash = digest({path.as_posix(): file_hash(path) for path in paths})
    try:
        if Path(git("rev-parse", "--show-toplevel")).resolve() != Path.cwd().resolve():
            raise ValueError("outside project")
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (ValueError, OSError, subprocess.CalledProcessError):
        commit = None
        dirty = None
    return {"commit": commit, "dirty": dirty, "source_hash": source_hash}


def experiment_id(cfg: Config, code: dict, data: dict) -> str:
    return digest(
        {"code": code, "config": cfg.model_dump(), "data": data, "seed": cfg.experiment.seed}
    )


def create_run(root: Path, exp_id: str) -> Path:
    path = root / f"{exp_id}_{uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path
