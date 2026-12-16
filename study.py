"""Orchestrate independent CLI processes. Run from the repository root."""

import argparse
import itertools
import os
import shutil
import subprocess
import sys
from pathlib import Path

from src.core.config_resolver import DEFAULT_CONFIG, resolve_config
from src.core.files import read_json, write_json
from src.engine.ablation import continue_without_state
from src.profile_gen import DEFAULT_PROFILE

N_SEEDS = 5
MAX_SEEDS = 15
CLOSE_GAP = 0.001
WORKERS = 2


def cli(module: str, *args) -> str:
    output = subprocess.check_output(
        [sys.executable, "-m", "src." + module, *map(str, args)],
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        encoding="utf-8",
    )
    return output.strip().splitlines()[-1]


def close_pair(paths: list[Path]) -> tuple[Path, Path] | None:
    scores = {p: read_json(p / "summary.json")["val_accuracy"] for p in paths}
    for a, b in itertools.combinations(paths, 2):
        if abs(scores[a] - scores[b]) < CLOSE_GAP - 1e-12:
            return a, b
    return None


def restart(args: list, half: int) -> Path:
    path = Path(cli("train", *args, "--until", half))
    shutil.copyfile(path / "checkpoints/last.pt", path / "checkpoints/half.pt")
    cli("train", "--resume", path)
    return path


def series(config: Path, profile: Path, mode: Path | None = None) -> dict:
    cfg = resolve_config(config, profile, mode)
    options = ["--config", config, "--profile", profile]
    if mode:
        options.extend(["--mode", mode])
    root = Path(cfg.logging.root)
    if cfg.train.epochs < 2:
        raise ValueError("The restart test requires two or more epochs")
    index = {}

    def record(label: str, path: Path):
        index[label] = path.as_posix()
        print(label, path, flush=True)
        write_json(Path("reports") / f"series_{cfg.mode}.json", index)

    def launch(label: str, *extra):
        record(label, Path(cli("train", *options, *extra)))

    if cfg.mode == "A":
        launch("E0")
        cli("evaluate", "--root", root, "--run", Path(index["E0"]).name)
    launch("E1a")
    launch("E1b")
    launch("E3a")
    resumed = restart(options, cfg.train.epochs // 2)
    record("E3b", resumed)
    if cfg.mode == "A":
        seeds = []
        for offset in range(MAX_SEEDS):
            launch(f"S{offset}", "--seed-offset", offset)
            seeds.append(Path(index[f"S{offset}"]))
            if len(seeds) >= N_SEEDS and close_pair(seeds):
                break
        for label in ("W1", "W2"):
            launch(label, "--workers", WORKERS)
        record("weights", continue_without_state(resumed))
        record("order", continue_without_state(resumed, keep_sampler=True))
        record(
            "moments", continue_without_state(resumed, keep_sampler=True, keep_schedule=True)
        )
    record("E4", Path(cli("profile", *options)))
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--cuda", action="store_true", help="Include B and C on a CUDA host")
    args = parser.parse_args()
    series(args.config, args.profile)
    if args.cuda:
        for mode in ("b", "c"):
            series(args.config, args.profile, Path(f"configs/modes/{mode}.yml"))
    subprocess.run([sys.executable, "analyze.py"], check=True)


if __name__ == "__main__":
    main()
