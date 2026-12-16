"""One training run, or an explicit continuation of an existing run."""

import argparse
from pathlib import Path

from src.core.config_resolver import DEFAULT_CONFIG, Config, resolve_config
from src.core.files import read_json, read_yaml
from src.core.manifest_resolver import start_run
from src.core.seed import set_state
from src.data.loaders import Data, load_data
from src.engine import checkpoint
from src.engine.trainer import Trainer, history, summary
from src.profile_gen import DEFAULT_PROFILE


def run(cfg: Config, data: Data | None = None, *, until: int | None = None) -> Path:
    set_state(cfg)
    if data is None:
        data = load_data(cfg)
    engine = Trainer(cfg, data)
    path = start_run(cfg, data, engine.model)
    engine.fit(path, until)
    return path


def saved_config(path: Path) -> Config:
    return Config.model_validate(read_yaml(path / "config.resolved.yaml"))


def resume(path: Path) -> Path:
    cfg = saved_config(path)
    set_state(cfg)
    data = load_data(cfg)
    if (
        data.split["split_fingerprint"]
        != read_json(path / "manifest.json")["data"]["split_fingerprint"]
    ):
        raise ValueError("Split changed since checkpoint")
    engine = Trainer(cfg, data)
    checkpoint.restore(engine, checkpoint.load(path / "checkpoints/last.pt"))
    engine.first_batch = summary(path)["first_batch"]
    if len(history(path)) != engine.progress.epoch:
        raise ValueError("History does not match checkpoint epoch")
    engine.fit(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--mode", type=Path)
    parser.add_argument("--seed-offset", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--until", type=int)
    parser.add_argument("--resume", type=Path, help="Existing run directory")
    args = parser.parse_args()
    if args.resume:
        print(resume(args.resume))
        return
    cfg = resolve_config(
        args.config, args.profile, args.mode, offset=args.seed_offset, workers=args.workers
    )
    print(run(cfg, until=args.until))


if __name__ == "__main__":
    main()
