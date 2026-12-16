"""Evaluate saved parameters in a fresh process."""

import argparse
from pathlib import Path

from src.core.files import write_json
from src.core.seed import set_state
from src.data.loaders import load_data, make_loader
from src.data.registry import get_dataset_factory
from src.engine import checkpoint
from src.engine.trainer import Trainer
from src.train import saved_config


def evaluate(path: Path, which: str = "last", role: str = "val") -> dict:
    cfg = saved_config(path)
    set_state(cfg)
    data = load_data(cfg)
    engine = Trainer(cfg, data)
    engine.model.load_state_dict(checkpoint.load(path / f"checkpoints/{which}.pt")["model"])
    loader = engine.val_loader
    if role == "test":
        test = get_dataset_factory(cfg.data.name)(cfg, data.split, "test")
        loader = make_loader(test, cfg)
    result = engine.evaluate(loader, role)
    write_json(path / f"evaluate_{which}_{role}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--checkpoint", choices=["last", "best"], default="last")
    parser.add_argument("--role", choices=["val", "test"], default="val")
    args = parser.parse_args()
    print(evaluate(args.root / args.run, args.checkpoint, args.role))


if __name__ == "__main__":
    main()
