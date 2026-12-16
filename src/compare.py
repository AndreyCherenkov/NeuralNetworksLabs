"""Group runs by experiment and print only changed settings."""

import argparse
import json
from pathlib import Path

from src.core.files import read_json, read_yaml


def diff_runs(left: dict, right: dict, prefix: str = "") -> dict:
    changes = {}
    for key in sorted(left.keys() | right.keys()):
        name = prefix + key
        a, b = left.get(key), right.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            changes.update(diff_runs(a, b, name + "."))
        elif a != b or key not in left or key not in right:
            changes[name] = [a, b]
    return changes


def compare(paths: list[Path]) -> dict:
    reference = read_yaml(paths[0] / "config.resolved.yaml")
    groups = {}
    for path in paths:
        manifest = read_json(path / "manifest.json")
        result = read_json(path / "summary.json")
        cfg = read_yaml(path / "config.resolved.yaml")
        groups.setdefault(manifest["exp_id"], []).append(
            {
                "run_id": path.name,
                "seed": manifest["seed"],
                "kind": manifest["kind"],
                "accuracy": result.get("val_accuracy"),
                "loss": result.get("val_loss"),
                "epoch_s": result.get("epoch_seconds"),
                "params": manifest["parameters"],
                "diff": diff_runs(reference, cfg),
            }
        )
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    args = parser.parse_args()
    for exp, rows in compare([args.root / name for name in args.runs]).items():
        print(f"EXP_ID {exp}")
        print("RUN_ID\tseed\tkind\taccuracy\tloss\tepoch_s\tparams\tdiff vs first")
        for row in rows:
            print(*[json.dumps(v, ensure_ascii=False) for v in row.values()], sep="\t")


if __name__ == "__main__":
    main()
