"""Recompute acceptance checks, counterfactuals and figures from local artifacts."""

import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import t

from figures import charts
from src.core.files import digest, file_hash, read_json, write_json
from src.core.identity import experiment_id
from src.data.cifar10 import FOLDER, TRAIN_BATCHES, hashes
from src.engine.ablation import delta
from src.engine.trainer import history, summary
from src.train import saved_config
from study import N_SEEDS, close_pair
from summary_table import export

REPORTS = Path("reports")
CONFIDENCE = 0.95
ACCURACY_MINIMUM = 0.30
LOSS_RATIO_LIMIT = 0.5
EVALUATION_TOLERANCE = 1e-6
RESUME_TOLERANCE = 1e-7
EFFECT_FACTOR = 2


def manifest(path: Path) -> dict:
    return read_json(path / "manifest.json")


def contrast(a: Path, b: Path) -> dict:
    def losses(path):
        return np.array([loss for row in history(path) for loss in row["step_losses"]])

    x, y = losses(a), losses(b)
    left, right = manifest(a), manifest(b)
    end_a, end_b = summary(a), summary(b)

    def curve(path):
        return [
            [
                row[key]
                for key in ("train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr")
            ]
            for row in history(path)
        ]

    relative = np.abs(x - y) / np.maximum(1, np.abs(x))
    return {
        "same_exp": left["exp_id"] == right["exp_id"],
        "distinct_runs": a != b,
        "same_split": left["data"] == right["data"],
        "same_batch": end_a["first_batch"] == end_b["first_batch"],
        "same_environment": left["environment"] == right["environment"],
        "same_curves": curve(a) == curve(b),
        "steps": len(x),
        "max_relative_loss": float(relative.max()),
        "different_steps": int(np.count_nonzero(relative)),
        "same_steps": end_a["global_step"] == end_b["global_step"],
        "accuracy_gap": abs(end_a["val_accuracy"] - end_b["val_accuracy"]),
        "delta_theta": delta(a, b),
    }


def seed_summary(paths: list[Path]) -> dict:
    scores = [summary(path)["val_accuracy"] for path in paths]
    n = len(scores)
    mean = float(np.mean(scores))
    sd = float(np.std(scores, ddof=1))
    quantile = t.ppf((1 + CONFIDENCE) / 2, n - 1)
    margin = quantile * sd / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "sample_sd": sd,
        "ci95": [mean - margin, mean + margin],
        "effect": EFFECT_FACTOR * sd,
        "distinct_experiments": len({manifest(p)["exp_id"] for p in paths}),
        "distinct_seeds": len({manifest(p)["seed"] for p in paths}),
    }


def mutation(path: Path) -> dict:
    cfg = saved_config(path)
    meta = manifest(path)
    root = Path(cfg.data.root) / FOLDER
    files = hashes(root)
    if digest(files) != meta["data"]["data_fingerprint"]:
        raise ValueError("Original data changed")
    name = TRAIN_BATCHES[0]
    with tempfile.TemporaryDirectory() as temp:
        copy = Path(temp) / name
        shutil.copyfile(root / name, copy)
        before = file_hash(copy)
        with copy.open("r+b") as stream:
            byte = stream.read(1)[0]
            stream.seek(0)
            stream.write(bytes([byte ^ 1]))
        after = file_hash(copy)
    changed = digest(files | {name: after})
    new_data = meta["data"] | {"data_fingerprint": changed}
    return {
        "file": name,
        "offset": 0,
        "before": before,
        "after": after,
        "new_data_hash": changed,
        "new_exp_id": experiment_id(cfg, meta["git"], new_data),
    }


def analyze(paths: dict[str, Path]) -> dict:
    run = paths["E0"]
    epochs = history(run)
    final = summary(run)
    independent = read_json(run / "evaluate_last_val.json")
    ratio = final["train_loss"] / epochs[0]["train_loss"]
    gap = abs(final["val_accuracy"] - independent["val_accuracy"])
    baseline = {
        "loss_ratio": ratio,
        "accuracy": final["val_accuracy"],
        "eval_gap": gap,
        "passed": ratio <= LOSS_RATIO_LIMIT
        and final["val_accuracy"] >= ACCURACY_MINIMUM
        and gap <= EVALUATION_TOLERANCE
        and len(epochs) == saved_config(run).train.epochs,
    }
    repeat = contrast(paths["E1a"], paths["E1b"])
    repeat["passed"] = (
        all(
            repeat[k]
            for k in (
                "same_exp",
                "distinct_runs",
                "same_split",
                "same_batch",
                "same_environment",
                "same_curves",
            )
        )
        and repeat["different_steps"] == 0
        and repeat["accuracy_gap"] == 0
    )
    resume = contrast(paths["E3a"], paths["E3b"])
    resume["passed"] = (
        resume["same_steps"]
        and resume["delta_theta"] <= RESUME_TOLERANCE
        and resume["accuracy_gap"] == 0
    )
    seeds = sorted(
        [p for k, p in paths.items() if k.startswith("S")], key=lambda p: manifest(p)["seed"]
    )
    pair = close_pair(seeds)
    close = None
    if pair:
        close = {"ids": [p.name for p in pair], **contrast(*pair)}
    times = [row["epoch_seconds"] for row in epochs]
    total = 0
    for name, p in paths.items():
        if name == "E4":
            continue
        inherited = (
            read_json(p / "continuation.json")["inherited_epochs"]
            if (p / "continuation.json").exists()
            else 0
        )
        total += sum(row["epoch_seconds"] for row in history(p)[inherited:])
    return {
        "E0": baseline,
        "E1": repeat,
        "E2": seed_summary(seeds[:N_SEEDS]),
        "E3": resume,
        "E4": [
            {k: v for k, v in row.items() if k != "samples_ms"}
            for row in summary(paths["E4"])["measurements"]
        ],
        "workers": contrast(paths["W1"], paths["W2"]),
        "weights": contrast(paths["E3a"], paths["weights"]),
        "moments": contrast(paths["E3a"], paths["moments"]),
        "order": contrast(paths["E3a"], paths["order"]),
        "closest": close,
        "mutation": mutation(paths["E1a"]),
        "mean_epoch_s": float(np.mean(times)),
        "training_s": total,
    }


def main():
    paths = {k: Path(v) for k, v in read_json(REPORTS / "series_A.json").items()}
    report = analyze(paths)
    write_json(REPORTS / "results.json", report)
    charts(paths, REPORTS)
    export(paths, report, REPORTS / "summary.md")
    print("E0, E1, E3", *[report[k]["passed"] for k in ("E0", "E1", "E3")])
    print("E2", report["E2"])
    for mode in ("B", "C"):
        index = REPORTS / f"series_{mode}.json"
        if index.exists():
            extra = {k: Path(v) for k, v in read_json(index).items()}
            write_json(
                REPORTS / f"results_{mode}.json",
                {key: contrast(extra[key + "a"], extra[key + "b"]) for key in ("E1", "E3")},
            )
            charts(extra, REPORTS, mode)


if __name__ == "__main__":
    main()
