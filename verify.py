"""Offline cross-checks of the stored series. No CIFAR-10 download."""

import math
from pathlib import Path

from analyze import REPORTS, contrast, manifest, seed_summary
from src.core.files import digest, file_hash, read_json
from src.core.identity import experiment_id
from src.engine.checkpoint import load
from src.engine.trainer import history, summary
from src.profile import statistics
from src.profile_gen import from_hash
from src.split_manifest_gen import validate_split
from src.train import saved_config
from study import N_SEEDS


def require(condition: bool, message: str):
    if not condition:
        raise ValueError(message)


def verify_run(folder: Path):
    meta = manifest(folder)
    cfg = saved_config(folder)
    values = cfg.model_dump()
    for section, fields in from_hash(cfg.profile.student_id_hash).items():
        for key, value in fields.items():
            require(values[section][key] == value, f"{folder}: profile {key}")
    require(digest(values) == meta["config_hash"], "Configuration hash mismatch")
    require(
        meta["environment"]["lock_sha256"] == file_hash(Path("requirements.lock")),
        "Dependency lock mismatch",
    )
    require(meta["run_id"] == folder.name, "Incorrect RUN_ID")
    require(meta["exp_id"] == experiment_id(cfg, meta["git"], meta["data"]), "Incorrect EXP_ID")
    split = read_json(Path(cfg.data.split.manifest))
    validate_split(cfg, split)
    require(meta["data"]["split_fingerprint"] == split["split_fingerprint"], "Incorrect split")
    require(meta["data"]["data_fingerprint"] == digest(split["files"]), "Incorrect data hash")
    if meta["kind"] == "profile":
        for row in summary(folder)["measurements"]:
            computed = statistics(row["samples_ms"], row["batch_size"])
            for key, number in computed.items():
                require(math.isclose(number, row[key]), f"Bad statistic {key}")
        return
    epochs = history(folder)
    require(len(epochs) == cfg.train.epochs, "Incomplete history")
    require(
        sum(len(row["step_losses"]) for row in epochs) == summary(folder)["global_step"],
        "Incomplete steps",
    )
    for which in ("last", "best"):
        state = load(folder / f"checkpoints/{which}.pt")
        require(
            state["global_step"] == epochs[state["epoch"] - 1]["global_step"],
            "Checkpoint step mismatch",
        )
    require(epochs[-1]["val_accuracy"] == summary(folder)["val_accuracy"], "Bad summary")


def main():
    paths = {k: Path(v) for k, v in read_json(REPORTS / "series_A.json").items()}
    report = read_json(REPORTS / "results.json")
    for label, folder in paths.items():
        verify_run(folder)
        print(label, "OK")
    for key, left, right in [
        ("E1", "E1a", "E1b"),
        ("E3", "E3a", "E3b"),
        ("workers", "W1", "W2"),
        ("weights", "E3a", "weights"),
        ("order", "E3a", "order"),
        ("moments", "E3a", "moments"),
    ]:
        result = contrast(paths[left], paths[right])
        for field, value in result.items():
            require(math.isclose(value, report[key][field], abs_tol=1e-12), f"{key}: {field}")
    stats = seed_summary([paths[f"S{i}"] for i in range(N_SEEDS)])
    for key in ("mean", "sample_sd", "effect"):
        require(math.isclose(stats[key], report["E2"][key]), f"E2: {key}")
    print("All saved runs verified.")


if __name__ == "__main__":
    main()
