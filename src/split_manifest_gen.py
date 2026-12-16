import argparse
from pathlib import Path

from src.core.config_resolver import DEFAULT_CONFIG, Config, resolve_config
from src.core.files import digest, read_json, write_json
from src.core.split import get_split_data_indexes
from src.data.cifar10 import BATCH_FILES, FOLDER, TRAIN_BATCHES, hashes, prepare, read_batches

ROLES = ("train", "val", "cal", "test")


def validate_split(cfg: Config, manifest: dict):
    parts = manifest["indices"]
    spec = cfg.data.split
    if spec.seed != manifest["split_seed"] or spec.version != manifest["version"]:
        raise ValueError("Split specification changed. Choose a new manifest path.")
    for role in ROLES:
        if len(parts[role]) != getattr(spec, role + "_size"):
            raise ValueError(f"Unexpected size of {role}")
    union = parts["train"] + parts["val"] + parts["cal"]
    if sorted(union) != list(range(len(union))) or parts["test"] != list(range(spec.test_size)):
        raise ValueError("Overlapping, missing or invalid indices")
    if digest(parts) != manifest["split_fingerprint"]:
        raise ValueError("Split hash mismatch")


def ensure_split(cfg: Config) -> dict:
    path = Path(cfg.data.split.manifest)
    root = Path(cfg.data.root)
    if not path.exists() or not all((root / FOLDER / name).is_file() for name in BATCH_FILES):
        prepare(root)
    if path.exists():
        manifest = read_json(path)
        validate_split(cfg, manifest)
        return manifest
    folder = root / FOLDER
    _, labels = read_batches(folder, TRAIN_BATCHES)
    parts = get_split_data_indexes(cfg.model_dump(), labels)
    parts["test"] = list(range(cfg.data.split.test_size))
    files = hashes(folder)
    manifest = {
        "dataset": cfg.data.name,
        "version": cfg.data.split.version,
        "split_seed": cfg.data.split.seed,
        "method": "class-stratified, image, official test",
        "indices": parts,
        "sizes": {k: len(v) for k, v in parts.items()},
        "split_fingerprint": digest(parts),
        "files": files,
        "data_fingerprint": digest(files),
    }
    validate_split(cfg, manifest)
    write_json(path, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    print(ensure_split(resolve_config(parser.parse_args().config))["sizes"])


if __name__ == "__main__":
    main()
