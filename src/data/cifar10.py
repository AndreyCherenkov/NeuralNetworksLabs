"""Read only checksum-verified official CIFAR-10 Python batches."""

import pickle
import shutil
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.core.config_resolver import Config
from src.core.files import digest, file_hash
from src.data.registry import register_dataset

URL = "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz"
ARCHIVE = "cifar-10-python.tar.gz"
ARCHIVE_MD5 = "c58f30108f718f92721af3b95e74349a"
FOLDER = "cifar-10-batches-py"
TRAIN_BATCHES = tuple(f"data_batch_{i}" for i in range(1, 6))
TEST_BATCH = "test_batch"
BATCH_FILES = (*TRAIN_BATCHES, TEST_BATCH)
CHANNELS = 3
SIDE = 32
CLASSES = 10
MAX_PIXEL = 255.0
CENTER = 0.5
SCALE = 0.25


def prepare(root: Path) -> Path:
    root.mkdir(exist_ok=True, parents=True)
    archive = root / ARCHIVE
    if not archive.exists():
        part = archive.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=120) as source, part.open("wb") as target:
            shutil.copyfileobj(source, target)
        if file_hash(part, "md5") != ARCHIVE_MD5:
            raise ValueError("Incomplete CIFAR-10 download")
        part.replace(archive)
    if file_hash(archive, "md5") != ARCHIVE_MD5:
        raise ValueError("Unexpected CIFAR-10 archive checksum")
    return extract_batches(archive, root)


def extract_batches(archive: Path, root: Path) -> Path:
    """Read each member once. Use TarInfo, never a second lookup by path."""
    folder = root / FOLDER
    required = {PurePosixPath(FOLDER, name): name for name in BATCH_FILES}
    with TemporaryDirectory(dir=root) as temporary:
        staging = Path(temporary)
        with tarfile.open(archive, mode="r|gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                key = PurePosixPath(member.name.replace("\\", "/"))
                name = required.pop(key, None)
                if name is None:
                    continue
                source = tar.extractfile(member)
                if source is None:
                    raise ValueError(f"Unable to read CIFAR-10 batch {name}")
                with source, (staging / name).open("wb") as target:
                    shutil.copyfileobj(source, target)
        if required:
            missing = ", ".join(sorted(required.values()))
            raise ValueError(f"Missing CIFAR-10 batches in {archive}: {missing}")
        folder.mkdir(exist_ok=True)
        for name in BATCH_FILES:
            (staging / name).replace(folder / name)
    return folder


def hashes(folder: Path) -> dict:
    return {name: file_hash(folder / name) for name in BATCH_FILES}


def read_batches(folder: Path, names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    images, targets = [], []
    for name in names:
        with (folder / name).open("rb") as stream:
            batch = pickle.load(stream, encoding="bytes")
        images.append(batch[b"data"])
        targets.extend(batch[b"labels"])
    return np.concatenate(images).reshape(-1, CHANNELS, SIDE, SIDE), np.asarray(targets)


def tensors(images: np.ndarray, labels: np.ndarray, indices: list[int], pool: int):
    # Pooling is deterministic preprocessing. Never transform the held-out calibration set.
    x = torch.from_numpy(images[indices]).float().div_(MAX_PIXEL)
    x = torch.nn.functional.avg_pool2d(x, pool)
    x.sub_(CENTER).div_(SCALE)
    return x, torch.as_tensor(labels[indices], dtype=torch.long)


def cifar10(cfg: Config, manifest: dict, role: str):
    folder = Path(cfg.data.root) / FOLDER
    if digest(hashes(folder)) != manifest["data_fingerprint"]:
        raise ValueError("Raw files differ from the split manifest")
    indices = manifest["indices"]
    if role == "test":
        images, labels = read_batches(folder, (TEST_BATCH,))
        return tensors(images, labels, indices["test"], cfg.data.pool)
    images, labels = read_batches(folder, TRAIN_BATCHES)
    # The subset stays fixed across E2. Only initialization and sampling depend on S.
    chosen = np.random.default_rng(cfg.data.split.seed).permutation(indices["train"])
    size = int(len(chosen) * cfg.data.train_fraction)
    train = tensors(images, labels, chosen[:size].tolist(), cfg.data.pool)
    val = tensors(images, labels, indices["val"], cfg.data.pool)
    return train, val, digest(chosen[:size].tolist())


register_dataset("cifar10", cifar10)
