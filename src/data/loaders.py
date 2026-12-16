from dataclasses import dataclass

import torch
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    RandomSampler,
    SequentialSampler,
    TensorDataset,
)

from src.core.config_resolver import Config
from src.core.seed import seed_worker
from src.data.registry import get_dataset_factory
from src.split_manifest_gen import ensure_split

Batch = tuple[torch.Tensor, torch.Tensor]


@dataclass
class Data:
    train: Batch
    val: Batch
    split: dict
    subset_hash: str


def load_data(cfg: Config) -> Data:
    split = ensure_split(cfg)
    train, val, subset_hash = get_dataset_factory(cfg.data.name)(cfg, split, "train")
    return Data(train, val, split, subset_hash)


def make_loader(batch: Batch, cfg: Config, *, shuffle: bool = False) -> DataLoader:
    """Issue a single vectorized tensor lookup per minibatch."""
    generator = torch.Generator().manual_seed(cfg.experiment.seed)
    dataset = TensorDataset(*batch)
    sampler = (
        RandomSampler(dataset, generator=generator) if shuffle else SequentialSampler(dataset)
    )
    batches = BatchSampler(sampler, cfg.train.batch_size, drop_last=False)
    return DataLoader(
        dataset,
        sampler=batches,
        batch_size=None,
        num_workers=cfg.data.num_workers,
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=False,
    )
