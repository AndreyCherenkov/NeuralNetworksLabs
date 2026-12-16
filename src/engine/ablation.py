"""Contrast a true restart with a weights-only continuation."""

import json
from pathlib import Path

import torch

from src.core.files import write_json
from src.core.manifest_resolver import start_run
from src.core.seed import set_state
from src.data.loaders import load_data
from src.engine import checkpoint
from src.engine.trainer import Trainer, history, summary
from src.train import saved_config


def continue_without_state(
    parent: Path, *, keep_sampler: bool = False, keep_schedule: bool = False
) -> Path:
    cfg = saved_config(parent)
    set_state(cfg)
    data = load_data(cfg)
    engine = Trainer(cfg, data)
    kind = "weights_and_order" if keep_sampler else "weights_only"
    if keep_schedule:
        if not keep_sampler:
            raise ValueError("The optimizer-only control requires matched data order")
        kind = "reset_optimizer_only"
    cfg.experiment.name += "_" + kind
    path = start_run(cfg, data, engine.model, kind)
    source = checkpoint.load(parent / "checkpoints/half.pt")
    weights = path / "checkpoints/model_only.pt"
    checkpoint.save(weights, source["model"])
    engine.model.load_state_dict(checkpoint.load(weights))
    if keep_sampler:
        engine.train_loader.generator.set_state(source["generator"])
    if keep_schedule:
        # Keep the LR trajectory and RNG. AdamW moments and its step counters stay fresh.
        engine.scheduler.load_state_dict(source["scheduler"])
        for group, lr in zip(
            engine.optimizer.param_groups, engine.scheduler.get_last_lr(), strict=True
        ):
            group["lr"] = lr
        checkpoint.restore_random(source, engine.train_loader.generator)
    # The boundary is specified by the protocol, not read from the stripped checkpoint.
    half = cfg.train.epochs // 2
    prefix = history(parent)[:half]
    engine.progress.epoch = half
    engine.progress.global_step = prefix[-1]["global_step"]
    engine.first_batch = summary(parent)["first_batch"]
    (path / "metrics.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in prefix), encoding="utf-8"
    )
    write_json(
        path / "continuation.json",
        {
            "parent": parent.name,
            "inherited_epochs": half,
            "optimizer_reset": True,
            "scheduler_reset": not keep_schedule,
            "sampler_restored": keep_sampler,
        },
    )
    engine.fit(path)
    return path


def vector(path: Path) -> torch.Tensor:
    state = checkpoint.load(path / "checkpoints/last.pt")["model"]
    return torch.cat(
        [v.flatten().double() for k, v in state.items() if k.endswith((".weight", ".bias"))]
    )


def delta(a: Path, b: Path) -> float:
    baseline = vector(a)
    epsilon = 1e-12
    return float((baseline - vector(b)).norm() / (baseline.norm() + epsilon))
