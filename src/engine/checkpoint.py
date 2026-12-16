"""Epoch-boundary snapshots, including the independent sampling generator."""

import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class Progress:
    epoch: int = 0
    global_step: int = 0
    best_accuracy: float = -1.0


def random_state(generator: torch.Generator) -> dict:
    algorithm, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "python_rng": random.getstate(),
        "numpy_rng": (algorithm, keys.tolist(), position, has_gauss, cached),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "generator": generator.get_state(),
    }


def restore_random(state: dict, generator: torch.Generator) -> None:
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    generator.set_state(state["generator"])


def save(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def load(path: Path) -> dict:
    return torch.load(path, weights_only=True, map_location="cpu")


def snapshot(engine) -> dict:
    return {
        "model": engine.model.state_dict(),
        "optimizer": engine.optimizer.state_dict(),
        "scheduler": engine.scheduler.state_dict(),
        "scaler": engine.scaler.state_dict(),
        **asdict(engine.progress),
        **random_state(engine.train_loader.generator),
    }


def restore(engine, state: dict) -> None:
    engine.model.load_state_dict(state["model"])
    engine.optimizer.load_state_dict(state["optimizer"])
    engine.scheduler.load_state_dict(state["scheduler"])
    engine.scaler.load_state_dict(state["scaler"])
    engine.progress = Progress(state["epoch"], state["global_step"], state["best_accuracy"])
    restore_random(state, engine.train_loader.generator)
