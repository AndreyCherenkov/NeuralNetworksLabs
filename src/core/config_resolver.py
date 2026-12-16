"""Resolve a profile and mode into a validated, self-contained configuration."""

from copy import deepcopy
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveFloat, PositiveInt

from src.core.files import read_yaml
from src.profile_gen import DEFAULT_PROFILE, from_hash

DEFAULT_CONFIG = Path("configs/lab0.yaml")


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Experiment(Section):
    name: str
    deterministic: bool
    threads: PositiveInt
    seed_offset: NonNegativeInt
    seed: NonNegativeInt


class Profile(Section):
    id: str
    student_id_hash: str
    base_seed: NonNegativeInt


class Split(Section):
    manifest: str
    version: str
    seed: NonNegativeInt
    train_size: PositiveInt
    val_size: PositiveInt
    cal_size: PositiveInt
    test_size: PositiveInt


class Data(Section):
    name: Literal["cifar10"]
    root: str
    train_fraction: float = Field(gt=0, le=1)
    num_workers: NonNegativeInt
    pool: Literal[1, 2, 4, 8]
    split: Split


class Model(Section):
    name: Literal["small_cnn"]
    width: PositiveInt
    depth: PositiveInt
    hidden_multiplier: PositiveInt


class Optimizer(Section):
    name: Literal["adamw", "sgd"]
    learning_rates: dict[str, PositiveFloat]
    lr: PositiveFloat
    momentum: float = Field(ge=0, lt=1)
    weight_decay: float = Field(ge=0)


class Scheduler(Section):
    name: Literal["step", "cosine"]
    step_size: PositiveInt
    gamma: PositiveFloat


class Train(Section):
    epochs: PositiveInt
    batch_size: PositiveInt
    amp: bool


class Device(Section):
    name: Literal["cpu", "cuda"]


class Logging(Section):
    root: str
    save_every: PositiveInt


class Profiling(Section):
    batch_sizes: list[PositiveInt]
    warmup: int = Field(ge=10)
    repeats: int = Field(ge=30)
    max_repeats: PositiveInt
    cv_limit: PositiveFloat


class Config(Section):
    experiment: Experiment
    profile: Profile
    data: Data
    model: Model
    optimizer: Optimizer
    scheduler: Scheduler
    train: Train
    device: Device
    logging: Logging
    profiling: Profiling

    @property
    def mode(self) -> str:
        if self.train.amp or self.data.num_workers or not self.experiment.deterministic:
            return "C"
        return "A" if self.device.name == "cpu" else "B"


def merge(base: dict, overlay: dict) -> dict:
    result = deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


def resolve_config(
    base_config: Path = DEFAULT_CONFIG,
    profile_path: Path = DEFAULT_PROFILE,
    mode_path: Path | None = None,
    *,
    offset: int | None = None,
    workers: int | None = None,
) -> Config:
    profile = read_yaml(profile_path)
    if profile != from_hash(profile["profile"]["student_id_hash"]):
        raise ValueError("Profile does not match the SHA-256 rules")
    base = read_yaml(base_config)
    overrides = read_yaml(mode_path) if mode_path else {}
    cfg = merge(merge(base, overrides), profile)
    experiment = cfg["experiment"]
    if offset is not None:
        experiment["seed_offset"] = offset
    experiment["seed"] = cfg["profile"]["base_seed"] + experiment["seed_offset"]
    if workers is not None:
        cfg["data"]["num_workers"] = workers
    optimizer = cfg["optimizer"]
    optimizer["lr"] = optimizer["learning_rates"][optimizer["name"]]
    return Config.model_validate(cfg)
