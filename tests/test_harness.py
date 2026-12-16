"""Small, offline checks for all eleven invariants in section 25."""

from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from src.compare import diff_runs
from src.core.config_resolver import Config, resolve_config
from src.core.files import digest, file_hash, read_json, write_yaml
from src.core.identity import code_state, create_run, experiment_id
from src.core.seed import set_state
from src.core.split import get_split_data_indexes
from src.data.loaders import Data
from src.engine import checkpoint
from src.engine.trainer import Metrics, Trainer, summary
from src.profile import statistics
from src.profile_gen import generate_profile
from src.split_manifest_gen import validate_split
from src.train import run


@pytest.fixture
def cfg(tmp_path):
    settings = resolve_config()
    settings.logging.root = str(tmp_path)
    settings.train.epochs = 2
    set_state(settings)
    return settings


@pytest.fixture
def dataset():
    generator = torch.Generator().manual_seed(7)

    def sample(size):
        return torch.rand(size, 3, 8, 8, generator=generator), torch.arange(size) % 10

    return Data(sample(120), sample(24), {"split_fingerprint": "fixture"}, "test-subset")


def test_resolved_config(cfg):
    raw = cfg.model_dump()
    assert cfg.mode == "A"
    assert cfg.experiment.seed == cfg.profile.base_seed
    assert cfg.optimizer.lr == cfg.optimizer.learning_rates[cfg.optimizer.name]
    del raw["train"]["batch_size"]
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_all_split_roles(cfg):
    labels = np.repeat(np.arange(10), 5000)

    def split():
        roles = get_split_data_indexes(cfg.model_dump(), labels)
        roles["test"] = list(range(cfg.data.split.test_size))
        return roles

    first = split()
    assert first == split()
    assert {k: len(v) for k, v in first.items()} == {
        "train": 43000,
        "val": 5000,
        "cal": 2000,
        "test": 10000,
    }
    manifest = {
        "split_seed": cfg.data.split.seed,
        "version": cfg.data.split.version,
        "indices": first,
        "split_fingerprint": digest(first),
    }
    validate_split(cfg, manifest)
    first["val"][0] = first["train"][0]
    with pytest.raises(ValueError):
        validate_split(cfg, manifest)


def test_checkpoint_preserves_outputs_and_next_epoch(cfg, dataset, tmp_path):
    engine = Trainer(cfg, dataset)
    engine.train_epoch()
    engine.scheduler.step()
    engine.progress.epoch = 1
    engine.model.eval()
    inputs = dataset.val[0]
    expected = engine.model(inputs)
    path = tmp_path / "test.pt"
    checkpoint.save(path, checkpoint.snapshot(engine))
    expected_loss = engine.train_epoch()
    other = Trainer(cfg, dataset)
    checkpoint.restore(other, checkpoint.load(path))
    other.model.eval()
    assert torch.equal(expected, other.model(inputs))
    assert other.train_epoch() == expected_loss
    assert all(
        torch.equal(a, b)
        for a, b in zip(engine.model.parameters(), other.model.parameters(), strict=True)
    )


def test_fixed_metrics():
    def compute():
        metric = Metrics()
        metric.add(0.25, torch.tensor([[2, 1], [1, 3]]), torch.tensor([0, 0]))
        return metric.result("val")

    assert compute() == compute() == {"val_loss": 0.25, "val_accuracy": 0.5}


def test_config_affects_experiment(cfg):
    before = experiment_id(cfg, {}, {})
    cfg.optimizer.lr *= 2
    assert experiment_id(cfg, {}, {}) != before


def test_same_experiment_fresh_run(cfg, tmp_path):
    code = code_state()
    key = experiment_id(cfg, code, {})
    assert key == experiment_id(cfg.model_copy(deep=True), code, {})
    assert len({create_run(tmp_path, key) for _ in range(100)}) == 100


def test_repeated_training_preserves_prior_artifacts(cfg, dataset):
    first = run(cfg, dataset)
    before = {p: file_hash(p) for p in first.rglob("*") if p.is_file()}
    second = run(cfg, dataset)
    assert first != second
    assert (
        read_json(first / "manifest.json")["exp_id"]
        == read_json(second / "manifest.json")["exp_id"]
    )
    assert summary(first)["val_accuracy"] == summary(second)["val_accuracy"]
    assert all(file_hash(p) == checksum for p, checksum in before.items())


def test_code_state_in_identity(cfg):
    clean = {"commit": "abc", "dirty": False}
    key = experiment_id(cfg, clean, {})
    for change in ({"commit": "def"}, {"dirty": True}):
        assert key != experiment_id(cfg, clean | change, {})


def test_profile_formula():
    result = generate_profile("20250137")
    assert result == generate_profile("2025 0137")
    assert result != generate_profile("20250138")
    assert result["profile"]["id"] == "Pbceb52"
    assert result["profile"]["base_seed"] == 1022055001
    assert result["data"]["train_fraction"] == 0.30
    assert result["model"] == {"width": 48, "depth": 5}
    assert result["train"]["batch_size"] == 64
    assert result["profiling"]["batch_sizes"] == [1, 8, 32, 128]


def test_two_profiles_without_code_edits(dataset, tmp_path):
    counts = set()
    for name in ("nn-lab0", "lab0"):
        path = tmp_path / "profile.yaml"
        write_yaml(path, generate_profile(name))
        settings = resolve_config(profile_path=path)
        settings.logging.root = str(tmp_path)
        settings.train.epochs = 1
        folder = run(settings, dataset)
        assert summary(folder)["completed"]
        counts.add(read_json(folder / "manifest.json")["parameters"])
    assert len(counts) == 2


def test_device_configuration(cfg, dataset):
    assert cfg.device.name == "cpu"
    assert summary(run(cfg, dataset))["completed"]
    cuda = resolve_config(mode_path=Path("configs/modes/b.yml"))
    assert cuda.mode == "B" and cuda.device.name == "cuda"
    assert resolve_config(mode_path=Path("configs/modes/c.yml")).mode == "C"
    if torch.cuda.is_available():
        cuda.logging.root = cfg.logging.root
        assert summary(run(cuda, dataset))["completed"]


def test_profile_corruption(tmp_path):
    profile = generate_profile("test")
    profile["model"]["width"] = 1
    path = tmp_path / "wrong.yaml"
    write_yaml(path, profile)
    with pytest.raises(ValueError, match="SHA-256"):
        resolve_config(profile_path=path)


def test_diff_and_speed():
    assert diff_runs({"x": 1}, {"x": 1}) == {}
    assert diff_runs({"a": {"b": 1}}, {"a": {"b": 2}}) == {"a.b": [1, 2]}
    assert statistics([1.0, 2.0, 3.0], 8)["samples_per_second"] == 4000
