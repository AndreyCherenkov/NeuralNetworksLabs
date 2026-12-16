"""Measure forward latency on the validation inputs, excluding data transfer."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from src.core.config_resolver import DEFAULT_CONFIG, Config, resolve_config
from src.core.files import write_json
from src.core.manifest_resolver import start_run
from src.core.seed import set_state
from src.data.loaders import load_data
from src.model.small_cnn import init_model
from src.profile_gen import DEFAULT_PROFILE

NS_PER_MS = 1_000_000
MS_PER_SECOND = 1000


def statistics(samples: list[float], size: int) -> dict:
    mean = float(np.mean(samples))
    return {
        "batch_size": size,
        "repeats": len(samples),
        "mean_ms": mean,
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
        "cv": float(np.std(samples, ddof=1) / mean),
        "samples_per_second": size * MS_PER_SECOND / mean,
    }


@torch.inference_mode()
def measure(cfg: Config, model, inputs: torch.Tensor) -> dict:
    spec = cfg.profiling
    cuda = cfg.device.name == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    def iteration():
        if cuda:
            torch.cuda.synchronize()
        start = perf_counter_ns()
        with torch.autocast(cfg.device.name, enabled=cfg.train.amp):
            model(inputs)
        if cuda:
            torch.cuda.synchronize()
        return (perf_counter_ns() - start) / NS_PER_MS

    first = iteration()
    for _ in range(spec.warmup):
        iteration()
    samples = [iteration() for _ in range(spec.repeats)]
    result = statistics(samples, len(inputs))
    while result["cv"] > spec.cv_limit and len(samples) < spec.max_repeats:
        count = min(len(samples), spec.max_repeats - len(samples))
        samples.extend(iteration() for _ in range(count))
        result = statistics(samples, len(inputs))
    return {
        **result,
        "first_ms": first,
        "warmup": spec.warmup,
        "samples_ms": samples,
        "peak_bytes": torch.cuda.max_memory_allocated() if cuda else None,
    }


def profile(cfg: Config) -> Path:
    cfg = cfg.model_copy(deep=True)
    cfg.experiment.name += "_forward_profile"
    set_state(cfg)
    data = load_data(cfg)
    model = init_model(cfg).eval()
    path = start_run(cfg, data, model, "profile")
    rows = []
    for size in cfg.profiling.batch_sizes:
        inputs = data.val[0][:size].to(cfg.device.name, memory_format=torch.channels_last)
        rows.append(measure(cfg, model, inputs))
    write_json(path / "summary.json", {"measurements": rows})
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--mode", type=Path)
    args = parser.parse_args()
    print(profile(resolve_config(args.config, args.profile, args.mode)))


if __name__ == "__main__":
    main()
