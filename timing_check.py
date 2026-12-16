"""Diagnose CPU wall-time variability without discarding outliers."""

from pathlib import Path
from statistics import mean, stdev
from time import perf_counter_ns, thread_time_ns

import torch

from src.core.config_resolver import resolve_config
from src.core.files import write_json
from src.core.manifest_resolver import start_run
from src.core.seed import set_state
from src.data.loaders import load_data
from src.model.small_cnn import init_model
from src.profile import NS_PER_MS

BLOCKS = 40
FORWARDS_PER_BLOCK = 40


def describe(values):
    return {"mean_ms": mean(values), "cv": stdev(values) / mean(values), "max_ms": max(values)}


@torch.inference_mode()
def measure(model, inputs, warmup):
    for _ in range(warmup):
        model(inputs)
    wall, cpu = [], []
    for _ in range(BLOCKS):
        for _ in range(FORWARDS_PER_BLOCK):
            start = perf_counter_ns()
            thread = thread_time_ns()
            model(inputs)
            cpu.append((thread_time_ns() - thread) / NS_PER_MS)
            wall.append((perf_counter_ns() - start) / NS_PER_MS)
    block = [
        mean(wall[i : i + FORWARDS_PER_BLOCK]) for i in range(0, len(wall), FORWARDS_PER_BLOCK)
    ]
    largest = wall.index(max(wall))
    return {
        "batch_size": len(inputs),
        "count": len(wall),
        "wall": describe(wall),
        "thread": describe(cpu),
        "block": describe(block),
        "cpu_at_wall_max_ms": cpu[largest],
        "wall_ms": wall,
        "cpu_ms": cpu,
    }


def main():
    cfg = resolve_config()
    cfg.experiment.name += "_cpu_timing_check"
    if cfg.device.name != "cpu" or cfg.experiment.threads != 1:
        raise ValueError("This diagnostic requires a single CPU thread")
    set_state(cfg)
    data = load_data(cfg)
    model = init_model(cfg).eval()
    path = start_run(cfg, data, model, "timing_diagnostics")
    rows = [
        measure(
            model,
            data.val[0][:size].contiguous(memory_format=torch.channels_last),
            cfg.profiling.warmup,
        )
        for size in cfg.profiling.batch_sizes
    ]
    write_json(
        path / "summary.json",
        {"blocks": BLOCKS, "block_size": FORWARDS_PER_BLOCK, "measurements": rows},
    )
    write_json(
        Path("reports/timing.json"),
        {
            "run": str(path),
            "results": [
                {k: v for k, v in row.items() if not isinstance(v, list)} for row in rows
            ],
        },
    )
    print(path)


if __name__ == "__main__":
    main()
