import importlib.metadata
import os
import platform
from datetime import UTC, datetime
from pathlib import Path

import torch
from torch import nn

from src.core.config_resolver import Config
from src.core.files import digest, file_hash, write_json, write_yaml
from src.core.identity import code_state, create_run, experiment_id, working_tree_diff
from src.data.loaders import Data


def cpu_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "os": platform.platform(),
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "gpu_count": torch.cuda.device_count(),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "lock_sha256": file_hash(Path("requirements.lock")),
    }


def start_run(cfg: Config, data: Data, model: nn.Module, kind: str = "training") -> Path:
    code = code_state()
    meta = {k: v for k, v in data.split.items() if k not in {"indices", "files"}}
    meta.update(subset_hash=data.subset_hash, train_used=len(data.train[1]))
    exp_id = experiment_id(cfg, code, meta)
    path = create_run(Path(cfg.logging.root), exp_id)
    env = environment()
    manifest = {
        "run_id": path.name,
        "exp_id": exp_id,
        "kind": kind,
        "started": datetime.now(UTC).isoformat(),
        "git": code,
        "profile": cfg.profile.model_dump(),
        "config_hash": digest(cfg.model_dump()),
        "resolved_config": "config.resolved.yaml",
        "data": meta,
        "seed": cfg.experiment.seed,
        "mode": cfg.mode,
        "deterministic": cfg.experiment.deterministic,
        "amp": cfg.train.amp,
        "num_workers": cfg.data.num_workers,
        "environment": env,
        "device": cfg.device.name,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    write_json(path / "manifest.json", manifest)
    write_yaml(path / "config.resolved.yaml", cfg.model_dump())
    packages = sorted(
        f"{dist.name}=={dist.version}" for dist in importlib.metadata.distributions()
    )
    lines = [f"{k}: {v}" for k, v in env.items()]
    (path / "environment.txt").write_text(
        "\n".join(lines + ["", *packages]) + "\n", encoding="utf-8"
    )
    if code["dirty"]:
        (path / "git.diff").write_bytes(working_tree_diff())
    return path
