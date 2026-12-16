import os
import random

import numpy as np
import torch

from src.core.config_resolver import Config

NUMPY_MODULUS = 2**32


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % NUMPY_MODULUS
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def set_state(cfg: Config) -> None:
    seed = cfg.experiment.seed
    deterministic = cfg.experiment.deterministic
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(cfg.experiment.threads)
    random.seed(seed)
    np.random.seed(seed % NUMPY_MODULUS)
    torch.manual_seed(seed)
    if cfg.device.name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
