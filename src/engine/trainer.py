import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.optim import SGD, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

from src.core.config_resolver import Config
from src.core.files import write_json
from src.data.loaders import Data, make_loader
from src.engine import checkpoint
from src.model.small_cnn import init_model


@dataclass
class Metrics:
    loss_sum: float = 0.0
    correct: int = 0
    count: int = 0

    def add(self, loss: float, output: torch.Tensor, target: torch.Tensor):
        self.loss_sum += loss * len(target)
        self.correct += int((output.argmax(dim=1) == target).sum().item())
        self.count += len(target)

    def result(self, prefix: str) -> dict:
        return {
            f"{prefix}_loss": self.loss_sum / self.count,
            f"{prefix}_accuracy": self.correct / self.count,
        }


def checksum(inputs: torch.Tensor, labels: torch.Tensor) -> str:
    h = hashlib.sha256(inputs.numpy().tobytes())
    h.update(labels.numpy().tobytes())
    return h.hexdigest()


def make_optimizer(cfg: Config, model: nn.Module):
    spec = cfg.optimizer
    params = {"lr": spec.lr, "weight_decay": spec.weight_decay}
    if spec.name == "sgd":
        return SGD(model.parameters(), momentum=spec.momentum, **params)
    return AdamW(model.parameters(), **params)


def make_scheduler(cfg: Config, optimizer):
    if cfg.scheduler.name == "step":
        return StepLR(optimizer, step_size=cfg.scheduler.step_size, gamma=cfg.scheduler.gamma)
    return CosineAnnealingLR(optimizer, T_max=cfg.train.epochs)


class Trainer:
    def __init__(self, cfg: Config, data: Data):
        self.cfg = cfg
        self.device = cfg.device.name
        self.model = init_model(cfg)
        self.optimizer = make_optimizer(cfg, self.model)
        self.scheduler = make_scheduler(cfg, self.optimizer)
        self.scaler = torch.amp.GradScaler(
            self.device, enabled=cfg.train.amp and self.device == "cuda"
        )
        self.loss = nn.CrossEntropyLoss()
        self.progress = checkpoint.Progress()
        self.train_loader = make_loader(data.train, cfg, shuffle=True)
        self.val_loader = make_loader(data.val, cfg)
        self.first_batch = None

    def forward(self, inputs, labels):
        inputs = inputs.to(self.device, memory_format=torch.channels_last)
        labels = labels.to(self.device)
        with torch.autocast(self.device, enabled=self.cfg.train.amp):
            output = self.model(inputs)
            loss = self.loss(output, labels)
        return loss, output, labels

    @torch.inference_mode()
    def evaluate(self, loader=None, role="val") -> dict:
        self.model.eval()
        metrics = Metrics()
        for inputs, labels in loader if loader is not None else self.val_loader:
            loss, output, labels = self.forward(inputs, labels)
            metrics.add(loss.item(), output, labels)
        return metrics.result(role)

    def train_epoch(self) -> dict:
        self.model.train()
        metrics = Metrics()
        losses = []
        for inputs, labels in self.train_loader:
            if self.first_batch is None:
                self.first_batch = checksum(inputs, labels)
            self.optimizer.zero_grad(set_to_none=True)
            loss, output, labels = self.forward(inputs, labels)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.progress.global_step += 1
            losses.append(loss.item())
            metrics.add(losses[-1], output.detach(), labels)
        return {**metrics.result("train"), "step_losses": losses}

    def fit(self, path: Path, until: int | None = None) -> dict:
        last_epoch = until or self.cfg.train.epochs
        if not self.progress.epoch < last_epoch <= self.cfg.train.epochs:
            raise ValueError("Invalid stop epoch")
        while self.progress.epoch < last_epoch:
            start = perf_counter()
            lr = self.optimizer.param_groups[0]["lr"]
            metrics = self.train_epoch()
            metrics.update(self.evaluate())
            self.scheduler.step()
            self.progress.epoch += 1
            row = {
                "epoch": self.progress.epoch,
                "global_step": self.progress.global_step,
                "lr": lr,
                **metrics,
                "epoch_seconds": perf_counter() - start,
            }
            with (path / "metrics.jsonl").open("a", encoding="utf-8") as log:
                print(json.dumps(row, allow_nan=False), file=log)
            self.save_epoch(path, row, last_epoch)
        return summary(path)

    def save_epoch(self, path: Path, row: dict, last_epoch: int):
        folder = path / "checkpoints"
        better = row["val_accuracy"] > self.progress.best_accuracy
        if better:
            self.progress.best_accuracy = row["val_accuracy"]
        regular = self.progress.epoch % self.cfg.logging.save_every == 0
        if regular or better or self.progress.epoch == last_epoch:
            state = checkpoint.snapshot(self)
            if regular or self.progress.epoch == last_epoch:
                checkpoint.save(folder / "last.pt", state)
            if better:
                checkpoint.save(folder / "best.pt", state)
        final = {k: v for k, v in row.items() if k != "step_losses"}
        write_json(
            path / "summary.json",
            {
                **final,
                "first_batch": self.first_batch,
                "best_val_accuracy": self.progress.best_accuracy,
                "completed": self.progress.epoch == self.cfg.train.epochs,
            },
        )


def summary(path: Path) -> dict:
    return json.loads((path / "summary.json").read_text(encoding="utf-8"))


def history(path: Path) -> list[dict]:
    return [
        json.loads(row)
        for row in (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
