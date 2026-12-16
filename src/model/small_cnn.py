import torch
from torch import nn

from src.core.config_resolver import Config
from src.data.cifar10 import CHANNELS, CLASSES, SIDE
from src.model.registry import get_model_factory, register_model

KERNEL = 3
DOWNSAMPLE = 2


class SmallCnn(nn.Sequential):
    """Depth counts convolutions. Only the first block reduces spatial resolution."""

    def __init__(self, cfg: Config):
        width = cfg.model.width
        channels = CHANNELS
        layers = []
        for index in range(cfg.model.depth):
            stride = DOWNSAMPLE if index == 0 else 1
            layers.extend(
                [
                    nn.Conv2d(
                        channels, width, KERNEL, stride=stride, padding=KERNEL // 2, bias=False
                    ),
                    nn.BatchNorm2d(width),
                    nn.GELU(),
                ]
            )
            channels = width
        side = SIDE // cfg.data.pool // DOWNSAMPLE
        hidden = width * cfg.model.hidden_multiplier
        super().__init__(
            *layers,
            nn.Flatten(),
            nn.Linear(width * side**2, hidden),
            nn.GELU(),
            nn.Linear(hidden, CLASSES),
        )


register_model("small_cnn", SmallCnn)


def init_model(cfg: Config) -> nn.Module:
    return get_model_factory(cfg.model.name)(cfg).to(cfg.device.name, memory_format=torch.channels_last)
