"""Supervised event-volume frontend candidate for a frozen constrained A head."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

EVENT_LOG_SCALE = math.log1p(255.0)


def normalize_volume(counts: torch.Tensor) -> torch.Tensor:
    """Map uint16 [N,10,2,64,64] counts to 20 bounded float channels."""
    if counts.ndim != 5 or tuple(counts.shape[1:]) != (10, 2, 64, 64):
        raise ValueError("Expected [N,10,2,64,64] event-count volumes")
    x = torch.log1p(counts.float()).div(EVENT_LOG_SCALE).clamp_(0.0, 1.0)
    return x.flatten(1, 2)


class ResidualBlock(nn.Module):
    def __init__(self, channels_in: int, channels_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels_in, channels_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels_out)
        self.conv2 = nn.Conv2d(channels_out, channels_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels_out)
        self.skip = (nn.Identity() if channels_in == channels_out and stride == 1 else
                     nn.Sequential(nn.Conv2d(channels_in, channels_out, 1, stride, bias=False),
                                   nn.BatchNorm2d(channels_out)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu(z + self.skip(x))


class EventResNetFrontend(nn.Module):
    """20-channel event volume to 2048 nonnegative features plus temporary head."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(20, 64, 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(64), nn.ReLU())
        self.blocks = nn.Sequential(
            ResidualBlock(64, 64), ResidualBlock(64, 64),
            ResidualBlock(64, 128, 2), ResidualBlock(128, 128),
            ResidualBlock(128, 256, 2), ResidualBlock(256, 256),
            ResidualBlock(256, 128, 2),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.temporary_head = nn.Linear(2048, 10)

    def embedding(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.blocks(self.stem(x))).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.temporary_head(self.embedding(x))
