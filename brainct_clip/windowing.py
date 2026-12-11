"""Learnable CT windowing.

A CT window maps a Hounsfield range, named by its level (center) and width, to
displayed brightness. Here each output channel is one learned window, written
as a 1x1 convolution followed by a bounded sigmoid, and initialized at three
clinical windows: brain (30/50 HU), subdural (40/80 HU), and bone (120/200 HU).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn

DEFAULT_WINDOWS: tuple[tuple[float, float], ...] = ((30, 50), (40, 80), (120, 200))


class WindowOptimizer(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 3,
        act_window: str = "sigmoid",
        upbound_window: float = 1.0,
        window_settings: Sequence[tuple[float, float]] = DEFAULT_WINDOWS,
    ) -> None:
        super().__init__()
        if act_window != "sigmoid":
            raise ValueError(f"act_window must be 'sigmoid', got {act_window!r}")
        if len(window_settings) != out_channels:
            raise ValueError(
                f"expected {out_channels} window settings for out_channels={out_channels}, "
                f"got {len(window_settings)}"
            )
        self.upbound_window = upbound_window
        self.conv_layer = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)
        for channel, (level, width) in enumerate(window_settings):
            weight, bias = window_to_conv(level, width, upbound_window)
            self.conv_layer.weight.data[channel].fill_(weight)
            self.conv_layer.bias.data[channel].fill_(bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.upbound_window * torch.sigmoid(self.conv_layer(x))


def _logit(upbound: float) -> float:
    smooth = upbound / 255.0
    return math.log(upbound / smooth - 1.0)


def window_to_conv(level: float, width: float, upbound: float = 1.0) -> tuple[float, float]:
    """Convolution ``(weight, bias)`` that realize a CT window ``(level, width)`` in HU."""
    if width <= 0:
        raise ValueError(f"window width must be positive, got {width}")
    weight = 2.0 / width * _logit(upbound)
    bias = -2.0 * level / width * _logit(upbound)
    return weight, bias


def conv_to_window(weight: float, bias: float, upbound: float = 1.0) -> tuple[float, float]:
    """The CT window ``(level, width)`` in HU corresponding to ``(weight, bias)``."""
    if weight == 0:
        raise ValueError("convolution weight must be non-zero to invert a CT window")
    width = 2.0 / weight * _logit(upbound)
    level = -bias * width / (2.0 * _logit(upbound))
    return level, width


def learned_windows(model: nn.Module) -> list[tuple[float, float]]:
    """The ``(level, width)`` in HU of each learned window of a ``BrainCTCLIP`` model."""
    optimizer = model.windowing_layer[0]
    conv = optimizer.conv_layer
    return [
        conv_to_window(w.item(), b.item(), optimizer.upbound_window)
        for w, b in zip(conv.weight.flatten(), conv.bias, strict=True)
    ]
