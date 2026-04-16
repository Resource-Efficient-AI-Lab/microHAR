"""TCN (Temporal Convolutional Network) — ported from locuslab/TCN.

Original: https://github.com/locuslab/TCN
Paper: S. Bai et al., "An Empirical Evaluation of Generic Convolutional and
       Recurrent Networks for Sequence Modeling," arXiv:1803.01271, 2018.

Architecture:
  Stack of dilated causal conv residual blocks → last timestep → FC

Input: (B, W, C) from harness, transposed to (B, C, W) internally.
"""

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm

from .registry import register_model


class Chomp1d(nn.Module):
    """Remove trailing padding to enforce causality."""

    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """Residual block: 2x (dilated causal Conv1d → ReLU → Dropout) + skip."""

    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super().__init__()
        self.conv1 = weight_norm(nn.Conv1d(
            n_inputs, n_outputs, kernel_size,
            stride=stride, padding=padding, dilation=dilation,
        ))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(nn.Conv1d(
            n_outputs, n_outputs, kernel_size,
            stride=stride, padding=padding, dilation=dilation,
        ))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.relu1, self.dropout1,
            self.conv2, self.chomp2, self.relu2, self.dropout2,
        )
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self._init_weights()

    def _init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TemporalConvNet(nn.Module):
    """Stack of TemporalBlocks with exponentially increasing dilation."""

    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2):
        super().__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            layers.append(TemporalBlock(
                in_channels, out_channels, kernel_size,
                stride=1, dilation=dilation_size,
                padding=(kernel_size - 1) * dilation_size,
                dropout=dropout,
            ))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


@register_model("tcn")
class TCN(nn.Module):
    """TCN wrapper for HAR: (B, W, C) → transpose → TemporalConvNet → last step → FC."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        nhid: int = 64,
        num_levels: int = 4,
        kernel_size: int = 7,
        dropout: float = 0.05,
        **kwargs,
    ):
        super().__init__()
        channel_sizes = [nhid] * num_levels
        self.tcn = TemporalConvNet(num_channels, channel_sizes, kernel_size=kernel_size, dropout=dropout)
        self.fc = nn.Linear(nhid, num_classes)

    def forward(self, x):
        # (B, W, C) → (B, C, W)
        x = x.transpose(1, 2)
        y = self.tcn(x)
        # Last timestep → classification
        return self.fc(y[:, :, -1])
