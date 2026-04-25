"""MicroBi-ConvLSTM with PAA pre-compression on top of regular MicroBi.

Apply PAA(factor=2) at the input, then run unmodified MicroBi-ConvLSTM
(both MaxPools intact). Net effect: 8x temporal compression instead of 4x.

  128 -> PAA(2) -> 64 -> Conv1+Pool -> 32 -> Conv2+Pool -> 16 -> LSTM

LSTM operates on 16 timesteps instead of 32 -> ~2x faster RNN.
Total compression: 8x.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model
from .microbi_paa import paa


@register_model("microbi_paa_pre")
class MicroBiPAAPre(nn.Module):
    """PAA at input + standard MicroBi-ConvLSTM stack."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        kernel_size: int = 5,
        lstm_hidden: int = 24,
        dropout: float = 0.2,
        paa_factor: int = 2,
        **kwargs,
    ):
        super().__init__()
        pad = kernel_size // 2
        self.paa_factor = paa_factor

        # MicroBi conv stack — unchanged (both MaxPools kept)
        self.conv1 = nn.Conv1d(num_channels, conv_filters, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(conv_filters)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(conv_filters, conv_filters, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(conv_filters)
        self.pool2 = nn.MaxPool1d(2)

        self.lstm = nn.LSTM(
            input_size=conv_filters,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * lstm_hidden, num_classes)

    def forward(self, x):
        # PAA at input: (B, W, C) -> (B, W/factor, C)
        x = paa(x, self.paa_factor)

        # Standard MicroBi forward from here
        x = x.transpose(1, 2)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = x.transpose(1, 2)
        h, _ = self.lstm(x)
        h = h[:, -1, :]
        return self.fc(self.dropout(h))
