"""MicroBi-ConvLSTM with channel dropout (sensor-level dropout).

Out-of-the-box idea: during training, randomly zero out entire sensor
channels with probability p. At inference, all channels are present.

Forces the model to use redundant information across sensors rather
than relying on any single sensor. Should also improve robustness to
real-world sensor noise/dropout.

Cost:
  - Same params as MicroBi-ConvLSTM (~10.5K)
  - Tiny training overhead (one bernoulli sample per batch)
  - Zero inference overhead — dropout is a no-op when self.training=False
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


@register_model("microbi_chdrop")
class MicroBiChDrop(nn.Module):
    """MicroBi-ConvLSTM with input-level channel dropout."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        kernel_size: int = 5,
        lstm_hidden: int = 24,
        dropout: float = 0.2,
        channel_drop_p: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.channel_drop_p = channel_drop_p

        pad = kernel_size // 2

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

    def _channel_dropout(self, x: torch.Tensor) -> torch.Tensor:
        """Zero entire channels with probability p; scale survivors to keep
        expected value the same."""
        if not self.training or self.channel_drop_p <= 0:
            return x
        B, W, C = x.shape
        keep_p = 1.0 - self.channel_drop_p
        # Per-batch-element mask over channels
        mask = torch.bernoulli(torch.full((B, 1, C), keep_p, device=x.device, dtype=x.dtype))
        return x * mask / keep_p

    def forward(self, x):
        # x: (B, W, C) — channel dropout at input
        x = self._channel_dropout(x)

        # (B, W, C) -> (B, C, W) for Conv1d
        x = x.transpose(1, 2)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))

        x = x.transpose(1, 2)
        h, _ = self.lstm(x)
        h = h[:, -1, :]

        return self.fc(self.dropout(h))
