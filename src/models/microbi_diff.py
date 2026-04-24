"""MicroBi-ConvLSTM with differential input channels.

Out-of-the-box idea: prepend 1st and 2nd derivatives as additional input
channels. C=9 -> C=27. Gives the model direct access to velocity and
acceleration dynamics that the conv layer would otherwise have to learn.

  diff1[t] = x[t] - x[t-1]              (velocity-like)
  diff2[t] = x[t] - 2*x[t-1] + x[t-2]   (acceleration-like)

Concatenated along the channel dimension:
  out = [x, diff1, diff2]  -> shape (B, W, 3C)

Cost: ~2K extra params in conv1 (27 input channels vs 9), ~free at inference
(2 torch.diff ops). Should help all activities that depend on motion patterns
rather than absolute position.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


def add_differentials(x: torch.Tensor) -> torch.Tensor:
    """Append 1st and 2nd order differences along the time axis.

    Input:  (B, W, C)
    Output: (B, W, 3*C) — original + diff1 + diff2 stacked on channel dim
    """
    # 1st derivative: pad with first element so output length matches
    diff1 = torch.diff(x, dim=1, prepend=x[:, :1, :])
    # 2nd derivative: derivative of the 1st derivative
    diff2 = torch.diff(diff1, dim=1, prepend=diff1[:, :1, :])
    return torch.cat([x, diff1, diff2], dim=-1)


@register_model("microbi_diff")
class MicroBiDiff(nn.Module):
    """MicroBi-ConvLSTM with appended differential input channels."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        kernel_size: int = 5,
        lstm_hidden: int = 24,
        dropout: float = 0.2,
        **kwargs,
    ):
        super().__init__()
        pad = kernel_size // 2

        # Conv1 takes 3 * num_channels (raw + diff1 + diff2)
        in_channels = 3 * num_channels

        self.conv1 = nn.Conv1d(in_channels, conv_filters, kernel_size, padding=pad)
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
        # Add differential channels: (B, W, C) -> (B, W, 3C)
        x = add_differentials(x)

        # (B, W, 3C) -> (B, 3C, W) for Conv1d
        x = x.transpose(1, 2)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))

        # (B, 16, W/4) -> (B, W/4, 16) for LSTM
        x = x.transpose(1, 2)
        h, _ = self.lstm(x)
        h = h[:, -1, :]

        return self.fc(self.dropout(h))
