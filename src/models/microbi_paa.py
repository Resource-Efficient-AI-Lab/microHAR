"""MicroBi-ConvLSTM with Piecewise Aggregate Approximation (PAA).

PAA at the input averages over non-overlapping windows, reducing
sequence length before the conv stack. We replace MicroBi's two
MaxPool layers with a single PAA preprocessing step, keeping the
LSTM sequence length the same (32 for UCI HAR with W=128).

Differences from MicroBi:
  - MaxPool -> Average (PAA): different aggregation semantics
  - All compression done up front (convs see W/4 sequence directly)
  - Should reduce noise (averaging smooths) at cost of sharp peaks

Architecture:
  Input (B, 128, 9)
  PAA(factor=4) -> (B, 32, 9)
  Conv1d(9->16, k=5) + BN + ReLU       (no pool, length 32 throughout)
  Conv1d(16->16, k=5) + BN + ReLU
  BiLSTM(16->24)
  last timestep -> Dropout -> FC
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


def paa(x: torch.Tensor, factor: int) -> torch.Tensor:
    """Piecewise Aggregate Approximation: average over non-overlapping windows.

    Equivalent to avg_pool1d with kernel=stride=factor.

    Input:  (B, W, C)
    Output: (B, W // factor, C)
    """
    # avg_pool1d wants (B, C, W), so transpose around it
    return F.avg_pool1d(
        x.transpose(1, 2), kernel_size=factor, stride=factor
    ).transpose(1, 2)


@register_model("microbi_paa")
class MicroBiPAA(nn.Module):
    """MicroBi with PAA replacing the two MaxPool stages."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        kernel_size: int = 5,
        lstm_hidden: int = 24,
        dropout: float = 0.2,
        paa_factor: int = 4,
        **kwargs,
    ):
        super().__init__()
        pad = kernel_size // 2

        self.paa_factor = paa_factor

        # Conv stem: same as MicroBi but no MaxPool (PAA replaces it)
        self.conv1 = nn.Conv1d(num_channels, conv_filters, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(conv_filters)
        self.conv2 = nn.Conv1d(conv_filters, conv_filters, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(conv_filters)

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
        # PAA: (B, W, C) -> (B, W/factor, C)
        x = paa(x, self.paa_factor)

        # (B, W/factor, C) -> (B, C, W/factor) for Conv1d
        x = x.transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        # (B, 16, T) -> (B, T, 16) for LSTM
        x = x.transpose(1, 2)
        h, _ = self.lstm(x)
        h = h[:, -1, :]

        return self.fc(self.dropout(h))
