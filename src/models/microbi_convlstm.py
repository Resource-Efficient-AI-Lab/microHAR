"""MicroBi-ConvLSTM — ported from Mandal, arXiv:2602.06523 (2026).

Paper: "MicroBi-ConvLSTM: An Ultra-Lightweight Efficient Model for Human
       Activity Recognition on Resource Constrained Devices"

Architecture:
  Conv1d(C → 16, k=5) → BN → ReLU → MaxPool1d(2)
  Conv1d(16 → 16, k=5) → BN → ReLU → MaxPool1d(2)     # 4x temporal reduction total
  Transpose → BiLSTM(16 → 24) → last timestep → (B, 48)
  Dropout → Linear(48 → num_classes)

Despite the "ConvLSTM" name, this is a conv-then-BiLSTM stack (not a true
ConvLSTM with convs inside the gates). Following DeepConvLSTM naming convention.

Input:  (B, W, C) — our harness convention
Output: (B, num_classes)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


@register_model("microbi_convlstm")
class MicroBiConvLSTM(nn.Module):
    """Ultra-lightweight conv + BiLSTM HAR model (~10.5K params on UCI HAR)."""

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

        pad = kernel_size // 2  # "same" padding for stride 1

        # Conv stem: 2 blocks of (Conv1d → BN → ReLU → MaxPool(2))
        self.conv1 = nn.Conv1d(num_channels, conv_filters, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(conv_filters)
        self.pool1 = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(conv_filters, conv_filters, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(conv_filters)
        self.pool2 = nn.MaxPool1d(2)

        # BiLSTM: 1 layer, bidirectional
        self.lstm = nn.LSTM(
            input_size=conv_filters,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        # Classifier on last timestep
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * lstm_hidden, num_classes)

    def forward(self, x):
        # (B, W, C) → (B, C, W) for Conv1d
        x = x.transpose(1, 2)

        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))

        # (B, 16, W/4) → (B, W/4, 16) for LSTM
        x = x.transpose(1, 2)
        h, _ = self.lstm(x)  # (B, W/4, 2*lstm_hidden)

        # Last timestep aggregation
        h = h[:, -1, :]  # (B, 2*lstm_hidden)

        return self.fc(self.dropout(h))
