"""CNN -> RNN(forward) -> CNN -> RNN(backward) -> pool -> FC.

Alternating directional architecture: each conv block gives the next RNN
a different feature space, and the two RNNs see the sequence from
opposite directions. More expressive than BiLSTM at similar params since
there's a conv refinement between the two directions.

Architecture:
  Conv1d(C -> 16) + BN + ReLU + MaxPool(2)
  LSTM forward (16 -> H)
  Conv1d(H -> H) + BN + ReLU + MaxPool(2)
  LSTM backward (H -> H) via flip-apply-flip
  Bahdanau attention pool -> FC
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


@register_model("crcr")
class CRCR(nn.Module):
    """Conv -> LSTM_fw -> Conv -> LSTM_bw pipeline."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv1_filters: int = 16,
        kernel_size: int = 5,
        hidden: int = 32,
        dropout: float = 0.2,
        **kwargs,
    ):
        super().__init__()
        pad = kernel_size // 2

        # CNN 1
        self.conv1 = nn.Conv1d(num_channels, conv1_filters, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(conv1_filters)
        self.pool1 = nn.MaxPool1d(2)

        # LSTM forward (causal: hidden[t] depends on x[0..t])
        self.lstm_fw = nn.LSTM(
            input_size=conv1_filters,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )

        # CNN 2 — operates on forward-RNN-refined features
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.pool2 = nn.MaxPool1d(2)

        # LSTM backward (hidden_b[t] depends on x[t..T] via flip trick)
        self.lstm_bw = nn.LSTM(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )

        self.dropout = nn.Dropout(dropout)

        # Bahdanau attention pool
        self.attention = nn.Linear(hidden, 1, bias=False)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        # (B, W, C) -> (B, C, W)
        x = x.transpose(1, 2)

        # CNN 1
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))  # (B, 16, W/2)

        # LSTM forward: needs (B, T, F) layout
        x = x.transpose(1, 2)                            # (B, W/2, 16)
        x, _ = self.lstm_fw(x)                           # (B, W/2, H)

        # CNN 2 operates on temporal+feature dim
        x = x.transpose(1, 2)                            # (B, H, W/2)
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))  # (B, H, W/4)

        # LSTM backward: flip time, run, flip back
        x = x.transpose(1, 2)                            # (B, W/4, H)
        x_rev = torch.flip(x, dims=[1])
        h_rev, _ = self.lstm_bw(x_rev)
        h = torch.flip(h_rev, dims=[1])                  # (B, W/4, H)

        h = self.dropout(h)

        # Bahdanau attention pool over time
        a = torch.softmax(self.attention(h), dim=1)      # (B, T, 1)
        context = (a * h).sum(dim=1)                     # (B, H)

        return self.fc(context)
