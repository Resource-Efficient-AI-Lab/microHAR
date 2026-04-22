"""MicroBi-ConvLSTM + Bahdanau attention pool.

Exactly MicroBi-ConvLSTM, but replaces "last timestep" aggregation with
Bahdanau attention over time. Adds ~50 params.

Hypothesis: attention pool reliably adds ~1% accuracy at near-zero extra
compute. Should match MicroBi's efficiency while closing the accuracy gap
to TinierHAR.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


@register_model("micro_bilstm_attn")
class MicroBiLSTMAttn(nn.Module):
    """MicroBi-ConvLSTM with attention pool instead of last-timestep."""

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

        # Conv stem (identical to MicroBi-ConvLSTM)
        self.conv1 = nn.Conv1d(num_channels, conv_filters, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(conv_filters)
        self.pool1 = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(conv_filters, conv_filters, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(conv_filters)
        self.pool2 = nn.MaxPool1d(2)

        # BiLSTM (identical)
        self.lstm = nn.LSTM(
            input_size=conv_filters,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        # Bahdanau attention pool replaces last-timestep aggregation
        self.attention = nn.Linear(2 * lstm_hidden, 1, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * lstm_hidden, num_classes)

    def forward(self, x):
        # (B, W, C) → (B, C, W)
        x = x.transpose(1, 2)

        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))

        # (B, 16, W/4) → (B, W/4, 16)
        x = x.transpose(1, 2)
        h, _ = self.lstm(x)  # (B, T, 2*lstm_hidden)

        # Bahdanau attention pool
        a = torch.softmax(self.attention(h), dim=1)  # (B, T, 1)
        context = (a * h).sum(dim=1)  # (B, 2*lstm_hidden)

        return self.fc(self.dropout(context))
