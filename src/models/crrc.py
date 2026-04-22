"""CRRC: Conv -> RNN_fw -> RNN_bw -> Conv -> pool -> FC.

Variant of CRCR with the second conv moved to after both RNNs.
The backward LSTM sees forward-contextualized features (stacked directional),
then a final conv extracts local patterns from the fully bidirectional rep.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


@register_model("crrc")
class CRRC(nn.Module):
    """Conv -> LSTM_fw -> LSTM_bw -> Conv -> attention pool -> FC."""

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

        # LSTM forward
        self.lstm_fw = nn.LSTM(
            input_size=conv1_filters,
            hidden_size=hidden,
            num_layers=1, batch_first=True, bidirectional=False,
        )

        # LSTM backward (consumes forward output)
        self.lstm_bw = nn.LSTM(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=1, batch_first=True, bidirectional=False,
        )

        # CNN 2 — operates on bidirectionally-contextualized features
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.pool2 = nn.MaxPool1d(2)

        self.dropout = nn.Dropout(dropout)
        self.attention = nn.Linear(hidden, 1, bias=False)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        # (B, W, C) -> (B, C, W)
        x = x.transpose(1, 2)

        # CNN 1
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))  # (B, 16, W/2)

        # LSTM fw
        x = x.transpose(1, 2)                            # (B, W/2, 16)
        h_fw, _ = self.lstm_fw(x)                        # (B, W/2, H)

        # LSTM bw on forward output via flip
        h_rev = torch.flip(h_fw, dims=[1])
        h_bw_rev, _ = self.lstm_bw(h_rev)
        h_bw = torch.flip(h_bw_rev, dims=[1])            # (B, W/2, H)

        # CNN 2
        c = h_bw.transpose(1, 2)                         # (B, H, W/2)
        c = self.pool2(F.relu(self.bn2(self.conv2(c))))  # (B, H, W/4)

        # Attention pool over time
        c = c.transpose(1, 2)                            # (B, W/4, H)
        c = self.dropout(c)
        a = torch.softmax(self.attention(c), dim=1)
        context = (a * c).sum(dim=1)

        return self.fc(context)
