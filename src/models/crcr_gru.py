"""crcr variant with GRU instead of LSTM.

GRU has 3 gates vs LSTM's 4, so the two RNNs use ~25% fewer params.
Direct comparison: same architecture, same hidden dim, different recurrence.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


@register_model("crcr_gru")
class CRCRGru(nn.Module):
    """Conv -> GRU_fw -> Conv -> GRU_bw -> attention pool -> FC."""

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

        self.conv1 = nn.Conv1d(num_channels, conv1_filters, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(conv1_filters)
        self.pool1 = nn.MaxPool1d(2)

        self.gru_fw = nn.GRU(
            input_size=conv1_filters,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )

        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.pool2 = nn.MaxPool1d(2)

        self.gru_bw = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )

        self.dropout = nn.Dropout(dropout)
        self.attention = nn.Linear(hidden, 1, bias=False)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        x = x.transpose(1, 2)                            # (B, C, W)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))  # (B, 16, W/2)

        x = x.transpose(1, 2)                            # (B, W/2, 16)
        x, _ = self.gru_fw(x)                            # (B, W/2, H)

        x = x.transpose(1, 2)                            # (B, H, W/2)
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))  # (B, H, W/4)

        x = x.transpose(1, 2)                            # (B, W/4, H)
        x_rev = torch.flip(x, dims=[1])
        h_rev, _ = self.gru_bw(x_rev)
        h = torch.flip(h_rev, dims=[1])

        h = self.dropout(h)

        a = torch.softmax(self.attention(h), dim=1)
        context = (a * h).sum(dim=1)

        return self.fc(context)
