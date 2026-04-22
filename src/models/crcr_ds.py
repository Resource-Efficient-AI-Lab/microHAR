"""CRCR with depthwise-separable 1D convolutions.

Replaces both Conv1d layers with DSConv1d = depthwise + pointwise.
Same architecture as CRCR, fewer params, similar speed (both ops are
standard Conv1d -> cuDNN-fused).

DSConv1d(in -> out, k):
  Conv1d(in, in, kernel=k, groups=in)   # depthwise
  Conv1d(in, out, kernel=1)              # pointwise

Param savings vs regular Conv1d:
  Regular: in * out * k
  DSConv:  in * k + in * out
  Ratio:   (in * out * k) / (in * (k + out)) ~ k * out / (k + out)
  For in=32, out=32, k=5: 5120 vs 1184 (~4.3x smaller)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


class DSConv1d(nn.Module):
    """Depthwise + pointwise 1D convolution."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5):
        super().__init__()
        pad = kernel_size // 2
        self.depthwise = nn.Conv1d(
            in_ch, in_ch, kernel_size=kernel_size,
            padding=pad, groups=in_ch, bias=False,
        )
        self.pointwise = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


@register_model("crcr_ds")
class CRCRDS(nn.Module):
    """CRCR with depthwise-separable 1D convolutions."""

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

        # CNN 1: DSConv1d
        self.conv1 = DSConv1d(num_channels, conv1_filters, kernel_size)
        self.bn1 = nn.BatchNorm1d(conv1_filters)
        self.pool1 = nn.MaxPool1d(2)

        # LSTM forward
        self.lstm_fw = nn.LSTM(
            input_size=conv1_filters,
            hidden_size=hidden,
            num_layers=1, batch_first=True, bidirectional=False,
        )

        # CNN 2: DSConv1d
        self.conv2 = DSConv1d(hidden, hidden, kernel_size)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.pool2 = nn.MaxPool1d(2)

        # LSTM backward via flip
        self.lstm_bw = nn.LSTM(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=1, batch_first=True, bidirectional=False,
        )

        self.dropout = nn.Dropout(dropout)
        self.attention = nn.Linear(hidden, 1, bias=False)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        # (B, W, C) -> (B, C, W)
        x = x.transpose(1, 2)

        # CNN 1
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))  # (B, 16, W/2)

        # LSTM forward
        x = x.transpose(1, 2)                            # (B, W/2, 16)
        x, _ = self.lstm_fw(x)                           # (B, W/2, H)

        # CNN 2
        x = x.transpose(1, 2)                            # (B, H, W/2)
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))  # (B, H, W/4)

        # LSTM backward via flip
        x = x.transpose(1, 2)                            # (B, W/4, H)
        x_rev = torch.flip(x, dims=[1])
        h_rev, _ = self.lstm_bw(x_rev)
        h = torch.flip(h_rev, dims=[1])

        h = self.dropout(h)
        a = torch.softmax(self.attention(h), dim=1)
        context = (a * h).sum(dim=1)
        return self.fc(context)
