"""MicroBi-ConvLSTM augmentation experiments — push accuracy without breaking efficiency.

Three variants of MicroBi-ConvLSTM that change ONLY the aggregation strategy
and/or the conv2 kernel layout, keeping all cuDNN-fused ops intact.

  micro_v2:  mean + last hybrid pooling                  (~10.8K params)
  micro_v2b: micro_v2 + dilated Conv2 (d=2)              (~10.8K params)
  micro_v2c: mean + max + last triple pooling            (~11.1K params)

All other components match MicroBi-ConvLSTM exactly:
  Conv1d(9→16, k=5) + BN + ReLU + MaxPool(2)
  Conv1d(16→16, k=5) + BN + ReLU + MaxPool(2)
  BiLSTM(16 → 24)
  Dropout + FC
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


class _MicroBiBase(nn.Module):
    """Shared MicroBi conv front + BiLSTM. Subclasses define aggregation."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        kernel_size: int = 5,
        lstm_hidden: int = 24,
        dropout: float = 0.2,
        conv2_dilation: int = 1,
        agg_factor: int = 2,   # number of pool views concatenated
    ):
        super().__init__()
        pad = kernel_size // 2

        self.conv1 = nn.Conv1d(num_channels, conv_filters, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(conv_filters)
        self.pool1 = nn.MaxPool1d(2)

        # Conv2 with optional dilation (preserves length via padding)
        pad2 = (kernel_size - 1) // 2 * conv2_dilation
        self.conv2 = nn.Conv1d(
            conv_filters, conv_filters, kernel_size,
            padding=pad2, dilation=conv2_dilation,
        )
        self.bn2 = nn.BatchNorm1d(conv_filters)
        self.pool2 = nn.MaxPool1d(2)

        self.lstm = nn.LSTM(
            input_size=conv_filters,
            hidden_size=lstm_hidden,
            num_layers=1, batch_first=True, bidirectional=True,
        )

        self.dropout = nn.Dropout(dropout)
        # FC input dim scales with how many pool views we concat
        self.fc = nn.Linear(2 * lstm_hidden * agg_factor, num_classes)

    def _conv_lstm(self, x):
        # (B, W, C) -> (B, C, W) for conv
        x = x.transpose(1, 2)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        # (B, F, T') -> (B, T', F) for LSTM
        x = x.transpose(1, 2)
        h, _ = self.lstm(x)  # (B, T', 2*lstm_hidden)
        return h


@register_model("micro_v2")
class MicroV2(_MicroBiBase):
    """MicroBi + mean + last hybrid pooling."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        kwargs.setdefault("agg_factor", 2)
        super().__init__(num_channels, window_size, num_classes, **kwargs)

    def forward(self, x):
        h = self._conv_lstm(x)               # (B, T, 2H)
        last = h[:, -1, :]                   # (B, 2H)
        mean = h.mean(dim=1)                 # (B, 2H)
        z = torch.cat([last, mean], dim=-1)  # (B, 4H)
        return self.fc(self.dropout(z))


@register_model("micro_v2b")
class MicroV2B(_MicroBiBase):
    """micro_v2 + dilated Conv2 (d=2) for larger receptive field."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        kwargs.setdefault("conv2_dilation", 2)
        kwargs.setdefault("agg_factor", 2)
        super().__init__(num_channels, window_size, num_classes, **kwargs)

    def forward(self, x):
        h = self._conv_lstm(x)
        last = h[:, -1, :]
        mean = h.mean(dim=1)
        z = torch.cat([last, mean], dim=-1)
        return self.fc(self.dropout(z))


@register_model("micro_v2c")
class MicroV2C(_MicroBiBase):
    """MicroBi + mean + max + last triple pooling."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        kwargs.setdefault("agg_factor", 3)
        super().__init__(num_channels, window_size, num_classes, **kwargs)

    def forward(self, x):
        h = self._conv_lstm(x)
        last = h[:, -1, :]
        mean = h.mean(dim=1)
        maxp = h.max(dim=1).values
        z = torch.cat([last, mean, maxp], dim=-1)
        return self.fc(self.dropout(z))


@register_model("micro_v3")
class MicroV3(_MicroBiBase):
    """First + last pooling — proper BiLSTM aggregation.

    BiLSTM's forward direction has full context at h[:, -1, :], while
    the backward direction has full context at h[:, 0, :]. Concatenating
    both gives a complete picture.

    Includes dilated conv2 (d=2) from v2b for the efficiency win.
    """

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        kwargs.setdefault("conv2_dilation", 2)
        kwargs.setdefault("agg_factor", 2)
        super().__init__(num_channels, window_size, num_classes, **kwargs)

    def forward(self, x):
        h = self._conv_lstm(x)               # (B, T, 2H)
        last = h[:, -1, :]                   # forward LSTM's full context
        first = h[:, 0, :]                   # backward LSTM's full context
        z = torch.cat([first, last], dim=-1)
        return self.fc(self.dropout(z))
