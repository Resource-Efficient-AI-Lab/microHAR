"""MicroBi-style architecture with BiGRU instead of BiLSTM.

Direct swap: same conv stack, same aggregation, just GRU (3 gates) replacing
LSTM (4 gates). GRU saves ~25% on the recurrent params.

For UCI HAR with hidden=24 default:
  MicroBi (BiLSTM): 10,454 params
  MicroBi (BiGRU):   8,438 params  -- ~19% smaller

Could go either way on speed:
  - On desktop GPU: cuDNN's LSTM kernel is more heavily optimized than GRU,
    so LSTM was actually faster in our crcr/crcr_gru comparison.
  - On mobile GPU/CPU: no cuDNN; GRU's simpler structure (3 gates vs 4)
    should win on energy.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


@register_model("microbi_bigru")
class MicroBiBiGRU(nn.Module):
    """MicroBi-ConvLSTM with BiGRU instead of BiLSTM."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        kernel_size: int = 5,
        gru_hidden: int = 24,
        dropout: float = 0.2,
        **kwargs,
    ):
        super().__init__()
        pad = kernel_size // 2

        self.conv1 = nn.Conv1d(num_channels, conv_filters, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(conv_filters)
        self.pool1 = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(conv_filters, conv_filters, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(conv_filters)
        self.pool2 = nn.MaxPool1d(2)

        self.gru = nn.GRU(
            input_size=conv_filters,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * gru_hidden, num_classes)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))

        x = x.transpose(1, 2)
        h, _ = self.gru(x)
        h = h[:, -1, :]

        return self.fc(self.dropout(h))
