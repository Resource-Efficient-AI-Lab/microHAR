"""Tiny residual conv + BiLSTM + attention — MicroBi-ConvLSTM-style backend.

Combines:
  - Residual DS-conv blocks (from tiny_tf_res)
  - Softmax layer attention over matching-size block outputs
  - BiLSTM backend (inspired by MicroBi-ConvLSTM's H=24 choice)
  - Bahdanau attention pool (instead of last timestep)

Architecture:
  Stem:    DSConv(C→16) + BN + ReLU + MaxPool(2)   [residual: 1x1 conv + BN + MaxPool]
  Block 2: DSConv(16→16) + BN + ReLU + MaxPool(2)  [residual: MaxPool only]
  Block 3: DSConv(16→16) + BN + ReLU               [residual: identity]
  Block 4: DSConv(16→16) + BN + ReLU               [residual: identity]
  Layer attention: softmax(w)·[b2, b3, b4] → (B, 16, T/4)
  BiLSTM(16 → 22) → (B, T/4, 44)
  Bahdanau attention pool → Linear → num_classes
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model
from .tiny_tf_res import ResBlock


@register_model("tiny_bilstm_res")
class TinyBiLSTMRes(nn.Module):
    """Tiny residual conv + BiLSTM + Bahdanau attention."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        lstm_hidden: int = 22,
        dropout: float = 0.2,
        **kwargs,
    ):
        super().__init__()

        # Residual DS-conv stack
        self.stem = ResBlock(num_channels, conv_filters, 5, use_maxpool=True)
        self.b2 = ResBlock(conv_filters, conv_filters, 5, use_maxpool=True)
        self.b3 = ResBlock(conv_filters, conv_filters, 5, use_maxpool=False)
        self.b4 = ResBlock(conv_filters, conv_filters, 5, use_maxpool=False)

        # Layer attention over b2, b3, b4
        self.layer_weights = nn.Parameter(torch.zeros(3))

        # BiLSTM
        self.lstm = nn.LSTM(
            conv_filters, lstm_hidden,
            num_layers=1, bidirectional=True, batch_first=True,
        )

        self.dropout = nn.Dropout(dropout)

        # Bahdanau attention pool
        self.attention = nn.Linear(2 * lstm_hidden, 1, bias=False)
        self.fc = nn.Linear(2 * lstm_hidden, num_classes)

    def forward(self, x):
        # (B, W, C) → (B, C, W)
        x = x.transpose(1, 2)

        x = self.stem(x)           # (B, 16, W/2)
        b2 = self.b2(x)            # (B, 16, W/4)
        b3 = self.b3(b2)           # (B, 16, W/4)
        b4 = self.b4(b3)           # (B, 16, W/4)

        # Layer attention
        w = torch.softmax(self.layer_weights, dim=0)
        fused = w[0] * b2 + w[1] * b3 + w[2] * b4  # (B, 16, T)

        # BiLSTM
        h = fused.transpose(1, 2)  # (B, T, 16)
        h, _ = self.lstm(h)        # (B, T, 2H)
        h = self.dropout(h)

        # Bahdanau attention pool
        a = torch.softmax(self.attention(h), dim=1)
        context = (a * h).sum(dim=1)

        return self.fc(context)
