"""Tiny residual conv + BiGRU + layer attention + Bahdanau pool.

Same architecture as tiny_bilstm_res, but BiGRU (3 gates) instead of BiLSTM
(4 gates). Saves ~25% on the recurrent params, so we can use a slightly
larger hidden dim. Hidden=26 keeps total at ~8.7K.
"""

import torch
import torch.nn as nn

from .registry import register_model
from .tiny_tf_res import ResBlock


@register_model("tiny_bigru_res")
class TinyBiGRURes(nn.Module):
    """Tiny residual conv + BiGRU + Bahdanau attention pool."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        gru_hidden: int = 26,
        dropout: float = 0.2,
        **kwargs,
    ):
        super().__init__()

        self.stem = ResBlock(num_channels, conv_filters, 5, use_maxpool=True)
        self.b2 = ResBlock(conv_filters, conv_filters, 5, use_maxpool=True)
        self.b3 = ResBlock(conv_filters, conv_filters, 5, use_maxpool=False)
        self.b4 = ResBlock(conv_filters, conv_filters, 5, use_maxpool=False)

        # Layer attention over b2, b3, b4
        self.layer_weights = nn.Parameter(torch.zeros(3))

        # BiGRU
        self.gru = nn.GRU(
            conv_filters, gru_hidden,
            num_layers=1, bidirectional=True, batch_first=True,
        )

        self.dropout = nn.Dropout(dropout)
        self.attention = nn.Linear(2 * gru_hidden, 1, bias=False)
        self.fc = nn.Linear(2 * gru_hidden, num_classes)

    def forward(self, x):
        x = x.transpose(1, 2)

        x = self.stem(x)           # (B, 16, W/2)
        b2 = self.b2(x)            # (B, 16, W/4)
        b3 = self.b3(b2)           # (B, 16, W/4)
        b4 = self.b4(b3)           # (B, 16, W/4)

        w = torch.softmax(self.layer_weights, dim=0)
        fused = w[0] * b2 + w[1] * b3 + w[2] * b4

        h = fused.transpose(1, 2)
        h, _ = self.gru(h)
        h = self.dropout(h)

        a = torch.softmax(self.attention(h), dim=1)
        context = (a * h).sum(dim=1)

        return self.fc(context)
