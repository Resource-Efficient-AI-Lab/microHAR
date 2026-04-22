"""MicroBi-ConvLSTM's fast 1D conv front + single tiny Transformer layer.

Target: match or beat MicroBi-ConvLSTM's energy profile while surpassing
its accuracy. Uses only 2 conv blocks (vs TinierHAR's 6) and a single
Transformer layer (vs tinier_tf's 2 layers).

Architecture:
  Conv1d(C → 16, k=5) + BN + ReLU + MaxPool(2)
  Conv1d(16 → 16, k=5) + BN + ReLU + MaxPool(2)
  Linear(16 → dim) + learned pos embed
  1x Pre-LN Transformer (MHSA + MLP)
  LayerNorm → Bahdanau attention pool → FC
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model
from .tiny_tf import _TFBlock


@register_model("micro_tf_lite")
class MicroTFLite(nn.Module):
    """Fast 1D conv front + single tiny Transformer layer."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        kernel_size: int = 5,
        dim: int = 16,
        depth: int = 1,
        heads: int = 2,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        pad = kernel_size // 2

        # MicroBi-style 1D conv front
        self.conv1 = nn.Conv1d(num_channels, conv_filters, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(conv_filters)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(conv_filters, conv_filters, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(conv_filters)
        self.pool2 = nn.MaxPool1d(2)

        # Project conv features to transformer dim (no-op if dim == conv_filters)
        seq_len = window_size // 4
        self.proj = nn.Linear(conv_filters, dim, bias=False)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

        self.tf_blocks = nn.ModuleList([
            _TFBlock(dim, heads, mlp_ratio, dropout) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

        self.attention = nn.Linear(dim, 1, bias=False)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        # (B, W, C) → (B, C, W)
        x = x.transpose(1, 2)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))

        # (B, 16, T) → (B, T, 16)
        x = x.transpose(1, 2)
        x = self.proj(x) + self.pos
        for block in self.tf_blocks:
            x = block(x)
        x = self.norm(x)

        a = torch.softmax(self.attention(x), dim=1)
        context = (a * x).sum(dim=1)
        return self.fc(context)
