"""1D conv front + PAA + tiny Transformer.

Mirrors tinier_tf_paa's architecture but swaps TinierHAR's 2D conv front
(kernel (5,1) preserving per-channel features) for MicroBi's plain 1D conv.

Hypothesis: 1D conv is more GPU-friendly than 2D (one big GEMM vs the
per-channel slicing pattern), so this should be more energy-efficient
than tinier_tf_paa, possibly at some accuracy cost.

Architecture:
  Input (B, 128, 9) -> PAA(2) -> (B, 64, 9)
  Conv1d(9->16, k=5) + BN + ReLU + MaxPool(2) -> (B, 16, 32)
  Conv1d(16->16, k=5) + BN + ReLU + MaxPool(2) -> (B, 16, 16)
  Linear(16 -> dim) + learned pos embed
  2 x Pre-LN Transformer (dim=20, depth=2)
  LayerNorm -> Bahdanau attention pool -> FC
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model
from .microbi_paa import paa
from .tiny_tf import _TFBlock


@register_model("micro_tf_paa")
class MicroTFPAA(nn.Module):
    """1D conv + PAA + tiny Transformer."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        kernel_size: int = 5,
        dim: int = 20,
        depth: int = 2,
        heads: int = 2,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        paa_factor: int = 2,
        **kwargs,
    ):
        super().__init__()
        if window_size % paa_factor != 0:
            raise ValueError(f"window_size must be divisible by paa_factor")
        self.paa_factor = paa_factor

        pad = kernel_size // 2

        # 1D conv front (MicroBi-style)
        self.conv1 = nn.Conv1d(num_channels, conv_filters, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(conv_filters)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(conv_filters, conv_filters, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(conv_filters)
        self.pool2 = nn.MaxPool1d(2)

        # Sequence length after PAA + 2 maxpools
        seq_len = window_size // paa_factor // 4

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
        # PAA at input: (B, W, C) -> (B, W/factor, C)
        x = paa(x, self.paa_factor)

        # 1D conv: (B, W', C) -> (B, C, W') -> conv -> (B, F, W'/4)
        x = x.transpose(1, 2)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))

        # (B, F, T) -> (B, T, F) for projection + transformer
        x = x.transpose(1, 2)
        x = self.proj(x) + self.pos
        for block in self.tf_blocks:
            x = block(x)
        x = self.norm(x)

        a = torch.softmax(self.attention(x), dim=1)
        context = (a * x).sum(dim=1)
        return self.fc(context)
