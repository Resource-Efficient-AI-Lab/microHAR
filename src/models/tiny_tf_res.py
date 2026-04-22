"""Tiny conv-transformer with residuals + layer attention — experimental.

Combines what helped so far:
  - Depthwise-separable CNN (efficient front)
  - Per-block residual connections (gradient flow, matches TinierHAR)
  - Softmax-weighted layer attention over matching-size outputs (cheap multi-scale)
  - Tiny Transformer + Bahdanau attention pool (best backend at 20K scale)

Architecture:
  Stem:    DSConv(C→16) + BN + ReLU + MaxPool(2)   [residual: 1x1 conv + BN + MaxPool]
  Block 2: DSConv(16→16) + BN + ReLU + MaxPool(2)  [residual: MaxPool only]
  Block 3: DSConv(16→16) + BN + ReLU               [residual: identity]
  Block 4: DSConv(16→16) + BN + ReLU               [residual: identity]
  Layer attention: softmax(w)·[b2, b3, b4] → (B, 16, T/4)
  Linear(16→dim) + learned pos embed
  2x Pre-LN Transformer
  LayerNorm → Bahdanau attention pool → FC

No activation after residual add (matches TinierHAR).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model
from .tiny_tf import DSConv1d, _TFBlock


class ResBlock(nn.Module):
    """DSConv block with residual connection. Optional maxpool."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, use_maxpool: bool = False):
        super().__init__()
        self.conv = DSConv1d(in_ch, out_ch, kernel_size)
        self.bn = nn.BatchNorm1d(out_ch)
        self.use_maxpool = use_maxpool
        self.pool = nn.MaxPool1d(2) if use_maxpool else None

        # Shortcut: 1x1 conv if channels differ, maxpool if main path pools
        shortcut_layers = []
        if in_ch != out_ch:
            shortcut_layers.append(nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False))
            shortcut_layers.append(nn.BatchNorm1d(out_ch))
        if use_maxpool:
            shortcut_layers.append(nn.MaxPool1d(2))
        self.shortcut = nn.Sequential(*shortcut_layers) if shortcut_layers else nn.Identity()

    def forward(self, x):
        main = F.relu(self.bn(self.conv(x)))
        if self.pool is not None:
            main = self.pool(main)
        return main + self.shortcut(x)  # no activation after add


@register_model("tiny_tf_res")
class TinyTransformerRes(nn.Module):
    """Tiny conv-transformer with residual blocks + layer attention."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        dim: int = 20,
        depth: int = 2,
        heads: int = 2,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()

        # Conv stack with residuals
        self.stem = ResBlock(num_channels, conv_filters, 5, use_maxpool=True)
        self.b2 = ResBlock(conv_filters, conv_filters, 5, use_maxpool=True)
        self.b3 = ResBlock(conv_filters, conv_filters, 5, use_maxpool=False)
        self.b4 = ResBlock(conv_filters, conv_filters, 5, use_maxpool=False)

        # Layer attention over b2, b3, b4 (all (B, 16, W/4))
        self.layer_weights = nn.Parameter(torch.zeros(3))

        # Project + pos embed
        seq_len = window_size // 4
        self.proj = nn.Linear(conv_filters, dim, bias=False)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

        # Transformer
        self.blocks = nn.ModuleList([
            _TFBlock(dim, heads, mlp_ratio, dropout) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

        # Bahdanau attention pool
        self.attention = nn.Linear(dim, 1, bias=False)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        # (B, W, C) → (B, C, W)
        x = x.transpose(1, 2)

        x = self.stem(x)           # (B, 16, W/2)
        b2 = self.b2(x)            # (B, 16, W/4)
        b3 = self.b3(b2)           # (B, 16, W/4)
        b4 = self.b4(b3)           # (B, 16, W/4)

        # Layer attention over matching-size outputs
        w = torch.softmax(self.layer_weights, dim=0)
        fused = w[0] * b2 + w[1] * b3 + w[2] * b4

        # Transformer
        z = fused.transpose(1, 2)  # (B, W/4, 16)
        z = self.proj(z) + self.pos
        for block in self.blocks:
            z = block(z)
        z = self.norm(z)

        # Bahdanau attention pool
        a = torch.softmax(self.attention(z), dim=1)
        context = (a * z).sum(dim=1)
        return self.fc(context)
