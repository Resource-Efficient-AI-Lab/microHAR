"""TinierHAR + Transformer backend.

Keeps TinierHAR's exact 2D conv structure (which preserves per-channel
feature separation until the final flatten), but swaps the BiGRU backend
for a tiny pre-LN Transformer.

Architecture:
  Input (B, W, C) -> unsqueeze -> (B, 1, W, C)
  TinierHAR's 6 ConvBlocks (2 pool + 4 non-pool residual, Conv2d kernel (5,1))
  Reshape (B, 2F, T, C) -> (B, T, 2F*C)
  Linear projection to transformer dim
  Learned positional embedding
  2x Pre-LN Transformer (MHSA + MLP)
  LayerNorm -> Bahdanau attention pool -> FC
"""

import torch
import torch.nn as nn

from .registry import register_model
from .tinierhar import ConvBlock
from .tiny_tf import _TFBlock


@register_model("tinier_tf")
class TinierTransformer(nn.Module):
    """TinierHAR's conv front + tiny Transformer backend."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        nb_filters: int = 4,
        nb_conv_blocks: int = 4,   # extra non-pool blocks after 2 pool blocks
        kernel_size: int = 5,
        dim: int = 20,
        depth: int = 2,
        heads: int = 2,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        F = nb_filters

        # TinierHAR's conv stack: 2 pool blocks + N non-pool blocks
        blocks = [
            ConvBlock(1, F, kernel_size, use_maxpool=True),
            ConvBlock(F, 2 * F, kernel_size, use_maxpool=True),
        ]
        for _ in range(nb_conv_blocks):
            blocks.append(ConvBlock(2 * F, 2 * F, kernel_size, use_maxpool=False))
        self.conv_blocks = nn.Sequential(*blocks)

        # Input to transformer is (B, T=W/4, 2F*C)
        seq_len = window_size // 4
        proj_in = 2 * F * num_channels
        self.proj = nn.Linear(proj_in, dim, bias=False)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

        # Transformer
        self.tf_blocks = nn.ModuleList([
            _TFBlock(dim, heads, mlp_ratio, dropout) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

        # Bahdanau attention pool
        self.attention = nn.Linear(dim, 1, bias=False)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        # (B, W, C) -> (B, 1, W, C)
        x = x.unsqueeze(1)

        # Conv stack: (B, 2F, W/4, C)
        x = self.conv_blocks(x)

        # Reshape for transformer: (B, 2F, T, C) -> (B, T, 2F*C)
        B, Ch, T, Cin = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, Ch * Cin)

        # Transformer
        x = self.proj(x) + self.pos
        for block in self.tf_blocks:
            x = block(x)
        x = self.norm(x)

        # Bahdanau attention pool
        a = torch.softmax(self.attention(x), dim=1)
        context = (a * x).sum(dim=1)
        return self.fc(context)
