"""Tiny conv-transformer with layer attention — experimental.

Variant of tiny_tf that adds a small multi-scale fusion:
  - Stem + 3 DS-conv blocks all produce (B, 16, 32) after pooling
  - Softmax-weighted sum over the 3 matching-size block outputs
  - Learnable scalar weights = "attention over layers"

Rationale: blocks 2-4 share shape, so we can cheaply let the model decide
which depth to rely on. Adds only 3 params vs tiny_tf but provides the
feature-reuse benefit residuals give, without the residual's rigid add.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model
from .tiny_tf import DSConv1d, _TFBlock


@register_model("tiny_tf_la")
class TinyTransformerLA(nn.Module):
    """Tiny conv-transformer with softmax attention over conv block outputs."""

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

        # Stem: DSConv + pool → (B, 16, W/2)
        self.stem_conv = DSConv1d(num_channels, conv_filters, 5)
        self.stem_bn = nn.BatchNorm1d(conv_filters)
        self.stem_pool = nn.MaxPool1d(2)

        # Block 2: DSConv + pool → (B, 16, W/4)
        self.b2_conv = DSConv1d(conv_filters, conv_filters, 5)
        self.b2_bn = nn.BatchNorm1d(conv_filters)
        self.b2_pool = nn.MaxPool1d(2)

        # Block 3: DSConv (no pool) → (B, 16, W/4)
        self.b3_conv = DSConv1d(conv_filters, conv_filters, 5)
        self.b3_bn = nn.BatchNorm1d(conv_filters)

        # Block 4: DSConv (no pool) → (B, 16, W/4)
        self.b4_conv = DSConv1d(conv_filters, conv_filters, 5)
        self.b4_bn = nn.BatchNorm1d(conv_filters)

        # Layer attention weights — 3 scalars, softmax-normalized
        self.layer_weights = nn.Parameter(torch.zeros(3))

        # Project fused feature to transformer dim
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

        # Stem
        x = self.stem_pool(F.relu(self.stem_bn(self.stem_conv(x))))

        # Block 2 (with pool) — matching-size output
        b2 = self.b2_pool(F.relu(self.b2_bn(self.b2_conv(x))))

        # Block 3 (no pool, sequentially after b2)
        b3 = F.relu(self.b3_bn(self.b3_conv(b2)))

        # Block 4 (no pool, after b3)
        b4 = F.relu(self.b4_bn(self.b4_conv(b3)))

        # Layer attention: softmax over the 3 weights, weighted sum of layer outputs
        w = torch.softmax(self.layer_weights, dim=0)
        fused = w[0] * b2 + w[1] * b3 + w[2] * b4  # (B, 16, T)

        # Project + transformer
        z = fused.transpose(1, 2)  # (B, T, 16)
        z = self.proj(z) + self.pos

        for block in self.blocks:
            z = block(z)
        z = self.norm(z)

        # Bahdanau attention pool
        a = torch.softmax(self.attention(z), dim=1)
        context = (a * z).sum(dim=1)

        return self.fc(context)
