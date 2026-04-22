"""Tiny conv-transformer for HAR — custom architecture.

Goal: beat TinierHAR (9.6K, 95.86% W-F1) with fewer params.

Design recipe:
  - Depthwise-separable CNN front (saves ~1.5K vs standard conv)
  - Tiny pre-LN Transformer (won the 20K hybrid study)
  - Bahdanau attention pool (beat last-timestep/mean pool in prior tests)

Architecture:
  DSConv(C→16, k=5) + BN + ReLU + MaxPool(2)
  DSConv(16→16, k=5) + BN + ReLU + MaxPool(2)
  Linear(16 → dim) + learned positional embed
  N x Pre-LN Transformer (MHSA + MLP)
  LayerNorm → Bahdanau attention pool → Linear(dim → num_classes)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


class DSConv1d(nn.Module):
    """Depthwise Conv1d + Pointwise Conv1d."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5):
        super().__init__()
        pad = kernel_size // 2
        self.depthwise = nn.Conv1d(
            in_ch, in_ch, kernel_size, padding=pad, groups=in_ch, bias=False,
        )
        self.pointwise = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class _MHSA(nn.Module):
    def __init__(self, dim, heads, drop):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.drop(self.proj(out))


class _TFBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, drop):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _MHSA(dim, heads, drop)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, dim), nn.Dropout(drop),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


@register_model("tiny_tf")
class TinyTransformer(nn.Module):
    """Tiny conv-transformer with attention pooling."""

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

        # DS-conv front: 4x temporal reduction
        self.conv1 = DSConv1d(num_channels, conv_filters, 5)
        self.bn1 = nn.BatchNorm1d(conv_filters)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = DSConv1d(conv_filters, conv_filters, 5)
        self.bn2 = nn.BatchNorm1d(conv_filters)
        self.pool2 = nn.MaxPool1d(2)

        # Project conv features to transformer dim
        seq_len = window_size // 4
        self.proj = nn.Linear(conv_filters, dim, bias=False)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

        # Transformer stack
        self.blocks = nn.ModuleList([
            _TFBlock(dim, heads, mlp_ratio, dropout) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

        # Bahdanau attention pool
        self.attention = nn.Linear(dim, 1, bias=False)

        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        # (B, W, C) → (B, C, W) for conv
        x = x.transpose(1, 2)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))

        # (B, 16, T) → (B, T, dim)
        x = x.transpose(1, 2)
        x = self.proj(x) + self.pos

        for block in self.blocks:
            x = block(x)
        x = self.norm(x)

        # Bahdanau attention: softmax over time → weighted sum
        w = torch.softmax(self.attention(x), dim=1)  # (B, T, 1)
        context = (w * x).sum(dim=1)  # (B, dim)

        return self.fc(context)
