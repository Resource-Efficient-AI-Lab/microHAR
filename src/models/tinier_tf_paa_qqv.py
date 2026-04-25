"""tinier_tf_paa with QQ^T attention (no K matrix) and dim=28.

Two efficiency tweaks combined:
  1. dim=28 instead of 32 — fewer matmul ops in every layer
  2. QQ^T attention: drops the K projection, attention is softmax(QQ^T) V
     - Saves 1 Linear (D x D) and 1 matmul (D x D x N) per attention layer
     - Constraint: Q and K share the same projection (often near-zero accuracy cost)

Should give the most FLOP-efficient transformer model in the harness.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model
from .microbi_paa import paa
from .tinierhar import ConvBlock


class _MHSA_QQT(nn.Module):
    """Multi-head self-attention using Q for both query and key (QQ^T)."""

    def __init__(self, dim: int, heads: int, drop: float):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        # Only 2 projections instead of 3 (Q, V)
        self.qv = nn.Linear(dim, dim * 2, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        B, N, D = x.shape
        qv = self.qv(x).reshape(B, N, 2, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, v = qv[0], qv[1]
        # Q acts as both query and key
        attn = (q @ q.transpose(-2, -1)) * self.scale
        attn = self.drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.drop(self.proj(out))


class _TFBlockQQT(nn.Module):
    """Pre-LN transformer block with QQ^T attention."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float, drop: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _MHSA_QQT(dim, heads, drop)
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


@register_model("tinier_tf_paa_fat_qqv_h1_d2")
class TinierTransformerPAAFatQQV_H1_D2(nn.Module):
    """fat_qqv_h1 but with depth=2.

    Tests if more depth helps QQ^T + single-head: more layers might
    compensate for the constrained QQ^T attention by letting features
    iterate twice.
    """

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        super().__init__()
        kwargs.setdefault("heads", 1)
        kwargs.setdefault("depth", 2)
        self.model = TinierTransformerPAAFatQQV(
            num_channels=num_channels,
            window_size=window_size,
            num_classes=num_classes,
            **kwargs,
        )

    def forward(self, x):
        return self.model(x)


@register_model("tinier_tf_paa_fat_qqv_h1_slim")
class TinierTransformerPAAFatQQV_H1_Slim(nn.Module):
    """fat_qqv_h1 with shaved conv channels (nb_filters=3 instead of 4).

    Reduces 2F channels going into the transformer projection (6 vs 8).
    Saves ~700 params with minimal expected accuracy hit since the conv
    stack is already very narrow.
    """

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        super().__init__()
        kwargs.setdefault("heads", 1)
        kwargs.setdefault("nb_filters", 3)
        self.model = TinierTransformerPAAFatQQV(
            num_channels=num_channels,
            window_size=window_size,
            num_classes=num_classes,
            **kwargs,
        )

    def forward(self, x):
        return self.model(x)


@register_model("tinier_tf_paa_fat_qqv_h1")
class TinierTransformerPAAFatQQV_H1(nn.Module):
    """Single-head variant of fat_qqv. Skips reshape/permute overhead.

    Same dim=28 but heads=1, so the full 28-dim attention space is used
    (no split into 14-dim heads). Probably a wash or slightly better
    at this scale — testing the "single-head sufficient for tiny models"
    hypothesis.
    """

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        super().__init__()
        kwargs.setdefault("heads", 1)
        self.model = TinierTransformerPAAFatQQV(
            num_channels=num_channels,
            window_size=window_size,
            num_classes=num_classes,
            **kwargs,
        )

    def forward(self, x):
        return self.model(x)


@register_model("tinier_tf_paa_fat_qqv")
class TinierTransformerPAAFatQQV(nn.Module):
    """PAA + TinierHAR conv + 1 wide TF block with QQ^T attention.

    Defaults: PAA(2), dim=28, depth=1, heads=2.
    """

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        nb_filters: int = 4,
        nb_conv_blocks: int = 4,   # extra non-pool blocks after 2 pool blocks
        kernel_size: int = 5,
        dim: int = 28,
        depth: int = 1,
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

        F_ = nb_filters

        # TinierHAR conv stack: 2 pool blocks + N non-pool blocks
        blocks = [
            ConvBlock(1, F_, kernel_size, use_maxpool=True),
            ConvBlock(F_, 2 * F_, kernel_size, use_maxpool=True),
        ]
        for _ in range(nb_conv_blocks):
            blocks.append(ConvBlock(2 * F_, 2 * F_, kernel_size, use_maxpool=False))
        self.conv_blocks = nn.Sequential(*blocks)

        # Sequence length after PAA + 4x conv pool
        post_paa_window = window_size // paa_factor
        seq_len = post_paa_window // 4
        proj_in = 2 * F_ * num_channels  # 2F * C

        self.proj = nn.Linear(proj_in, dim, bias=False)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

        self.tf_blocks = nn.ModuleList([
            _TFBlockQQT(dim, heads, mlp_ratio, dropout) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

        self.attention = nn.Linear(dim, 1, bias=False)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        # PAA at input
        x = paa(x, self.paa_factor)
        # (B, W, C) -> (B, 1, W, C) for the 2D conv
        x = x.unsqueeze(1)

        # Conv stack
        x = self.conv_blocks(x)  # (B, 2F, T, C)

        # Reshape for transformer: (B, 2F, T, C) -> (B, T, 2F*C)
        B, Ch, T, Cin = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, Ch * Cin)

        x = self.proj(x) + self.pos
        for block in self.tf_blocks:
            x = block(x)
        x = self.norm(x)

        a = torch.softmax(self.attention(x), dim=1)
        context = (a * x).sum(dim=1)
        return self.fc(context)
