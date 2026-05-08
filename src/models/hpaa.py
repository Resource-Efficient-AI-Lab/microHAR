"""Hierarchical PAA: multi-scale input augmentation.

Compute PAA at multiple factors, align them to a common length via repeat,
and concatenate along the channel dim. Gives the downstream pipeline
direct access to both medium- and coarse-resolution views simultaneously.

For tinier_tf_paa_fat32 with PAA factors {2, 4}:
  Input (B, 128, 9)
  PAA(2) -> (B, 64, 9)
  PAA(4) -> (B, 32, 9) -> repeat 2x along time -> (B, 64, 9)
  Concat -> (B, 64, 18)

Cost: ~+2.3K params from wider initial projection (extra C channels).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model
from .microbi_paa import paa
from .tinier_tf import TinierTransformer


def hierarchical_paa(x: torch.Tensor, factors=(2, 4)) -> torch.Tensor:
    """Compute PAA at each factor, align to shortest factor's length, concat channels.

    Returns: (B, W // min_factor, len(factors) * C)
    """
    target_len = x.shape[1] // min(factors)
    parts = []
    for f in factors:
        y = paa(x, f)                       # (B, W/f, C)
        # Upsample to target_len by repeating each value
        repeat = target_len // y.shape[1]
        if repeat > 1:
            y = y.repeat_interleave(repeat, dim=1)
        parts.append(y)
    return torch.cat(parts, dim=-1)         # (B, target_len, len(factors) * C)


@register_model("tinier_tf_hpaa_fat32")
class TinierTransformerHPAAFat32(nn.Module):
    """tinier_tf_paa_fat32 with hierarchical PAA at the input."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        paa_factors=(2, 4),
        dim: int = 32,
        depth: int = 1,
        heads: int = 2,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.paa_factors = tuple(paa_factors)
        min_factor = min(self.paa_factors)
        if window_size % max(self.paa_factors) != 0:
            raise ValueError("window_size must be divisible by max paa_factor")

        # After hierarchical PAA, channels = len(factors) * num_channels
        effective_channels = len(self.paa_factors) * num_channels
        effective_window = window_size // min_factor

        self.model = TinierTransformer(
            num_channels=effective_channels,
            window_size=effective_window,
            num_classes=num_classes,
            dim=dim, depth=depth, heads=heads, mlp_ratio=mlp_ratio, dropout=dropout,
            **kwargs,
        )

    def forward(self, x):
        x = hierarchical_paa(x, self.paa_factors)
        return self.model(x)


@register_model("tinier_tf_hpaa")
class TinierTransformerHPAA(nn.Module):
    """tinier_tf_paa with hierarchical PAA (depth=2, dim=20, default config)."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        paa_factors=(2, 4),
        dim: int = 20,
        depth: int = 2,
        heads: int = 2,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.paa_factors = tuple(paa_factors)
        min_factor = min(self.paa_factors)
        if window_size % max(self.paa_factors) != 0:
            raise ValueError("window_size must be divisible by max paa_factor")

        effective_channels = len(self.paa_factors) * num_channels
        effective_window = window_size // min_factor

        self.model = TinierTransformer(
            num_channels=effective_channels,
            window_size=effective_window,
            num_classes=num_classes,
            dim=dim, depth=depth, heads=heads, mlp_ratio=mlp_ratio, dropout=dropout,
            **kwargs,
        )

    def forward(self, x):
        x = hierarchical_paa(x, self.paa_factors)
        return self.model(x)
