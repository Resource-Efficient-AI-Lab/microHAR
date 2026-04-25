"""TinierHAR conv + Transformer with PAA pre-compression.

PAA(factor=2) at the input halves the sequence length before everything.
After the TinierHAR conv front (4x downsampling), the transformer sees
16 timesteps instead of 32 -> attention compute is 4x cheaper (O(N^2)).

Designed to test if PAA gives quadratic speedup on transformer-based models
without much accuracy loss. Same params as tinier_tf except for a smaller
positional embedding (seq_len 16 vs 32).
"""

import torch.nn as nn

from .registry import register_model
from .microbi_paa import paa
from .tinier_tf import TinierTransformer


@register_model("tinier_tf_paa")
class TinierTransformerPAA(nn.Module):
    """tinier_tf with PAA preprocessing for quadratic attention speedup."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        paa_factor: int = 2,
        **kwargs,
    ):
        super().__init__()
        if window_size % paa_factor != 0:
            raise ValueError(f"window_size ({window_size}) must be divisible by paa_factor ({paa_factor})")
        self.paa_factor = paa_factor

        # Build inner model with the post-PAA window size
        self.model = TinierTransformer(
            num_channels=num_channels,
            window_size=window_size // paa_factor,
            num_classes=num_classes,
            **kwargs,
        )

    def forward(self, x):
        # PAA at input: (B, W, C) -> (B, W/factor, C)
        x = paa(x, self.paa_factor)
        return self.model(x)
