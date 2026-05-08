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


@register_model("tinier_tf_paa_lite")
class TinierTransformerPAALite(nn.Module):
    """tinier_tf_lite with PAA preprocessing: depth=1, dim=16."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        super().__init__()
        kwargs.setdefault("dim", 16)
        kwargs.setdefault("depth", 1)
        kwargs.setdefault("heads", 2)
        kwargs.setdefault("mlp_ratio", 2.0)
        self._inner = TinierTransformerPAA(
            num_channels=num_channels,
            window_size=window_size,
            num_classes=num_classes,
            **kwargs,
        )

    def forward(self, x):
        return self._inner(x)


@register_model("tinier_tf_paa_lite_b2")
class TinierTransformerPAALiteB2(TinierTransformerPAALite):
    """paa_lite with nb_conv_blocks=2 (drop 2 non-pool residual blocks)."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        kwargs.setdefault("nb_conv_blocks", 2)
        super().__init__(num_channels, window_size, num_classes, **kwargs)


@register_model("tinier_tf_paa_lite_f2")
class TinierTransformerPAALiteF2(TinierTransformerPAALite):
    """paa_lite with nb_filters=2 (halve conv channels)."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        kwargs.setdefault("nb_filters", 2)
        super().__init__(num_channels, window_size, num_classes, **kwargs)


@register_model("tinier_tf_paa_lite_k3")
class TinierTransformerPAALiteK3(TinierTransformerPAALite):
    """paa_lite with kernel_size=3."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        kwargs.setdefault("kernel_size", 3)
        super().__init__(num_channels, window_size, num_classes, **kwargs)


@register_model("tinier_tf_paa_lite_min")
class TinierTransformerPAALiteMin(TinierTransformerPAALite):
    """paa_lite with all three cuts combined: f=2, b=2, k=3."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        kwargs.setdefault("nb_filters", 2)
        kwargs.setdefault("nb_conv_blocks", 2)
        kwargs.setdefault("kernel_size", 3)
        super().__init__(num_channels, window_size, num_classes, **kwargs)


@register_model("tinier_tf_paa_lite_b2f2")
class TinierTransformerPAALiteB2F2(TinierTransformerPAALite):
    """paa_lite with nb_conv_blocks=2 and nb_filters=2 (kernel stays at 5)."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        kwargs.setdefault("nb_filters", 2)
        kwargs.setdefault("nb_conv_blocks", 2)
        super().__init__(num_channels, window_size, num_classes, **kwargs)


@register_model("tinier_tf_paa_lite_b3f2")
class TinierTransformerPAALiteB3F2(TinierTransformerPAALite):
    """paa_lite with nb_filters=2 and nb_conv_blocks=3 (drop just one block)."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        kwargs.setdefault("nb_filters", 2)
        kwargs.setdefault("nb_conv_blocks", 3)
        super().__init__(num_channels, window_size, num_classes, **kwargs)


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
