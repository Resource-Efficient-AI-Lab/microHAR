"""tinier_tf_paa with fat-shallow Transformer (depth=1, wider dim).

Tests the "wider single layer beats narrow multi-layer" hypothesis on top
of the PAA + TinierHAR conv + Transformer combination.

vs tinier_tf_paa (dim=20, depth=2): same kernel-launch count for half the
transformer blocks; wider features = bigger GEMMs = better GPU efficiency.

Default dim=24 actually gives FEWER params than tinier_tf_paa.
"""

import torch.nn as nn

from .registry import register_model
from .tinier_tf_paa import TinierTransformerPAA


@register_model("tinier_tf_paa_fat")
class TinierTransformerPAAFat(nn.Module):
    """tinier_tf_paa with depth=1, wider dim (default 24)."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        super().__init__()
        kwargs.setdefault("dim", 24)
        kwargs.setdefault("depth", 1)
        kwargs.setdefault("heads", 2)
        kwargs.setdefault("mlp_ratio", 2.0)
        self.model = TinierTransformerPAA(
            num_channels=num_channels,
            window_size=window_size,
            num_classes=num_classes,
            **kwargs,
        )

    def forward(self, x):
        return self.model(x)


@register_model("tinier_tf_paa_fat32")
class TinierTransformerPAAFat32(nn.Module):
    """tinier_tf_paa with depth=1, dim=32 (more aggressive fat-shallow)."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        super().__init__()
        kwargs.setdefault("dim", 32)
        kwargs.setdefault("depth", 1)
        kwargs.setdefault("heads", 2)
        kwargs.setdefault("mlp_ratio", 2.0)
        self.model = TinierTransformerPAA(
            num_channels=num_channels,
            window_size=window_size,
            num_classes=num_classes,
            **kwargs,
        )

    def forward(self, x):
        return self.model(x)
