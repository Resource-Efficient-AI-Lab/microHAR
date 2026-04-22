"""MicroBi conv front + WIDER single Transformer layer.

Hypothesis: on GPU, latency is bounded by the number of sequential ops
more than by params. Widening the single Transformer block to dim=64
should use larger GEMMs (better GPU vectorization) with the same number
of kernel launches — potentially lifting accuracy without adding energy.

Compare directly to micro_tf_lite (dim=16, depth=1) which is slow and
low-accuracy despite its small size.
"""

from .registry import register_model
from .micro_tf_lite import MicroTFLite


@register_model("micro_tf_fat")
class MicroTFFat(MicroTFLite):
    """MicroBi 1D conv front + 1 wide Transformer block (dim=64)."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        kwargs.setdefault("dim", 64)
        kwargs.setdefault("depth", 1)
        kwargs.setdefault("heads", 4)
        kwargs.setdefault("mlp_ratio", 2.0)
        super().__init__(num_channels, window_size, num_classes, **kwargs)
