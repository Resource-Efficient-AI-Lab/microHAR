"""tinier_tf shrunk for efficiency.

Reduces the Transformer backend from (depth=2, dim=20) to (depth=1, dim=16),
keeping TinierHAR's conv front intact. Aims for a middleground: higher
accuracy than MicroBi-ConvLSTM, lower energy than TinierHAR.
"""

from .registry import register_model
from .tinier_tf import TinierTransformer


@register_model("tinier_tf_lite")
class TinierTransformerLite(TinierTransformer):
    """TinierHAR conv front + single tiny Transformer layer (dim=16)."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        kwargs.setdefault("dim", 16)
        kwargs.setdefault("depth", 1)
        kwargs.setdefault("heads", 2)
        super().__init__(num_channels, window_size, num_classes, **kwargs)
