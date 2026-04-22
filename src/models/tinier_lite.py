"""TinierHAR with reduced conv depth — middleground between TinierHAR and MicroBi-ConvLSTM.

Same as TinierHAR (2D Conv(5,1), DS-conv, residual, BiGRU(16), Bahdanau attention)
but with only 2 non-pool residual blocks instead of 4. The goal is to keep
TinierHAR's per-channel preservation and accuracy advantage while cutting
sequential conv latency to save energy.
"""

import torch.nn as nn

from .registry import register_model
from .tinierhar import TinierHAR


@register_model("tinier_lite")
class TinierLite(TinierHAR):
    """TinierHAR with nb_conv_blocks=2 instead of 4 (4 total blocks instead of 6)."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        kwargs.setdefault("nb_conv_blocks", 2)
        super().__init__(num_channels, window_size, num_classes, **kwargs)
