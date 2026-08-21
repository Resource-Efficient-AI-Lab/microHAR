"""Shrunk baseline controls for the sub-5K frontier claim.

TinierHAR and MicroBi-ConvLSTM scaled down to the champion's size band
(~3.5-4.5K parameters on UCI HAR) by reducing recurrent hidden width and
conv filters, keeping every other architectural element unchanged. These
exist to test whether the sub-5K Pareto segment is a property of the
microHAR architecture or an artifact of only microHAR variants having
been built below 5K.
"""

from .registry import register_model
from .tinierhar import TinierHAR
from .microbi_convlstm import MicroBiConvLSTM


@register_model("tinierhar_4k")
class TinierHAR4K(TinierHAR):
    """TinierHAR with GRU width 16->8 (all else per reference defaults)."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        kwargs.setdefault("nb_units_gru", 8)
        super().__init__(num_channels, window_size, num_classes, **kwargs)


@register_model("microbi_convlstm_4k")
class MicroBiConvLSTM4K(MicroBiConvLSTM):
    """MicroBi-ConvLSTM with conv filters 16->12 and LSTM hidden 24->12."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        kwargs.setdefault("conv_filters", 12)
        kwargs.setdefault("lstm_hidden", 12)
        super().__init__(num_channels, window_size, num_classes, **kwargs)
