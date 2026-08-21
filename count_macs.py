"""Final MAC recount: FlopCounterMode + analytic patch for fused nn.LSTM ops.

GRU decomposes to counted matmuls (verified exactly); nn.LSTM dispatches
fused aten::lstm which FlopCounterMode does not cover. For each nn.LSTM,
add T * layers * directions * 4 * (d_in*d_h + d_h*d_h) MACs via input hooks.
"""
import sys

sys.path.insert(0, r"c:/Users/edwar/OneDrive/Documents/tinyHAR")

import torch
from torch.utils.flop_counter import FlopCounterMode

from src.models import create_model

MODELS = [
    "microhar_paa_lite_f2", "microhar_paa_lite_b2", "microhar_paa_lite",
    "microhar_paa_lite_k3", "microhar_paa_lite_b2f2", "microhar_paa_lite_b3f2",
    "microhar_paa_lite_min", "microhar_paa", "microhar_paa_fat32",
    "microhar", "tinierhar", "tinierhar_4k", "microbi_convlstm",
    "microbi_convlstm_4k", "mlp_mixer",
    "deepconvlstm", "tinyhar_gru", "mlp_har", "mobilenet", "tcn", "xtinyhar",
]


def lstm_macs_from_hooks(model, x):
    """Analytic MACs for every nn.LSTM, using actual input sequence lengths."""
    records = []

    def hook(mod, inp, out):
        seq = inp[0]
        t = seq.shape[0] if not mod.batch_first else seq.shape[1]
        d_in = mod.input_size
        d_h = mod.hidden_size
        dirs = 2 if mod.bidirectional else 1
        macs = 0
        for layer in range(mod.num_layers):
            layer_in = d_in if layer == 0 else d_h * dirs
            macs += t * dirs * 4 * (layer_in * d_h + d_h * d_h)
        records.append(macs)

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, torch.nn.LSTM)]
    with torch.no_grad():
        model(x)
    for h in handles:
        h.remove()
    return sum(records)


x = torch.randn(1, 128, 9)
print(f"{'model':26s} {'flopcnt(K)':>11s} {'lstm(K)':>9s} {'TOTAL(K)':>10s}")
for name in MODELS:
    m = create_model(name, num_channels=9, window_size=128, num_classes=6)
    m.eval()
    with FlopCounterMode(display=False) as fcm:
        with torch.no_grad():
            m(x)
    base_k = fcm.get_total_flops() / 2 / 1e3
    lstm_k = lstm_macs_from_hooks(m, x) / 1e3
    print(f"{name:26s} {base_k:>11,.1f} {lstm_k:>9,.1f} {base_k + lstm_k:>10,.1f}")
