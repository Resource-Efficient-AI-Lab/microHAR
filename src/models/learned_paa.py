"""Learned PAA: depthwise strided Conv1d as a drop-in for fixed averaging.

Standard PAA averages over non-overlapping windows. Learned PAA replaces
the fixed 1/K weights with a depthwise strided Conv1d, initialized to
1/K (averaging) for warm start. The model can refine per-channel weights
during training — at worst stays at averaging, at best discovers a
better aggregation (e.g. emphasize endpoints, learned max-like, etc.).

Cost: num_channels × kernel_size params (e.g. 9*2=18 for UCI HAR with PAA(2)).

Usage:
  self.paa = LearnedPAA(num_channels=9, factor=2)
  x = self.paa(x)   # (B, W, C) -> (B, W//factor, C)
"""

import torch
import torch.nn as nn

from .registry import register_model


class LearnedPAA(nn.Module):
    """Depthwise strided Conv1d, init as averaging."""

    def __init__(self, num_channels: int, factor: int = 2):
        super().__init__()
        self.factor = factor
        self.conv = nn.Conv1d(
            num_channels, num_channels,
            kernel_size=factor,
            stride=factor,
            groups=num_channels,
            bias=False,
        )
        # Initialize as averaging (1/factor)
        with torch.no_grad():
            self.conv.weight.fill_(1.0 / factor)

    def forward(self, x):
        # x: (B, W, C) -> (B, C, W) -> conv -> (B, C, W/factor) -> (B, W/factor, C)
        return self.conv(x.transpose(1, 2)).transpose(1, 2)


# ── Variants of our top PAA-using models ─────────────────────────────────


from .micro_tf_paa import MicroTFPAA  # noqa: E402
from .microbi_paa_pre import MicroBiPAAPre  # noqa: E402
from .tinier_tf_paa import TinierTransformerPAA  # noqa: E402


@register_model("microbi_lpaa_pre")
class MicroBiLPAAPre(MicroBiPAAPre):
    """microbi_paa_pre with learned PAA at the input."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        super().__init__(num_channels, window_size, num_classes, **kwargs)
        self.learned_paa = LearnedPAA(num_channels, factor=self.paa_factor)

    def forward(self, x):
        x = self.learned_paa(x)  # learned downsample replaces fixed paa()
        # Now run rest of MicroBi forward using already-PAA'd input
        # Need to bypass parent's paa() — set paa_factor to 1 effectively.
        # Easiest: replicate parent's body without paa.
        import torch.nn.functional as F
        x = x.transpose(1, 2)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = x.transpose(1, 2)
        h, _ = self.lstm(x)
        h = h[:, -1, :]
        return self.fc(self.dropout(h))


@register_model("tinier_tf_lpaa")
class TinierTransformerLPAA(nn.Module):
    """tinier_tf_paa with learned PAA at the input."""

    def __init__(self, num_channels, window_size, num_classes, paa_factor=2, **kwargs):
        super().__init__()
        if window_size % paa_factor != 0:
            raise ValueError("window_size must be divisible by paa_factor")
        self.paa_factor = paa_factor
        self.learned_paa = LearnedPAA(num_channels, factor=paa_factor)
        # Inner model expects input of length window_size // paa_factor
        from .tinier_tf import TinierTransformer
        self.model = TinierTransformer(
            num_channels=num_channels,
            window_size=window_size // paa_factor,
            num_classes=num_classes,
            **kwargs,
        )

    def forward(self, x):
        x = self.learned_paa(x)
        return self.model(x)


@register_model("tinier_tf_lpaa_fat32")
class TinierTransformerLPAAFat32(TinierTransformerLPAA):
    """tinier_tf_paa_fat32 with learned PAA."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        kwargs.setdefault("dim", 32)
        kwargs.setdefault("depth", 1)
        kwargs.setdefault("heads", 2)
        kwargs.setdefault("mlp_ratio", 2.0)
        super().__init__(num_channels, window_size, num_classes, **kwargs)


@register_model("micro_tf_lpaa")
class MicroTFLPAA(nn.Module):
    """micro_tf_paa with learned PAA at the input."""

    def __init__(self, num_channels, window_size, num_classes, paa_factor=2, **kwargs):
        super().__init__()
        if window_size % paa_factor != 0:
            raise ValueError("window_size must be divisible by paa_factor")
        self.paa_factor = paa_factor
        self.learned_paa = LearnedPAA(num_channels, factor=paa_factor)
        # MicroTFPAA itself does internal paa, but we want to bypass it.
        # Re-implement the conv+TF body without internal PAA:
        import torch.nn as nn_mod
        import torch.nn.functional as F
        from .tiny_tf import _TFBlock
        conv_filters = kwargs.get("conv_filters", 16)
        kernel_size = kwargs.get("kernel_size", 5)
        dim = kwargs.get("dim", 20)
        depth = kwargs.get("depth", 2)
        heads = kwargs.get("heads", 2)
        mlp_ratio = kwargs.get("mlp_ratio", 2.0)
        dropout = kwargs.get("dropout", 0.1)

        pad = kernel_size // 2
        self.conv1 = nn_mod.Conv1d(num_channels, conv_filters, kernel_size, padding=pad)
        self.bn1 = nn_mod.BatchNorm1d(conv_filters)
        self.pool1 = nn_mod.MaxPool1d(2)
        self.conv2 = nn_mod.Conv1d(conv_filters, conv_filters, kernel_size, padding=pad)
        self.bn2 = nn_mod.BatchNorm1d(conv_filters)
        self.pool2 = nn_mod.MaxPool1d(2)

        seq_len = (window_size // paa_factor) // 4
        self.proj = nn_mod.Linear(conv_filters, dim, bias=False)
        self.pos = nn_mod.Parameter(torch.zeros(1, seq_len, dim))
        nn_mod.init.trunc_normal_(self.pos, std=0.02)

        self.tf_blocks = nn_mod.ModuleList([
            _TFBlock(dim, heads, mlp_ratio, dropout) for _ in range(depth)
        ])
        self.norm = nn_mod.LayerNorm(dim)
        self.attention = nn_mod.Linear(dim, 1, bias=False)
        self.fc = nn_mod.Linear(dim, num_classes)

    def forward(self, x):
        import torch.nn.functional as F
        x = self.learned_paa(x)
        x = x.transpose(1, 2)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = x.transpose(1, 2)
        x = self.proj(x) + self.pos
        for block in self.tf_blocks:
            x = block(x)
        x = self.norm(x)
        a = torch.softmax(self.attention(x), dim=1)
        context = (a * x).sum(dim=1)
        return self.fc(context)
