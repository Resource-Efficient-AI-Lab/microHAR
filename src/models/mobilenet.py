"""MobileNet (1D) — depthwise separable CNN for HAR.

Adapted from:
  A. Howard et al., "MobileNets: Efficient CNNs for Mobile Vision Applications",
  arXiv:1704.04861, 2017.

Original is 2D for 224x224 images; we adapt to 1D time-series with Conv1d
along the temporal axis (sensor channels are treated as input channels).

Architecture (Table 1 from paper, with alpha width multiplier):
  Initial Conv1d(C → 32α, k=3, s=2)
  13 depthwise-separable blocks with stride/channel schedule:
    [(32α,1), (64α,2), (128α,1), (128α,2), (256α,1), (256α,1),
     (512α,2), (512α,1)×5, (1024α,2), (1024α,1)]
  Global Avg Pool → Linear(1024α → num_classes)

Each DS block:
  Depthwise Conv1d(k=3, s, groups=in_ch) → BN → ReLU
  Pointwise Conv1d(in_ch → out_ch, k=1)  → BN → ReLU

For UCI HAR (W=128): 5 stride-2 downsamplings give 128 → 4 timesteps.
"""

import torch
import torch.nn as nn

from .registry import register_model


class DepthwiseSeparableConv(nn.Module):
    """Depthwise Conv1d + Pointwise Conv1d, each followed by BN + ReLU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        # Depthwise: one filter per input channel (groups=in_ch)
        self.depthwise = nn.Conv1d(
            in_ch, in_ch, kernel_size=3, stride=stride, padding=1,
            groups=in_ch, bias=False,
        )
        self.bn1 = nn.BatchNorm1d(in_ch)
        # Pointwise: 1x1 conv to mix channels
        self.pointwise = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.depthwise(x)))
        x = self.relu(self.bn2(self.pointwise(x)))
        return x


# Block config: (out_channels, stride) for each of the 13 DS blocks
# Matches Table 1 of the MobileNet paper.
_BLOCK_CONFIG = [
    (64, 1),
    (128, 2),
    (128, 1),
    (256, 2),
    (256, 1),
    (512, 2),
    (512, 1), (512, 1), (512, 1), (512, 1), (512, 1),
    (1024, 2),
    (1024, 1),
]


@register_model("mobilenet")
class MobileNet1D(nn.Module):
    """1D MobileNet for HAR.

    Input  : (B, W, C)
    Output : (B, num_classes)

    Parameters
    ----------
    alpha : width multiplier (uniformly scales every layer's channel count).
        Typical values: 1.0, 0.75, 0.5, 0.25.  Default 0.25 for HAR.
    """

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        alpha: float = 0.25,
        **kwargs,
    ):
        super().__init__()

        def c(ch):
            # Scale channel count by alpha, keep at least 8
            return max(8, int(ch * alpha))

        # Initial standard conv: C → 32α, k=3, s=2
        first_out = c(32)
        self.stem = nn.Sequential(
            nn.Conv1d(num_channels, first_out, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(first_out),
            nn.ReLU(inplace=True),
        )

        # 13 depthwise separable blocks
        blocks = []
        in_ch = first_out
        for out_ch, stride in _BLOCK_CONFIG:
            out_scaled = c(out_ch)
            blocks.append(DepthwiseSeparableConv(in_ch, out_scaled, stride=stride))
            in_ch = out_scaled
        self.blocks = nn.Sequential(*blocks)

        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x):
        # (B, W, C) → (B, C, W) for Conv1d
        x = x.transpose(1, 2)
        x = self.stem(x)
        x = self.blocks(x)
        x = self.global_pool(x).squeeze(-1)  # (B, C')
        return self.fc(x)
