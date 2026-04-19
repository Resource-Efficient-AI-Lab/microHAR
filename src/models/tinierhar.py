"""TinierHAR — ported from zhaxidele/TinierHAR.

Paper: Bian et al., "TinierHAR: Towards Ultra-Lightweight Deep Learning Models
       for Efficient Human Activity Recognition on Edge Devices",
       arXiv:2507.07949, 2025.
Reference: https://github.com/zhaxidele/TinierHAR

Architecture:
  2x ConvBlock (maxpool, depthwise-sep + residual)
  M x ConvBlock (no maxpool)
  Reshape → Dropout → BiGRU → Bahdanau attention → FC

Input:  (B, W, C) — our harness convention
Output: (B, num_classes)
"""

import torch
import torch.nn as nn

from .registry import register_model


class DepthwiseSeparableConv(nn.Module):
    """Depthwise Conv2d (kernel along time only) + Pointwise Conv2d."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        pad_t = (dilation * (kernel_size - 1) + 1) // 2
        self.depthwise = nn.Conv2d(
            in_ch, in_ch,
            kernel_size=(kernel_size, 1),
            padding=(pad_t, 0),
            dilation=(dilation, 1),
            groups=in_ch,
        )
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=(1, 1))

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class ConvBlock(nn.Module):
    """DS-conv + BN + ReLU [+ MaxPool], with residual."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, use_maxpool: bool = False):
        super().__init__()
        self.conv = DepthwiseSeparableConv(in_ch, out_ch, kernel_size)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.use_maxpool = use_maxpool
        self.pool = nn.MaxPool2d((2, 1)) if use_maxpool else None

        # Shortcut — align channels and apply maxpool if main path does
        shortcut_layers = []
        if in_ch != out_ch:
            shortcut_layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=(1, 1)))
            shortcut_layers.append(nn.BatchNorm2d(out_ch))
        if use_maxpool:
            shortcut_layers.append(nn.MaxPool2d((2, 1)))
        self.shortcut = nn.Sequential(*shortcut_layers) if shortcut_layers else nn.Identity()

    def forward(self, x):
        main = self.relu(self.bn(self.conv(x)))
        if self.pool is not None:
            main = self.pool(main)
        # No activation after the add (matches reference)
        return main + self.shortcut(x)


@register_model("tinierhar")
class TinierHAR(nn.Module):
    """Ultra-lightweight HAR model."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        nb_filters: int = 4,
        nb_conv_blocks: int = 4,     # extra blocks beyond the initial 2 maxpool blocks
        nb_units_gru: int = 16,
        kernel_size: int = 5,
        drop_prob: float = 0.3,
        **kwargs,
    ):
        super().__init__()
        F = nb_filters

        # Conv stack: 2 maxpool blocks + M extra non-maxpool blocks
        blocks = [
            ConvBlock(1, F, kernel_size, use_maxpool=True),
            ConvBlock(F, 2 * F, kernel_size, use_maxpool=True),
        ]
        for _ in range(nb_conv_blocks):
            blocks.append(ConvBlock(2 * F, 2 * F, kernel_size, use_maxpool=False))
        self.conv_blocks = nn.Sequential(*blocks)

        gru_in = 2 * F * num_channels  # feature_ch * sensor_ch after reshape
        self.dropout = nn.Dropout(drop_prob)
        self.gru = nn.GRU(
            gru_in, nb_units_gru,
            num_layers=1, bidirectional=True, batch_first=True,
        )

        # Bahdanau-style scalar attention over time
        self.attention = nn.Linear(2 * nb_units_gru, 1)
        self.classifier = nn.Linear(2 * nb_units_gru, num_classes)

    def forward(self, x):
        # (B, W, C) → (B, 1, W, C)
        x = x.unsqueeze(1)

        # Conv stack: (B, 1, W, C) → (B, 2F, W/4, C)
        x = self.conv_blocks(x)

        # Reshape for GRU: (B, 2F, T, C) → (B, T, 2F*C)
        B, Ch, T, Cin = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, Ch * Cin)

        x = self.dropout(x)
        x, _ = self.gru(x)  # (B, T, 2N)

        # Temporal attention
        w = torch.softmax(self.attention(x), dim=1)  # (B, T, 1)
        x = (w * x).sum(dim=1)  # (B, 2N)

        return self.classifier(x)
