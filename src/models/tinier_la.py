"""TinierHAR recipe + softmax layer attention.

Ablation: does layer attention add value on top of an already-strong recipe?

Identical to TinierHAR but collects outputs from block2 + every non-pool
residual block (all share shape (B, 2F, W/4, C)) and combines them with
softmax-weighted sum before feeding the GRU. Adds only a handful of params.
"""

import torch
import torch.nn as nn

from .registry import register_model
from .tinierhar import ConvBlock


@register_model("tinier_la")
class TinierHAR_LA(nn.Module):
    """TinierHAR with softmax layer attention over matching-size conv outputs."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        nb_filters: int = 4,
        nb_conv_blocks: int = 4,     # extra non-pool blocks after 2 pool blocks
        nb_units_gru: int = 16,
        kernel_size: int = 5,
        drop_prob: float = 0.3,
        **kwargs,
    ):
        super().__init__()
        F = nb_filters

        # 2 pool blocks
        self.block1 = ConvBlock(1, F, kernel_size, use_maxpool=True)
        self.block2 = ConvBlock(F, 2 * F, kernel_size, use_maxpool=True)

        # N non-pool residual blocks
        self.extra_blocks = nn.ModuleList([
            ConvBlock(2 * F, 2 * F, kernel_size, use_maxpool=False)
            for _ in range(nb_conv_blocks)
        ])

        # Layer attention over block2 + all extra outputs (all (B, 2F, W/4, C))
        self.layer_weights = nn.Parameter(torch.zeros(1 + nb_conv_blocks))

        # GRU + attention + classifier (same as TinierHAR)
        gru_in = 2 * F * num_channels
        self.dropout = nn.Dropout(drop_prob)
        self.gru = nn.GRU(
            gru_in, nb_units_gru,
            num_layers=1, bidirectional=True, batch_first=True,
        )
        self.attention = nn.Linear(2 * nb_units_gru, 1)
        self.classifier = nn.Linear(2 * nb_units_gru, num_classes)

    def forward(self, x):
        # (B, W, C) → (B, 1, W, C)
        x = x.unsqueeze(1)

        x = self.block1(x)  # (B, F, W/2, C)
        x = self.block2(x)  # (B, 2F, W/4, C)

        outputs = [x]
        for block in self.extra_blocks:
            x = block(x)
            outputs.append(x)

        # Layer attention over all matching-size outputs
        w = torch.softmax(self.layer_weights, dim=0)
        fused = sum(wi * o for wi, o in zip(w, outputs))

        # Reshape for GRU: (B, 2F, T, C) → (B, T, 2F*C)
        B, Ch, T, Cin = fused.shape
        h = fused.permute(0, 2, 1, 3).reshape(B, T, Ch * Cin)

        h = self.dropout(h)
        h, _ = self.gru(h)

        a = torch.softmax(self.attention(h), dim=1)
        context = (a * h).sum(dim=1)
        return self.classifier(context)
