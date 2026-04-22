"""tiny_tf_res with TinierHAR-matching conv depth.

Same as tiny_tf_res (DS-conv + residuals + layer attention + Transformer)
but with 4 non-pool residual blocks instead of 2. Matches TinierHAR's 6-block
conv stack. Tests whether extra conv depth closes the accuracy gap.
"""

import torch
import torch.nn as nn

from .registry import register_model
from .tiny_tf import _TFBlock
from .tiny_tf_res import ResBlock


@register_model("tiny_tf_deep")
class TinyTransformerDeep(nn.Module):
    """Deep residual DS-conv stack + layer attention + tiny Transformer."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        num_extra_blocks: int = 4,  # non-pool residual blocks after the 2 pool blocks
        dim: int = 20,
        depth: int = 2,
        heads: int = 2,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()

        # 2 pool blocks
        self.stem = ResBlock(num_channels, conv_filters, 5, use_maxpool=True)
        self.block2 = ResBlock(conv_filters, conv_filters, 5, use_maxpool=True)

        # N non-pool residual blocks
        self.extra_blocks = nn.ModuleList([
            ResBlock(conv_filters, conv_filters, 5, use_maxpool=False)
            for _ in range(num_extra_blocks)
        ])

        # Layer attention over block2 + all extra block outputs (all (B, 16, W/4))
        self.layer_weights = nn.Parameter(torch.zeros(1 + num_extra_blocks))

        # Project + pos
        seq_len = window_size // 4
        self.proj = nn.Linear(conv_filters, dim, bias=False)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

        # Transformer
        self.blocks = nn.ModuleList([
            _TFBlock(dim, heads, mlp_ratio, dropout) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

        # Bahdanau attention pool
        self.attention = nn.Linear(dim, 1, bias=False)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        x = x.transpose(1, 2)

        x = self.stem(x)           # (B, 16, W/2)
        x = self.block2(x)         # (B, 16, W/4)

        outputs = [x]
        for block in self.extra_blocks:
            x = block(x)
            outputs.append(x)

        # Layer attention over all matching-size outputs
        w = torch.softmax(self.layer_weights, dim=0)
        fused = sum(wi * o for wi, o in zip(w, outputs))

        # Transformer
        z = fused.transpose(1, 2)
        z = self.proj(z) + self.pos
        for block in self.blocks:
            z = block(z)
        z = self.norm(z)

        # Bahdanau attention pool
        a = torch.softmax(self.attention(z), dim=1)
        context = (a * z).sum(dim=1)
        return self.fc(context)
