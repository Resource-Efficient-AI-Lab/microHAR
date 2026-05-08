"""HARMamba — bidirectional Mamba for HAR.

Paper: Li et al., "HARMamba: Efficient Wearable Sensor HAR Based on
       Bidirectional Mamba", arXiv:2403.20183, 2024.

Architecture (ViT-style with Mamba):
  Input (B, W, C)
  Patch embed (multivariate): split window into patches of size P, project
    each (P*C) → d_model
  Prepend learnable CLS token
  Add learnable positional embeddings
  Stack N x bidirectional Mamba blocks (forward + reversed) with residual
  LayerNorm
  CLS token → FC → num_classes

Reuses MambaBlock from micro_mamba.py (pure-PyTorch, no CUDA scan kernels).

Paper-reported on UCI HAR: 0.9701 W-F1
"""

import torch
import torch.nn as nn

from .registry import register_model
from .micro_mamba import MambaBlock


class BiMambaBlock(nn.Module):
    """Pre-LN bidirectional Mamba: forward + reversed, residual add."""

    def __init__(self, d_model: int, d_state: int = 8, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fwd = MambaBlock(d_model, d_state, d_conv, expand)
        self.bwd = MambaBlock(d_model, d_state, d_conv, expand)

    def forward(self, x):
        # x: (B, T, d_model)
        h = self.norm(x)
        h_fwd = self.fwd(h)
        h_bwd = torch.flip(self.bwd(torch.flip(h, dims=[1])), dims=[1])
        return x + h_fwd + h_bwd  # additive bidirectional + residual


@register_model("harmamba")
class HARMamba(nn.Module):
    """Bidirectional Mamba HAR classifier."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        patch_size: int = 8,
        d_model: int = 32,
        d_state: int = 8,
        d_conv: int = 4,
        expand: int = 2,
        depth: int = 2,
        **kwargs,
    ):
        super().__init__()
        if window_size % patch_size != 0:
            raise ValueError(f"window_size ({window_size}) must be divisible by patch_size ({patch_size})")

        num_patches = window_size // patch_size
        patch_dim = patch_size * num_channels

        # Patch embedding: each patch (P timesteps × C channels) → d_model
        self.patch_embed = nn.Linear(patch_dim, d_model)

        # Learnable CLS token + positional embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Stack of bidirectional Mamba blocks
        self.layers = nn.ModuleList([
            BiMambaBlock(d_model, d_state, d_conv, expand) for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, num_classes)

        self.patch_size = patch_size

    def forward(self, x):
        # x: (B, W, C)
        B, W, C = x.shape

        # Reshape into patches: (B, W, C) → (B, num_patches, P*C)
        x = x.reshape(B, W // self.patch_size, self.patch_size * C)
        x = self.patch_embed(x)  # (B, num_patches, d_model)

        # Prepend CLS token + add pos embed
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)  # (B, num_patches + 1, d_model)
        x = x + self.pos_embed

        # Bidirectional Mamba stack
        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)

        # Classify from CLS token
        return self.fc(x[:, 0])
