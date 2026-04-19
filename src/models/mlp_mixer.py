"""MLP-Mixer for HAR — implementation of Ojiako & Farrahi, 2023.

Paper: "MLPs Are All You Need for Human Activity Recognition", Applied Sciences 13(20), 2023.
Reference: https://github.com/KMC07/MLPMixerHAR

Architecture:
  Patch embedding (strided Conv2d) → N x Mixer blocks
  Each Mixer block:
    - Token-mixing MLP (mixes across patches, shared across channels)
    - Channel-mixing MLP (mixes across channels, shared across patches)
    Both with LayerNorm + residual connection, GELU activation.
  → LayerNorm → Global Avg Pool over patches → Linear classifier

For UCI HAR (window=128, C=9): default patch = (8, 9) → 16 patches.
"""

import torch
import torch.nn as nn

from .registry import register_model


class MlpBlock(nn.Module):
    """Two-layer MLP with GELU (the building block for both token and channel mixing)."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x):
        return self.net(x)


class MixerBlock(nn.Module):
    """One Mixer layer: token-mixing MLP + channel-mixing MLP, each with LayerNorm + residual."""

    def __init__(self, num_tokens: int, token_dim: int, channels: int, channel_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.token_mlp = MlpBlock(num_tokens, token_dim)
        self.norm2 = nn.LayerNorm(channels)
        self.channel_mlp = MlpBlock(channels, channel_dim)

    def forward(self, x):
        # x: (B, num_tokens, channels)

        # Token-mixing: transpose, mix across tokens, transpose back
        y = self.norm1(x).transpose(1, 2)  # (B, channels, num_tokens)
        y = self.token_mlp(y).transpose(1, 2)
        x = x + y

        # Channel-mixing: mix across channels per-token
        y = self.norm2(x)
        y = self.channel_mlp(y)
        x = x + y
        return x


@register_model("mlp_mixer")
class MLPMixerHAR(nn.Module):
    """MLP-Mixer for sensor HAR.

    Input  : (B, W, C) — batch, window length, sensor channels.
    Output : (B, num_classes)
    """

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        patch_size_t: int = 8,
        patch_size_c: int = None,
        embed_dim: int = 128,
        num_layers: int = 6,
        token_dim: int = 64,
        channel_dim: int = 256,
        **kwargs,
    ):
        super().__init__()

        if patch_size_c is None:
            patch_size_c = num_channels  # default: patch spans all channels

        if window_size % patch_size_t != 0:
            raise ValueError(
                f"window_size ({window_size}) must be divisible by patch_size_t ({patch_size_t})"
            )
        if num_channels % patch_size_c != 0:
            raise ValueError(
                f"num_channels ({num_channels}) must be divisible by patch_size_c ({patch_size_c})"
            )

        num_patches = (window_size // patch_size_t) * (num_channels // patch_size_c)

        # Patch embedding via strided Conv2d on (B, 1, W, C)
        self.patch_embed = nn.Conv2d(
            in_channels=1,
            out_channels=embed_dim,
            kernel_size=(patch_size_t, patch_size_c),
            stride=(patch_size_t, patch_size_c),
        )

        # Stack of Mixer blocks
        self.mixer_blocks = nn.ModuleList([
            MixerBlock(num_patches, token_dim, embed_dim, channel_dim)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        # (B, W, C) → (B, 1, W, C)
        x = x.unsqueeze(1)

        # Patch embedding: (B, 1, W, C) → (B, embed_dim, W/P_t, C/P_c)
        x = self.patch_embed(x)

        # Flatten spatial dims: → (B, num_patches, embed_dim)
        x = x.flatten(2).transpose(1, 2)

        for block in self.mixer_blocks:
            x = block(x)

        x = self.norm(x)

        # Global average pool over patches
        x = x.mean(dim=1)

        return self.head(x)
