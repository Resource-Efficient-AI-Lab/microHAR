"""MLP-HAR — Zhou et al., ISWC 2024.

"Boosting Performance and Efficiency of HAR Models on Edge Devices
 with Purely Fully Connected Layers"
https://doi.org/10.1145/3675095.3676624

Architecture:
  Data Embedding (time + FFT, dual FC branches) → N x Mixer blocks → Prediction

Each mixer block:
  Temporal Mixing: operates on the (2d*T) dim per channel
  Modality Mixing: operates on the (2d*C) dim per timestep

For UCI HAR (window=128, C=9): default T=8, tau=16, f=16, d=6, N=2.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


class TemporalMixingBlock(nn.Module):
    """Mix features across temporal intervals per sensor channel.

    Input  : (B, 2d, T, C)
    Output : (B, 2d, T, C)
    """

    def __init__(self, d: int, T: int, C: int, sigma: int = 2):
        super().__init__()
        self.d, self.T, self.C = d, T, C
        feat_dim = 2 * d * T
        hidden_dim = max(1, feat_dim // sigma)
        self.norm1 = nn.LayerNorm(feat_dim)
        self.fc1 = nn.Linear(feat_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, feat_dim)
        self.norm2 = nn.LayerNorm(feat_dim)

    def forward(self, x):
        B = x.shape[0]
        # (B, 2d, T, C) → (B, C, 2d*T)
        y = x.permute(0, 3, 1, 2).reshape(B, self.C, 2 * self.d * self.T)
        identity = y

        y = self.norm1(y)
        y = F.relu(self.fc1(y))
        y = self.fc2(y)

        y = y + identity
        y = self.norm2(y)

        # (B, C, 2d*T) → (B, 2d, T, C)
        y = y.reshape(B, self.C, 2 * self.d, self.T).permute(0, 2, 3, 1)
        return y


class ModalityMixingBlock(nn.Module):
    """Mix features across sensor channels at each timestep.

    Input  : (B, 2d, T, C)
    Output : (B, 2d, T, C)
    """

    def __init__(self, d: int, T: int, C: int, sigma: int = 2):
        super().__init__()
        self.d, self.T, self.C = d, T, C
        feat_dim = 2 * d * C
        hidden_dim = max(1, feat_dim // sigma)
        self.fc1 = nn.Linear(feat_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, feat_dim)

    def forward(self, x):
        B = x.shape[0]
        # (B, 2d, T, C) → (B, T, 2d*C)
        y = x.permute(0, 2, 1, 3).reshape(B, self.T, 2 * self.d * self.C)
        identity = y

        y = F.relu(self.fc1(y))
        y = self.fc2(y)

        y = y + identity

        # (B, T, 2d*C) → (B, 2d, T, C)
        y = y.reshape(B, self.T, 2 * self.d, self.C).permute(0, 2, 1, 3)
        return y


class MixerBlock(nn.Module):
    """One mixer block = temporal mixing + modality mixing."""

    def __init__(self, d: int, T: int, C: int, sigma: int = 2):
        super().__init__()
        self.temporal = TemporalMixingBlock(d, T, C, sigma)
        self.modality = ModalityMixingBlock(d, T, C, sigma)

    def forward(self, x):
        x = self.temporal(x)
        x = self.modality(x)
        return x


@register_model("mlp_har")
class MLPHAR(nn.Module):
    """MLP-HAR model — purely FC layers for HAR.

    Input  : (B, W, C)
    Output : (B, num_classes)
    """

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        T: int = 8,
        tau: int = None,
        f: int = None,
        d: int = 6,
        N: int = 2,
        sigma: int = 2,
        **kwargs,
    ):
        super().__init__()

        if tau is None:
            tau = window_size // T
        # rfft of length tau produces (tau//2 + 1) complex bins
        max_f = tau // 2 + 1
        if f is None:
            f = max_f
        if f > max_f:
            raise ValueError(f"f ({f}) must be <= tau//2 + 1 ({max_f})")

        if T * tau != window_size:
            raise ValueError(
                f"T*tau ({T}*{tau}={T*tau}) must equal window_size ({window_size})"
            )

        self.T, self.tau, self.f = T, tau, f
        self.d = d
        self.C = num_channels

        # ── Data Embedding Module ──────────────────────────────────────────
        # Time branch: FC(tau → d)
        self.fc_time = nn.Linear(tau, d)
        self.norm_time = nn.LayerNorm(d)
        # Frequency branch: FC(2f → d)
        self.fc_freq = nn.Linear(2 * f, d)
        self.norm_freq = nn.LayerNorm(d)
        # Fusion FC
        self.fc_fuse = nn.Linear(2 * d, 2 * d)
        self.norm_fuse = nn.LayerNorm(2 * d)

        # ── Mixer Module (N blocks) ────────────────────────────────────────
        self.mixer_blocks = nn.ModuleList([
            MixerBlock(d, T, num_channels, sigma) for _ in range(N)
        ])

        # ── Prediction Module (2 FC layers) ────────────────────────────────
        # First FC: per-channel reduction (2d*T) → 2d
        self.pred_fc1 = nn.Linear(2 * d * T, 2 * d)
        # Second FC: across channels (2d*C) → num_classes
        self.pred_fc2 = nn.Linear(2 * d * num_channels, num_classes)

    def forward(self, x):
        # x: (B, W, C)
        B, W, C = x.shape

        # Split into T intervals of length tau: (B, W, C) → (B, tau, T, C)
        x = x.reshape(B, self.T, self.tau, C).permute(0, 2, 1, 3)

        # ── Time branch ────────────────────────────────────────────────────
        # FC(tau → d) on the tau dim → (B, d, T, C)
        x_t = x.permute(0, 2, 3, 1)  # (B, T, C, tau)
        x_t = F.relu(self.norm_time(self.fc_time(x_t)))  # (B, T, C, d)
        x_t = x_t.permute(0, 3, 1, 2)  # (B, d, T, C)

        # ── Frequency branch ───────────────────────────────────────────────
        # FFT on tau dim: (B, tau, T, C) → (B, f+1, T, C) complex → (B, 2f, T, C)
        freq = torch.fft.rfft(x, dim=1)
        freq = freq[:, :self.f, :, :]  # first f bins
        freq = torch.cat([freq.abs(), freq.angle()], dim=1)  # (B, 2f, T, C)

        x_f = freq.permute(0, 2, 3, 1)  # (B, T, C, 2f)
        x_f = F.relu(self.norm_freq(self.fc_freq(x_f)))  # (B, T, C, d)
        x_f = x_f.permute(0, 3, 1, 2)  # (B, d, T, C)

        # ── Concat and fuse ────────────────────────────────────────────────
        x = torch.cat([x_t, x_f], dim=1)  # (B, 2d, T, C)
        x_fuse = x.permute(0, 2, 3, 1)  # (B, T, C, 2d)
        x_fuse = F.relu(self.norm_fuse(self.fc_fuse(x_fuse)))
        x = x_fuse.permute(0, 3, 1, 2)  # (B, 2d, T, C)

        # ── Mixer blocks ───────────────────────────────────────────────────
        for block in self.mixer_blocks:
            x = block(x)

        # ── Prediction ─────────────────────────────────────────────────────
        # Per-channel: (B, 2d, T, C) → (B, C, 2d*T)
        x = x.permute(0, 3, 1, 2).reshape(B, C, 2 * self.d * self.T)
        x = F.relu(self.pred_fc1(x))  # (B, C, 2d)
        x = x.reshape(B, -1)  # (B, 2d*C)
        return self.pred_fc2(x)
