"""MicroBi conv front + LRU (Linear Recurrent Unit) block.

LRU from Orvieto et al., "Resurrecting Recurrent Neural Networks for Long
Sequences," ICLR 2023 (arXiv:2303.06349).

Core recurrence (per-channel, complex diagonal state):
  h_t = Lambda * h_{t-1} + B @ x_t
  y_t = Re[C @ h_t] + D * x_t

Lambda is a complex diagonal matrix parameterized as:
  lambda_j = exp(-exp(nu_j) + i * exp(theta_j))
This guarantees |lambda| < 1 (stable) via positive nu.

For L=32, we run a simple sequential scan (no CUDA/associative scan needed).
The LRU is LTI, so it could be precompiled to a causal Conv1D for mobile.

Architecture mirrors micro_tf_fat exactly, but with LRU instead of MHSA:
  MicroBi 1D conv front → project to dim → LRU block + FFN → attention pool → FC
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


class LRU(nn.Module):
    """Linear Recurrent Unit with complex diagonal state.

    Params: 4*D*S + 2*S + D  (D=input/output dim, S=hidden state dim)
    """

    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        r_min: float = 0.0,
        r_max: float = 1.0,
        max_phase: float = 6.283,  # ≈ 2 pi
    ):
        super().__init__()
        self.d_model = d_model
        self.d_hidden = d_hidden

        # Initialize eigenvalue magnitudes uniformly in [r_min, r_max]
        # via reparameterization: |lambda| = exp(-exp(nu_log))
        u1 = torch.rand(d_hidden)
        u2 = torch.rand(d_hidden)
        # r = sqrt(u1 * (r_max^2 - r_min^2) + r_min^2); |lambda| = r
        # nu = -log(r) = -0.5 * log(u1 * (r_max^2 - r_min^2) + r_min^2)
        r2 = u1 * (r_max ** 2 - r_min ** 2) + r_min ** 2
        self.nu_log = nn.Parameter(torch.log(-0.5 * torch.log(r2.clamp(min=1e-8))))

        # Phase angle uniform in [0, max_phase]
        theta = max_phase * u2
        self.theta_log = nn.Parameter(torch.log(theta.clamp(min=1e-8)))

        # B: (d_hidden, d_model) real + imag
        scale_B = 1.0 / math.sqrt(2 * d_model)
        self.B_re = nn.Parameter(torch.randn(d_hidden, d_model) * scale_B)
        self.B_im = nn.Parameter(torch.randn(d_hidden, d_model) * scale_B)

        # C: (d_model, d_hidden) real + imag
        scale_C = 1.0 / math.sqrt(d_hidden)
        self.C_re = nn.Parameter(torch.randn(d_model, d_hidden) * scale_C)
        self.C_im = nn.Parameter(torch.randn(d_model, d_hidden) * scale_C)

        # D skip (diagonal, per-channel gain)
        self.D = nn.Parameter(torch.randn(d_model))

    def forward(self, x):
        # x: (B, L, d_model)
        B, L, _ = x.shape

        # Compute current Lambda
        nu = torch.exp(self.nu_log)           # (S,) positive
        theta = torch.exp(self.theta_log)     # (S,) positive
        lam_mag = torch.exp(-nu)              # |lambda| in (0, 1)
        lam_re = lam_mag * torch.cos(theta)
        lam_im = lam_mag * torch.sin(theta)

        # Normalization: gamma = sqrt(1 - |lambda|^2)
        gamma = torch.sqrt((1.0 - lam_mag ** 2).clamp(min=1e-6))  # (S,)

        # Project input to hidden state (scale B by gamma)
        # Bx: (B, L, S) complex
        B_re_g = self.B_re * gamma.unsqueeze(1)  # (S, D)
        B_im_g = self.B_im * gamma.unsqueeze(1)
        Bx_re = F.linear(x, B_re_g)  # (B, L, S)
        Bx_im = F.linear(x, B_im_g)

        # Sequential scan
        h_re = torch.zeros(B, self.d_hidden, device=x.device, dtype=x.dtype)
        h_im = torch.zeros_like(h_re)

        outputs = []
        for t in range(L):
            # h = lambda * h + Bx  (complex multiplication, element-wise)
            new_re = lam_re * h_re - lam_im * h_im + Bx_re[:, t]
            new_im = lam_re * h_im + lam_im * h_re + Bx_im[:, t]
            h_re, h_im = new_re, new_im
            # y = Re[C @ h] = C_re @ h_re - C_im @ h_im
            y_t = F.linear(h_re, self.C_re) - F.linear(h_im, self.C_im)
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)  # (B, L, d_model)

        # Diagonal skip D * x
        y = y + self.D * x
        return y


class LRUBlock(nn.Module):
    """Pre-LN LRU + FFN block (drop-in for Transformer encoder layer)."""

    def __init__(self, dim: int, d_hidden: int, mlp_ratio: float = 2.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.lru = LRU(dim, d_hidden)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.drop1(self.lru(self.norm1(x)))
        x = x + self.mlp(self.norm2(x))
        return x


@register_model("micro_lru")
class MicroLRU(nn.Module):
    """MicroBi conv front + single LRU block + attention pool + FC.

    Direct drop-in replacement for micro_tf_fat: same conv front, same dim,
    same FFN, but LRU instead of multi-head attention.
    """

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        kernel_size: int = 5,
        dim: int = 64,
        depth: int = 1,
        d_hidden: int = 16,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        pad = kernel_size // 2

        # MicroBi-style 1D conv front
        self.conv1 = nn.Conv1d(num_channels, conv_filters, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(conv_filters)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(conv_filters, conv_filters, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(conv_filters)
        self.pool2 = nn.MaxPool1d(2)

        # Project to dim (LRU doesn't need positional embedding — recurrence is positional)
        self.proj = nn.Linear(conv_filters, dim, bias=False)

        self.lru_blocks = nn.ModuleList([
            LRUBlock(dim, d_hidden, mlp_ratio, dropout) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

        # Bahdanau attention pool
        self.attention = nn.Linear(dim, 1, bias=False)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        # (B, W, C) → (B, C, W)
        x = x.transpose(1, 2)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))

        # (B, 16, T) → (B, T, 16)
        x = x.transpose(1, 2)
        x = self.proj(x)

        for block in self.lru_blocks:
            x = block(x)
        x = self.norm(x)

        a = torch.softmax(self.attention(x), dim=1)
        context = (a * x).sum(dim=1)
        return self.fc(context)
