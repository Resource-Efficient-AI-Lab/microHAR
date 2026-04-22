"""MicroBi conv front + Mamba block.

Minimal Mamba implementation (selective SSM) in pure PyTorch, no CUDA
kernels. Adapted from johnma2006/mamba-minimal.

Key difference from LRU: selective SSM makes Δ, B, C input-dependent,
so the model adapts its recurrence dynamics per-token. Breaks LTI
(can't be precompiled to a Conv1D kernel) — but typically gets more
accuracy at the same param count.

At L=32, the sequential scan is ~32 Python iterations — same GPU
slowness as LRU, but the mobile CPU story is still good (sequential
CPUs don't care about parallel scan).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


class MambaBlock(nn.Module):
    """One selective-SSM block (Mamba core).

    Input:  (B, L, d_model)
    Output: (B, L, d_model)
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = expand * d_model
        self.dt_rank = dt_rank if dt_rank is not None else max(1, d_model // 16)

        # In projection (gives x and res gate)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)

        # Depthwise causal conv
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,  # causal
            groups=self.d_inner,
            bias=True,
        )

        # x_proj: produces delta, B, C
        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + 2 * d_state, bias=False,
        )
        # dt_proj: expand dt_rank → d_inner
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # A in log space (negative real eigenvalues)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))

        # D skip
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        # x: (B, L, d_model)
        B, L, _ = x.shape

        # In projection → (B, L, 2*d_inner), split into x and gate
        x_and_res = self.in_proj(x)
        x_in, res = x_and_res.chunk(2, dim=-1)  # each (B, L, d_inner)

        # Depthwise causal conv over L
        x_in = x_in.transpose(1, 2)  # (B, d_inner, L)
        x_in = self.conv1d(x_in)[:, :, :L]  # trim causal padding
        x_in = x_in.transpose(1, 2)  # (B, L, d_inner)
        x_in = F.silu(x_in)

        # Selective SSM
        y = self._ssm(x_in)

        # Gating + output projection
        y = y * F.silu(res)
        return self.out_proj(y)

    def _ssm(self, u):
        # u: (B, L, d_inner)
        B_size, L, d_inner = u.shape
        A = -torch.exp(self.A_log)  # (d_inner, d_state), negative

        # Per-token delta, B, C from u
        x_dbl = self.x_proj(u)  # (B, L, dt_rank + 2*d_state)
        delta, B, C = x_dbl.split(
            [self.dt_rank, self.d_state, self.d_state], dim=-1,
        )
        delta = F.softplus(self.dt_proj(delta))  # (B, L, d_inner), positive

        return self._selective_scan(u, delta, A, B, C)

    def _selective_scan(self, u, delta, A, B, C):
        # u:     (B, L, d_inner)
        # delta: (B, L, d_inner)
        # A:     (d_inner, d_state)
        # B:     (B, L, d_state)
        # C:     (B, L, d_state)
        Bsz, L, d_inner = u.shape

        # Discretize: Ā = exp(delta * A), B̄u = delta * B * u
        # Shapes: delta (B,L,I) × A (I,S) -> (B,L,I,S)
        delta_A = torch.exp(delta.unsqueeze(-1) * A)                         # (B,L,I,S)
        delta_B_u = delta.unsqueeze(-1) * B.unsqueeze(2) * u.unsqueeze(-1)   # (B,L,I,S)

        # Sequential scan
        h = torch.zeros(Bsz, d_inner, self.d_state, device=u.device, dtype=u.dtype)
        ys = []
        for i in range(L):
            h = delta_A[:, i] * h + delta_B_u[:, i]               # (B, I, S)
            y = (h * C[:, i].unsqueeze(1)).sum(dim=-1)            # (B, I)
            ys.append(y)
        y = torch.stack(ys, dim=1)                                 # (B, L, I)

        # D skip (elementwise per-channel gain on u)
        y = y + u * self.D
        return y


class MambaResBlock(nn.Module):
    """Pre-LN Mamba + residual. Note: Mamba has built-in expansion,
    so we don't add a separate FFN/MLP like in a Transformer block.
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mamba = MambaBlock(d_model, d_state, d_conv, expand)

    def forward(self, x):
        return x + self.mamba(self.norm(x))


@register_model("micro_mamba")
class MicroMamba(nn.Module):
    """MicroBi 1D conv front + single Mamba block + attention pool + FC."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        kernel_size: int = 5,
        d_model: int = 64,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        depth: int = 1,
        **kwargs,
    ):
        super().__init__()
        pad = kernel_size // 2

        # MicroBi-style conv front
        self.conv1 = nn.Conv1d(num_channels, conv_filters, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(conv_filters)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(conv_filters, conv_filters, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(conv_filters)
        self.pool2 = nn.MaxPool1d(2)

        # Project to d_model (no pos embed — Mamba's recurrence is positional)
        self.proj = nn.Linear(conv_filters, d_model, bias=False)

        self.mamba_blocks = nn.ModuleList([
            MambaResBlock(d_model, d_state, d_conv, expand) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(d_model)

        # Bahdanau attention pool
        self.attention = nn.Linear(d_model, 1, bias=False)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        # (B, W, C) → (B, C, W)
        x = x.transpose(1, 2)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))

        # (B, 16, T) → (B, T, 16)
        x = x.transpose(1, 2)
        x = self.proj(x)

        for block in self.mamba_blocks:
            x = block(x)
        x = self.norm(x)

        a = torch.softmax(self.attention(x), dim=1)
        context = (a * x).sum(dim=1)
        return self.fc(context)
