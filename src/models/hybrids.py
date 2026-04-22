"""Hybrid architectures for isolating the best temporal backend.

Shared CNN front (from MicroBi-ConvLSTM):
  Conv1d(C → 16, k=5) → BN → ReLU → MaxPool(2)
  Conv1d(16 → 16, k=5) → BN → ReLU → MaxPool(2)
  → (B, 16, W/4)

Each model below keeps this CNN front fixed and swaps the temporal backend.
Hidden dims tuned to hit ~20K total params on UCI HAR (C=9, W=128).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


# ── Shared CNN front ──────────────────────────────────────────────────────


class CNNFront(nn.Module):
    """2x (Conv1d + BN + ReLU + MaxPool(2)) — temporal length shrinks 4x."""

    def __init__(self, num_channels: int, conv_filters: int = 16, kernel_size: int = 5):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(num_channels, conv_filters, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(conv_filters)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(conv_filters, conv_filters, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(conv_filters)
        self.pool2 = nn.MaxPool1d(2)

    def forward(self, x):
        # (B, W, C) → (B, C, W) → (B, 16, W/4)
        x = x.transpose(1, 2)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        return x  # (B, 16, W/4)


# ── 1. Conv + MLP ─────────────────────────────────────────────────────────


@register_model("conv_mlp")
class ConvMLP(nn.Module):
    """CNN front → flatten → MLP(H) → FC."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        hidden: int = 32,
        dropout: float = 0.2,
        **kwargs,
    ):
        super().__init__()
        self.cnn = CNNFront(num_channels, conv_filters)
        flat_dim = conv_filters * (window_size // 4)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        x = self.cnn(x)
        x = self.mlp(x)
        return self.fc(x)


# ── 2. Conv + BiGRU (last timestep) ───────────────────────────────────────


@register_model("conv_bigru")
class ConvBiGRU(nn.Module):
    """CNN front → BiGRU → last timestep → FC."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        hidden: int = 45,
        dropout: float = 0.2,
        **kwargs,
    ):
        super().__init__()
        self.cnn = CNNFront(num_channels, conv_filters)
        self.gru = nn.GRU(conv_filters, hidden, num_layers=1, bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, num_classes)

    def forward(self, x):
        x = self.cnn(x)  # (B, 16, W/4)
        x = x.transpose(1, 2)  # (B, W/4, 16)
        h, _ = self.gru(x)
        return self.fc(self.dropout(h[:, -1, :]))


# ── 3. Conv + BiLSTM (last timestep) ──────────────────────────────────────


@register_model("conv_bilstm")
class ConvBiLSTM(nn.Module):
    """CNN front → BiLSTM → last timestep → FC."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        hidden: int = 38,
        dropout: float = 0.2,
        **kwargs,
    ):
        super().__init__()
        self.cnn = CNNFront(num_channels, conv_filters)
        self.lstm = nn.LSTM(conv_filters, hidden, num_layers=1, bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, num_classes)

    def forward(self, x):
        x = self.cnn(x)
        x = x.transpose(1, 2)
        h, _ = self.lstm(x)
        return self.fc(self.dropout(h[:, -1, :]))


# ── 4. Conv + BiLSTM + Bahdanau Attention ─────────────────────────────────


@register_model("conv_bilstm_attn")
class ConvBiLSTMAttn(nn.Module):
    """CNN front → BiLSTM → Bahdanau attention pool → FC."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        hidden: int = 38,
        dropout: float = 0.2,
        **kwargs,
    ):
        super().__init__()
        self.cnn = CNNFront(num_channels, conv_filters)
        self.lstm = nn.LSTM(conv_filters, hidden, num_layers=1, bidirectional=True, batch_first=True)
        self.attention = nn.Linear(2 * hidden, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, num_classes)

    def forward(self, x):
        x = self.cnn(x)
        x = x.transpose(1, 2)
        h, _ = self.lstm(x)  # (B, T, 2H)
        w = torch.softmax(self.attention(h), dim=1)  # (B, T, 1)
        context = (w * h).sum(dim=1)  # (B, 2H)
        return self.fc(self.dropout(context))


# ── 5. Conv + Transformer ─────────────────────────────────────────────────


class _MHSA(nn.Module):
    def __init__(self, dim, heads, drop):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.drop(self.proj(out))


class _TFBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, drop):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _MHSA(dim, heads, drop)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, dim), nn.Dropout(drop),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


@register_model("conv_transformer")
class ConvTransformer(nn.Module):
    """CNN front → linear proj to D → 2x Pre-LN Transformer → mean pool → FC."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv_filters: int = 16,
        dim: int = 32,
        depth: int = 2,
        heads: int = 2,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.cnn = CNNFront(num_channels, conv_filters)
        seq_len = window_size // 4
        self.proj = nn.Linear(conv_filters, dim)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([
            _TFBlock(dim, heads, mlp_ratio, dropout) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        x = self.cnn(x)  # (B, 16, T)
        x = x.transpose(1, 2)  # (B, T, 16)
        x = self.proj(x) + self.pos
        for block in self.blocks:
            x = block(x)
        x = self.norm(x).mean(dim=1)  # mean pool over time
        return self.fc(x)
