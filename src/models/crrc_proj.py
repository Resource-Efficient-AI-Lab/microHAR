"""CRRC with a Linear+GELU projection between the two RNNs.

Cuts the channel dim going into LSTM_bw, making the second RNN much cheaper
at a small risk of information bottleneck.

Architecture:
  Conv1 + BN + ReLU + MaxPool(2)
  LSTM_fw(conv_filters -> H)         # H=32 by default
  Linear(H -> K) + GELU              # K=16 by default (half of H)
  LSTM_bw(K -> K) via flip
  Conv2(K -> K) + BN + ReLU + MaxPool(2)
  Bahdanau attention pool -> FC
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


@register_model("crrc_proj24")
class CRRCProj24(nn.Module):
    """Less-aggressive CRRC projection (K=24, preserves more info)."""

    def __init__(self, num_channels, window_size, num_classes, **kwargs):
        super().__init__()
        kwargs.setdefault("proj_dim", 24)
        self._model = CRRCProj(num_channels, window_size, num_classes, **kwargs)

    def forward(self, x):
        return self._model(x)


@register_model("crrc_proj")
class CRRCProj(nn.Module):
    """CRRC with inter-LSTM projection to reduce 2nd LSTM channel count."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv1_filters: int = 16,
        kernel_size: int = 5,
        hidden: int = 32,     # dim of LSTM_fw output
        proj_dim: int = 16,   # dim after the Linear projection
        dropout: float = 0.2,
        **kwargs,
    ):
        super().__init__()
        pad = kernel_size // 2

        self.conv1 = nn.Conv1d(num_channels, conv1_filters, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(conv1_filters)
        self.pool1 = nn.MaxPool1d(2)

        self.lstm_fw = nn.LSTM(
            input_size=conv1_filters,
            hidden_size=hidden,
            num_layers=1, batch_first=True, bidirectional=False,
        )

        # Small MLP projection to cut channels for LSTM_bw
        self.proj = nn.Linear(hidden, proj_dim)

        self.lstm_bw = nn.LSTM(
            input_size=proj_dim,
            hidden_size=proj_dim,
            num_layers=1, batch_first=True, bidirectional=False,
        )

        self.conv2 = nn.Conv1d(proj_dim, proj_dim, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(proj_dim)
        self.pool2 = nn.MaxPool1d(2)

        self.dropout = nn.Dropout(dropout)
        self.attention = nn.Linear(proj_dim, 1, bias=False)
        self.fc = nn.Linear(proj_dim, num_classes)

    def forward(self, x):
        # (B, W, C) -> (B, C, W)
        x = x.transpose(1, 2)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))  # (B, 16, W/2)

        # LSTM fw
        x = x.transpose(1, 2)                            # (B, W/2, 16)
        h_fw, _ = self.lstm_fw(x)                        # (B, W/2, H)

        # Small MLP bottleneck
        h_fw = F.gelu(self.proj(h_fw))                   # (B, W/2, K)

        # LSTM bw on projected features
        h_rev = torch.flip(h_fw, dims=[1])
        h_bw_rev, _ = self.lstm_bw(h_rev)
        h_bw = torch.flip(h_bw_rev, dims=[1])            # (B, W/2, K)

        # CNN 2
        c = h_bw.transpose(1, 2)                         # (B, K, W/2)
        c = self.pool2(F.relu(self.bn2(self.conv2(c))))  # (B, K, W/4)

        # Attention pool
        c = c.transpose(1, 2)                            # (B, W/4, K)
        c = self.dropout(c)
        a = torch.softmax(self.attention(c), dim=1)
        context = (a * c).sum(dim=1)

        return self.fc(context)
