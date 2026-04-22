"""crcr with residual connections around each learnable block.

Three residuals:
  1. Around LSTM_fw  — 1x1 conv projection (16 -> 32) + BN (~580 params)
  2. Around CNN2     — MaxPool on skip path (0 params)
  3. Around LSTM_bw  — pure identity (0 params)

No activation after the residual add (matches TinierHAR pattern).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model


@register_model("crcr_res")
class CRCRRes(nn.Module):
    """CRCR with 3 residual connections."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        conv1_filters: int = 16,
        kernel_size: int = 5,
        hidden: int = 32,
        dropout: float = 0.2,
        **kwargs,
    ):
        super().__init__()
        pad = kernel_size // 2

        # CNN 1 (no residual here — input has only 9 channels, too different)
        self.conv1 = nn.Conv1d(num_channels, conv1_filters, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(conv1_filters)
        self.pool1 = nn.MaxPool1d(2)

        # LSTM_fw + residual (with 1x1 projection to match dims)
        self.lstm_fw = nn.LSTM(
            input_size=conv1_filters,
            hidden_size=hidden,
            num_layers=1, batch_first=True, bidirectional=False,
        )
        self.skip_fw_proj = nn.Conv1d(conv1_filters, hidden, kernel_size=1, bias=False)
        self.skip_fw_bn = nn.BatchNorm1d(hidden)

        # CNN 2 + residual (MaxPool on skip)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.pool2 = nn.MaxPool1d(2)
        self.skip2_pool = nn.MaxPool1d(2)

        # LSTM_bw + residual (identity)
        self.lstm_bw = nn.LSTM(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=1, batch_first=True, bidirectional=False,
        )

        self.dropout = nn.Dropout(dropout)
        self.attention = nn.Linear(hidden, 1, bias=False)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        # (B, W, C) -> (B, C, W)
        x = x.transpose(1, 2)

        # CNN 1
        c1 = self.pool1(F.relu(self.bn1(self.conv1(x))))  # (B, 16, W/2)

        # Residual 1: around LSTM_fw
        skip_fw = self.skip_fw_bn(self.skip_fw_proj(c1))  # (B, 32, W/2)
        skip_fw = skip_fw.transpose(1, 2)                 # (B, W/2, 32)

        c1_t = c1.transpose(1, 2)                         # (B, W/2, 16) for LSTM
        h_fw, _ = self.lstm_fw(c1_t)                      # (B, W/2, 32)
        h_fw = h_fw + skip_fw                             # residual add

        # Residual 2: around CNN2
        h_fw = h_fw.transpose(1, 2)                       # (B, 32, W/2)
        skip2 = self.skip2_pool(h_fw)                     # (B, 32, W/4)
        c2 = self.pool2(F.relu(self.bn2(self.conv2(h_fw))))  # (B, 32, W/4)
        c2 = c2 + skip2                                    # residual add

        # Residual 3: around LSTM_bw (identity)
        c2_t = c2.transpose(1, 2)                         # (B, W/4, 32)
        c2_rev = torch.flip(c2_t, dims=[1])
        h_bw_rev, _ = self.lstm_bw(c2_rev)
        h_bw = torch.flip(h_bw_rev, dims=[1])             # (B, W/4, 32)
        h = h_bw + c2_t                                   # identity residual add

        h = self.dropout(h)

        # Bahdanau attention pool
        a = torch.softmax(self.attention(h), dim=1)
        context = (a * h).sum(dim=1)

        return self.fc(context)
