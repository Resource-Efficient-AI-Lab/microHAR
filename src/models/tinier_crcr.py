"""TinierHAR's conv front + CRCR's directional RNN pipeline.

Combines:
  - TinierHAR's 2D DS-conv front (preserves per-sensor-channel separation)
  - CRCR's alternating forward/backward LSTM with a Conv between them

Architecture:
  Input (B, W, C) -> unsqueeze -> (B, 1, W, C)
  TinierHAR Block 1 (DSConv 1 -> F=4 with kernel (5,1), MaxPool(2,1), residual)
  TinierHAR Block 2 (DSConv F -> 2F=8, MaxPool(2,1), residual)
  -> (B, 2F=8, W/4, C)
  Reshape -> (B, W/4, 2F*C = 72 for UCI HAR)

  LSTM_fw (72 -> H=24)
  Conv1d (H -> H) + BN + ReLU  with identity residual
  LSTM_bw (H -> H) via flip/unflip  with identity residual

  Bahdanau attention pool -> FC
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model
from .tinierhar import ConvBlock


@register_model("tinier_crcr")
class TinierCRCR(nn.Module):
    """TinierHAR conv front + directional LSTM pipeline."""

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        nb_filters: int = 4,
        kernel_size: int = 5,
        hidden: int = 24,
        dropout: float = 0.2,
        **kwargs,
    ):
        super().__init__()
        F_ = nb_filters

        # TinierHAR conv front (2 pool blocks, preserves per-channel features)
        self.block1 = ConvBlock(1, F_, kernel_size, use_maxpool=True)
        self.block2 = ConvBlock(F_, 2 * F_, kernel_size, use_maxpool=True)

        # Post-conv feature dim after flattening (2F * num_channels)
        lstm_in = 2 * F_ * num_channels

        # LSTM forward
        self.lstm_fw = nn.LSTM(
            input_size=lstm_in,
            hidden_size=hidden,
            num_layers=1, batch_first=True, bidirectional=False,
        )

        # Mid-pipeline conv with identity residual
        pad = kernel_size // 2
        self.conv_mid = nn.Conv1d(hidden, hidden, kernel_size, padding=pad)
        self.bn_mid = nn.BatchNorm1d(hidden)

        # LSTM backward
        self.lstm_bw = nn.LSTM(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=1, batch_first=True, bidirectional=False,
        )

        self.dropout = nn.Dropout(dropout)
        self.attention = nn.Linear(hidden, 1, bias=False)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        # (B, W, C) -> (B, 1, W, C)
        x = x.unsqueeze(1)

        # TinierHAR conv front
        x = self.block1(x)    # (B, F, W/2, C)
        x = self.block2(x)    # (B, 2F, W/4, C)

        # Reshape for LSTM: (B, 2F, T, C) -> (B, T, 2F*C)
        B, Ch, T, Cin = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, Ch * Cin)

        # LSTM forward
        h_fw, _ = self.lstm_fw(x)                          # (B, T, H)

        # Mid conv with identity residual
        h = h_fw.transpose(1, 2)                           # (B, H, T)
        c_mid = F.relu(self.bn_mid(self.conv_mid(h))) + h  # identity residual
        c_mid = c_mid.transpose(1, 2)                      # (B, T, H)

        # LSTM backward with identity residual
        c_rev = torch.flip(c_mid, dims=[1])
        h_bw_rev, _ = self.lstm_bw(c_rev)
        h_bw = torch.flip(h_bw_rev, dims=[1])
        h = h_bw + c_mid                                   # identity residual

        h = self.dropout(h)

        # Bahdanau attention pool
        a = torch.softmax(self.attention(h), dim=1)
        context = (a * h).sum(dim=1)

        return self.fc(context)
