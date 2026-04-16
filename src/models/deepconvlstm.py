"""DeepConvLSTM — ported from STRCWearlab/DeepConvLSTM.

Original: https://github.com/STRCWearlab/DeepConvLSTM
Paper: F. J. Ordonez and D. Roggen, "Deep Convolutional and LSTM Recurrent
       Neural Networks for Multimodal Wearable Activity Recognition," Sensors, 2016.

Architecture:
  4x Conv2d(5,1) → Reshape → 2x LSTM(128) → last timestep → FC

Input: (B, W, C) from harness, unsqueezed to (B, 1, W, C) internally.
"""

import torch
import torch.nn as nn

from .registry import register_model


@register_model("deepconvlstm")
class DeepConvLSTM(nn.Module):

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        num_filters: int = 64,
        filter_size: int = 5,
        num_lstm_layers: int = 2,
        lstm_hidden: int = 128,
        **kwargs,
    ):
        super().__init__()

        # 4 Conv2d layers — kernel (filter_size, 1), no padding, stride 1
        self.convs = nn.Sequential(
            nn.Conv2d(1, num_filters, (filter_size, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_filters, num_filters, (filter_size, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_filters, num_filters, (filter_size, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_filters, num_filters, (filter_size, 1)),
            nn.ReLU(inplace=True),
        )

        # Temporal dim after 4 valid convolutions
        seq_len = window_size - 4 * (filter_size - 1)
        lstm_input_size = num_filters * num_channels

        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=lstm_hidden,
            num_layers=num_lstm_layers,
            batch_first=True,
        )

        self.fc = nn.Linear(lstm_hidden, num_classes)

    def forward(self, x):
        # (B, W, C) → (B, 1, W, C)
        x = x.unsqueeze(1)

        # Conv stack: (B, 1, W, C) → (B, F, W', C)
        x = self.convs(x)

        # Reshape for LSTM: (B, F, W', C) → (B, W', F*C)
        B, F, T, C = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, F * C)

        # LSTM: (B, W', F*C) → (B, W', H)
        x, _ = self.lstm(x)

        # Last timestep → FC
        x = x[:, -1, :]
        return self.fc(x)
