"""TinyHAR model — ported from teco-kit/ISWC22-HAR.

Original: https://github.com/teco-kit/ISWC22-HAR/blob/main/models/TinyHAR.py
Paper: Y. Zhou et al., "TinyHAR: A Lightweight Deep Learning Model Designed
       for HAR," ACM ISWC, 2022.

Input convention:
  - Our harness passes (B, W, C) — batch, window, channels.
  - TinyHAR expects (B, 1, L, C).
  - The wrapper handles unsqueeze(1) automatically.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange

from .registry import register_model

# ── Helper modules ──────────────────────────────────────────────────────────


class SelfAttention_interaction(nn.Module):
    def __init__(self, sensor_channel, n_channels):
        super().__init__()
        self.query = nn.Linear(n_channels, n_channels, bias=False)
        self.key = nn.Linear(n_channels, n_channels, bias=False)
        self.value = nn.Linear(n_channels, n_channels, bias=False)
        self.gamma = nn.Parameter(torch.tensor([0.0]))

    def forward(self, x):
        f, g, h = self.query(x), self.key(x), self.value(x)
        beta = F.softmax(torch.bmm(f, g.permute(0, 2, 1).contiguous()), dim=1)
        o = self.gamma * torch.bmm(h.permute(0, 2, 1).contiguous(), beta) + x.permute(0, 2, 1).contiguous()
        return o.permute(0, 2, 1).contiguous()


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=16, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out else nn.Identity()
        )

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), qkv)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.dropout(self.attend(dots))
        out = torch.matmul(attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer_interaction(nn.Module):
    def __init__(self, sensor_channel, dim, depth=1, heads=4, dim_head=16, mlp_dim=16, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout)),
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


class Identity(nn.Module):
    def __init__(self, sensor_channel, filter_num):
        super().__init__()

    def forward(self, x):
        return x


class seperate_FC_interaction(nn.Module):
    def __init__(self, sensor_channel, filter_num):
        super().__init__()
        self.fc_filter = nn.Linear(filter_num, filter_num)
        self.fc_channel = nn.Linear(sensor_channel, sensor_channel)

    def forward(self, x):
        x = self.fc_channel(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = self.fc_filter(x)
        return x


crosschannel_interaction = {
    "attn": SelfAttention_interaction,
    "transformer": Transformer_interaction,
    "identity": Identity,
    "FCinter": seperate_FC_interaction,
}


class FilterWeighted_Aggregation(nn.Module):
    def __init__(self, sensor_channel, n_channels):
        super().__init__()
        self.value_projection = nn.Linear(n_channels, n_channels)
        self.value_activation = nn.ReLU()
        self.weight_projection = nn.Linear(n_channels, n_channels)
        self.weighs_activation = nn.Tanh()
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        weights = self.softmax(self.weighs_activation(self.weight_projection(x)))
        values = self.value_activation(self.value_projection(x))
        return torch.sum(torch.mul(values, weights), dim=1)


class NaiveWeighted_Aggregation(nn.Module):
    def __init__(self, sensor_channel, hidden_dim):
        super().__init__()
        self.fc = nn.Linear(hidden_dim, 1)
        self.sm = nn.Softmax(dim=1)

    def forward(self, x):
        out = self.fc(x).squeeze(2)
        weights_att = self.sm(out).unsqueeze(2)
        return torch.sum(weights_att * x, 1)


class Weighted_Aggregation(nn.Module):
    def __init__(self, sensor_channel, hidden_dim):
        super().__init__()
        self.weight_projection = nn.Linear(hidden_dim, hidden_dim)
        self.weighs_activation = nn.Tanh()
        self.fc = nn.Linear(hidden_dim, 1)
        self.sm = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.weighs_activation(self.weight_projection(x))
        out = self.fc(x).squeeze(2)
        weights_att = self.sm(out).unsqueeze(2)
        return torch.sum(weights_att * x, 1)


class FC(nn.Module):
    def __init__(self, channel_in, channel_out):
        super().__init__()
        self.fc = nn.Linear(channel_in, channel_out)

    def forward(self, x):
        return self.fc(x)


class seperate_FC_channel_first(nn.Module):
    def __init__(self, sensor_channel, filter_num):
        super().__init__()
        self.fc_channel = nn.Linear(sensor_channel, 1)
        self.fc_filter = nn.Linear(filter_num, filter_num)

    def forward(self, x):
        x = x.permute(0, 1, 3, 2)
        x = self.fc_channel(x).squeeze(3)
        return self.fc_filter(x)


class seperate_FC_filter_first(nn.Module):
    def __init__(self, sensor_channel, filter_num):
        super().__init__()
        self.fc_filter = nn.Linear(filter_num, 1)
        self.fc_channel = nn.Linear(sensor_channel, filter_num)
        self.activation = nn.ReLU()

    def forward(self, x):
        x = self.fc_filter(x).squeeze(3)
        x = self.fc_channel(x)
        return self.activation(x)


class seperate_FC_filter_first_v2(nn.Module):
    def __init__(self, sensor_channel, filter_num):
        super().__init__()
        self.fc_filter_1 = nn.Linear(filter_num, filter_num)
        self.fc_channel_1 = nn.Linear(sensor_channel, sensor_channel)
        self.activation = nn.ReLU()
        self.fc_filter_2 = nn.Linear(filter_num, 1)
        self.fc_channel_2 = nn.Linear(sensor_channel, filter_num)

    def forward(self, x):
        x = self.activation(self.fc_filter_1(x))
        x = x.permute(0, 1, 3, 2)
        x = self.activation(self.fc_channel_1(x))
        x = x.permute(0, 1, 3, 2)
        x = self.fc_filter_2(x).squeeze(3)
        return self.activation(self.fc_channel_2(x))


class FC_Weighted_Aggregation(nn.Module):
    def __init__(self, sensor_channel, hidden_dim):
        super().__init__()
        self.fc_filter_1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_channel_1 = nn.Linear(sensor_channel, sensor_channel)
        self.activation = nn.ReLU()
        self.fc = nn.Linear(hidden_dim, 1)
        self.sm = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.activation(self.fc_filter_1(x)).permute(0, 2, 1)
        x = self.activation(self.fc_channel_1(x)).permute(0, 2, 1)
        out = self.fc(x).squeeze(2)
        weights_att = self.sm(out).unsqueeze(2)
        return torch.sum(weights_att * x, 1)


crosschannel_aggregation = {
    "filter": FilterWeighted_Aggregation,
    "naive": NaiveWeighted_Aggregation,
    "FCnaive": FC_Weighted_Aggregation,
    "naive2": Weighted_Aggregation,
    "FC": FC,
    "SFCF": seperate_FC_filter_first,
    "SFCF2": seperate_FC_filter_first_v2,
    "SFCC": seperate_FC_channel_first,
}


class temporal_GRU(nn.Module):
    def __init__(self, sensor_channel, filter_num):
        super().__init__()
        self.rnn = nn.GRU(filter_num, filter_num, 1, bidirectional=False, batch_first=True)

    def forward(self, x):
        outputs, _ = self.rnn(x)
        return outputs


class temporal_LSTM(nn.Module):
    def __init__(self, sensor_channel, filter_num):
        super().__init__()
        self.lstm = nn.LSTM(filter_num, filter_num, batch_first=True)

    def forward(self, x):
        outputs, _ = self.lstm(x)
        return outputs


class temporal_conv_1d(nn.Module):
    def __init__(self, sensor_channel, filter_num, nb_layers=2):
        super().__init__()
        layers_conv = []
        for _ in range(nb_layers):
            layers_conv.append(nn.Sequential(
                nn.Conv1d(filter_num, filter_num, 5, padding="same", padding_mode="replicate"),
                nn.ReLU(inplace=True),
            ))
        self.layers_conv = nn.ModuleList(layers_conv)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        for layer in self.layers_conv:
            x = layer(x)
        return x.permute(0, 2, 1)


temporal_interaction = {
    "gru": temporal_GRU,
    "lstm": temporal_LSTM,
    "attn": SelfAttention_interaction,
    "transformer": Transformer_interaction,
    "identity": Identity,
    "conv": temporal_conv_1d,
}


class Temporal_Weighted_Aggregation(nn.Module):
    def __init__(self, sensor_channel, hidden_dim):
        super().__init__()
        self.fc_1 = nn.Linear(hidden_dim, hidden_dim)
        self.weighs_activation = nn.Tanh()
        self.fc_2 = nn.Linear(hidden_dim, 1, bias=False)
        self.sm = nn.Softmax(dim=1)
        self.gamma = nn.Parameter(torch.tensor([0.0]))

    def forward(self, x):
        out = self.weighs_activation(self.fc_1(x))
        out = self.fc_2(out).squeeze(2)
        weights_att = self.sm(out).unsqueeze(2)
        context = torch.sum(weights_att * x, 1)
        return x[:, -1, :] + self.gamma * context


temporal_aggregation = {
    "filter": FilterWeighted_Aggregation,
    "naive": NaiveWeighted_Aggregation,
    "tnaive": Temporal_Weighted_Aggregation,
    "FC": FC,
    "identity": Identity,
}


# ── Core TinyHAR model ─────────────────────────────────────────────────────


class TinyHAR_Model(nn.Module):
    def __init__(
        self,
        input_shape,
        number_class,
        filter_num,
        nb_conv_layers=4,
        filter_size=5,
        cross_channel_interaction_type="attn",
        cross_channel_aggregation_type="filter",
        temporal_info_interaction_type="gru",
        temporal_info_aggregation_type="FC",
        dropout=0.1,
        activation="ReLU",
    ):
        super().__init__()

        self.cross_channel_aggregation_type = cross_channel_aggregation_type
        self.temporal_info_aggregation_type = temporal_info_aggregation_type

        sensor_channel = input_shape[3]

        # PART 1: Channel-wise feature extraction (Conv2d stack)
        filter_num_list = [1]
        for i in range(nb_conv_layers - 1):
            filter_num_list.append(filter_num)
        filter_num_list.append(filter_num)

        layers_conv = []
        for i in range(nb_conv_layers):
            in_ch = filter_num_list[i]
            out_ch = filter_num_list[i + 1]
            stride = (2, 1) if i % 2 == 1 else (1, 1)
            layers_conv.append(nn.Sequential(
                nn.Conv2d(in_ch, out_ch, (filter_size, 1), stride),
                nn.ReLU(inplace=True),
                nn.BatchNorm2d(out_ch),
            ))
        self.layers_conv = nn.ModuleList(layers_conv)

        # Conv output feature dim = filter_num
        conv_feat_dim = filter_num
        downsampling_length = self._get_downsampled_length(input_shape)

        # PART 2: Cross-channel interaction
        self.channel_interaction = crosschannel_interaction[cross_channel_interaction_type](
            sensor_channel, conv_feat_dim
        )

        # PART 3: Cross-channel fusion
        # "FC" reshapes (C*F) then projects; others aggregate over C keeping F.
        if cross_channel_aggregation_type == "FC":
            fusion_out_dim = 2 * conv_feat_dim
            self.channel_fusion = crosschannel_aggregation["FC"](
                sensor_channel * conv_feat_dim, fusion_out_dim
            )
        elif cross_channel_aggregation_type in ["SFCC", "SFCF"]:
            fusion_out_dim = conv_feat_dim
            self.channel_fusion = crosschannel_aggregation[cross_channel_aggregation_type](
                sensor_channel, conv_feat_dim
            )
        else:
            fusion_out_dim = conv_feat_dim
            self.channel_fusion = crosschannel_aggregation[cross_channel_aggregation_type](
                sensor_channel, conv_feat_dim
            )

        self.activation = nn.ReLU()

        # PART 4: Temporal interaction
        self.temporal_interaction = temporal_interaction[temporal_info_interaction_type](
            sensor_channel, fusion_out_dim
        )

        # PART 5: Temporal aggregation
        self.dropout = nn.Dropout(dropout)

        if temporal_info_aggregation_type == "FC":
            self.flatten = nn.Flatten()
            self.temporal_fusion = temporal_aggregation["FC"](
                downsampling_length * fusion_out_dim, fusion_out_dim
            )
        else:
            self.temporal_fusion = temporal_aggregation[temporal_info_aggregation_type](
                sensor_channel, fusion_out_dim
            )

        # PART 6: Prediction
        self.prediction = nn.Linear(fusion_out_dim, number_class)

    def _get_downsampled_length(self, input_shape):
        x = torch.rand(input_shape)
        for layer in self.layers_conv:
            x = layer(x)
        return x.shape[2]

    def forward(self, x):
        # x: (B, 1, L, C)
        for layer in self.layers_conv:
            x = layer(x)

        x = x.permute(0, 3, 2, 1)  # → (B, C, L*, F)

        # Cross-channel interaction (per timestep)
        x = torch.cat(
            [self.channel_interaction(x[:, :, t, :]).unsqueeze(3) for t in range(x.shape[2])],
            dim=-1,
        )
        # → (B, C, F, L*)
        x = self.dropout(x)

        # Cross-channel fusion
        if self.cross_channel_aggregation_type == "FC":
            x = x.permute(0, 3, 1, 2)
            x = x.reshape(x.shape[0], x.shape[1], -1)
            x = self.activation(self.channel_fusion(x))
        elif self.cross_channel_aggregation_type in ["SFCC", "SFCF", "SFCF2"]:
            x = x.permute(0, 3, 1, 2)
            x = self.activation(self.channel_fusion(x))
        else:
            x = torch.cat(
                [self.channel_fusion(x[:, :, :, t]).unsqueeze(2) for t in range(x.shape[3])],
                dim=-1,
            )
            x = x.permute(0, 2, 1)
            x = self.activation(x)
        # → (B, L*, 2F)

        # Temporal interaction
        x = self.temporal_interaction(x)

        # Temporal fusion
        if self.temporal_info_aggregation_type == "FC":
            x = self.flatten(x)
            x = self.activation(self.temporal_fusion(x))
        else:
            x = self.temporal_fusion(x)
        # → (B, 2F)

        return self.prediction(x)


# ── Registry wrapper ────────────────────────────────────────────────────────


@register_model("tinyhar_gru")
class TinyHAR_GRU(nn.Module):
    """TinyHAR with GRU temporal backbone (default config from the paper)."""

    def __init__(self, num_channels, window_size, num_classes, filter_num=20, **kwargs):
        super().__init__()
        input_shape = (1, 1, window_size, num_channels)
        kwargs.setdefault("temporal_info_interaction_type", "gru")
        self.model = TinyHAR_Model(
            input_shape=input_shape,
            number_class=num_classes,
            filter_num=filter_num,
            **kwargs,
        )

    def forward(self, x):
        # (B, W, C) → (B, 1, W, C)
        return self.model(x.unsqueeze(1))
