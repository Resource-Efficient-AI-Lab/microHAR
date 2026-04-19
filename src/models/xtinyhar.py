"""XTinyHAR (student model only) — ported from Ism-ail11/XTinyHAR.

Paper: Lamaakal et al., "A tiny inertial transformer for human activity
       recognition via multimodal knowledge distillation and explainable AI,"
       Scientific Reports 15, 42335 (2025).

The full paper includes a multimodal (skeleton + IMU) teacher that distills
into this IMU-only student via knowledge distillation. Since UCI HAR has no
skeleton modality, we train the student standalone with supervised CE loss.

Architecture (student only):
  Patch embedding (linear projection of (patch_size * C) → dim)
  + learnable CLS token + learned positional embedding
  N x Pre-LN Transformer encoder layer (MHSA + MLP)
  LayerNorm → CLS token → FC classifier

Input: (B, W, C) — our harness convention.
Output: (B, num_classes). (Paper version returns attention maps too; we drop them.)
"""

import torch
import torch.nn as nn

from .registry import register_model


class PatchEmbed1D(nn.Module):
    """Split window into non-overlapping temporal patches, flatten across channels."""

    def __init__(self, in_channels: int, patch_size: int, embed_dim: int):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Linear(patch_size * in_channels, embed_dim)

    def forward(self, x):
        # x: (B, W, C)
        B, W, C = x.shape
        P = self.patch_size
        N = W // P
        x = x[:, :N * P, :].reshape(B, N, P * C)
        return self.proj(x)  # (B, N, D)


class MHSA(nn.Module):
    """Multi-head self-attention."""

    def __init__(self, dim: int, num_heads: int = 4, attn_drop: float = 0.1, proj_drop: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, N, head_dim)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj_drop(self.proj(out))


class MLP(nn.Module):
    """FFN: Linear → GELU → Dropout → Linear → Dropout."""

    def __init__(self, dim: int, mlp_ratio: float = 2.0, drop: float = 0.1):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class TransformerEncoderLayer(nn.Module):
    """Pre-LN transformer block."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, drop: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MHSA(dim, num_heads, attn_drop=drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio, drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


@register_model("xtinyhar")
class XTinyHAR(nn.Module):
    """Inertial transformer (XTinyHAR student).

    Default config from the paper: patch_size=20, dim=128, depth=2, heads=4.
    For UCI HAR (W=128), we use patch_size=16 so window divides evenly.
    """

    def __init__(
        self,
        num_channels: int,
        window_size: int,
        num_classes: int,
        patch_size: int = None,
        dim: int = 128,
        depth: int = 2,
        heads: int = 4,
        mlp_ratio: float = 2.0,
        drop: float = 0.1,
        **kwargs,
    ):
        super().__init__()

        if patch_size is None:
            # Default: use 16 for window=128 (gives 8 patches) or 20 if divisible
            patch_size = 16 if window_size % 16 == 0 else 20
        if window_size % patch_size != 0:
            raise ValueError(
                f"window_size ({window_size}) must be divisible by patch_size ({patch_size})"
            )

        self.patch = PatchEmbed1D(num_channels, patch_size, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)

        num_patches = window_size // patch_size
        self.pos = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(dim, heads, mlp_ratio, drop)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        # x: (B, W, C)
        B = x.shape[0]
        x = self.patch(x)  # (B, N, D)
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)  # (B, N+1, D)
        x = x + self.pos[:, :x.size(1), :]

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)
        return self.head(x[:, 0])  # CLS token → logits
