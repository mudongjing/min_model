import torch.nn as nn

from .attention import Attention


class SpatialTransformerBlock(nn.Module):
    def __init__(
        self,
        channels,
        context_dim,
        heads=8,
        head_dim=40,
        dropout=0.0,
    ):
        super().__init__()

        # Self-Attention
        self.norm1 = nn.LayerNorm(channels)

        self.self_attn = Attention(
            query_dim=channels,
            heads=heads,
            head_dim=head_dim,
        )

        # Cross-Attention
        self.norm2 = nn.LayerNorm(channels)

        self.cross_attn = Attention(
            query_dim=channels,
            context_dim=context_dim,
            heads=heads,
            head_dim=head_dim,
        )

        # Feed Forward
        self.norm3 = nn.LayerNorm(channels)

        self.ff = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 4, channels),
        )

    def forward(
        self,
        x,
        context,
        attention_mask=None,
    ):
        B, C, H, W = x.shape

        # [B,C,H,W] -> [B,HW,C]
        x = x.flatten(2).transpose(1, 2)

        # Self-Attention
        x = x + self.self_attn(self.norm1(x))

        # Cross-Attention
        x = x + self.cross_attn(
            self.norm2(x),
            context=context,
            attention_mask=attention_mask,
        )

        # Feed Forward
        x = x + self.ff(self.norm3(x))

        # [B,HW,C] -> [B,C,H,W]
        x = x.transpose(1, 2).reshape(B, C, H, W)

        return x
