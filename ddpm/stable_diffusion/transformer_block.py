import torch
import torch.nn as nn

from .cross_attention import CrossAttention


class SpatialTransformerBlock(nn.Module):
    def __init__(
        self,
        channels,
        context_dim,
        heads=8,
        head_dim=40,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.norm3 = nn.LayerNorm(channels)

        # Self-Attention
        self.self_attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=heads,
            batch_first=True,
        )

        # Cross-Attention
        self.cross_attn = CrossAttention(
            query_dim=channels,
            context_dim=context_dim,
            heads=heads,
            head_dim=head_dim,
        )

        # Feed Forward Network
        self.ff = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels),
        )

    def forward(self, x, context):
        # x: [B, C, H, W]

        B, C, H, W = x.shape

        # 展平空间特征
        # residual = x
        x = x.flatten(2).transpose(1, 2)

        # Self-Attention
        normalized = self.norm1(x)

        attn_out, _ = self.self_attn(
            normalized,
            normalized,
            normalized,
            need_weights=False,
        )

        x = x + attn_out

        # 恢复空间形状，调用 Cross-Attention
        spatial = x.transpose(1, 2).reshape(B, C, H, W)

        cross_out = self.cross_attn(spatial, context)

        x = cross_out.flatten(2).transpose(1, 2) + x

        # Feed Forward
        x = x + self.ff(self.norm3(x))

        # 恢复空间维度
        x = x.transpose(1, 2).reshape(B, C, H, W)

        return x


if __name__ == "__main__":
    x = torch.randn(2, 320, 16, 16)
    context = torch.randn(2, 77, 768)

    block = SpatialTransformerBlock(
        channels=320,
        context_dim=768,
        heads=8,
        head_dim=40,
    )

    output = block(x, context)

    print("Input:", x.shape)
    print("Context:", context.shape)
    print("Output:", output.shape)
