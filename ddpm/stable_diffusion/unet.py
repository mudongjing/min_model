import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import (
    Downsample,
    ResBlock,
    TimeEmbedding,
    Upsample,
)


class SpatialTransformerBlock(nn.Module):
    """空间 Self-Attention + 文本 Cross-Attention。"""

    def __init__(self, channels, context_dim, heads=8):
        super().__init__()

        if channels % heads != 0:
            raise ValueError("channels must be divisible by heads")

        self.norm1 = nn.LayerNorm(channels)
        self.self_attn = nn.MultiheadAttention(channels, heads, batch_first=True)

        self.norm2 = nn.LayerNorm(channels)
        self.context_proj = nn.Linear(context_dim, channels)

        self.cross_attn = nn.MultiheadAttention(channels, heads, batch_first=True)

        self.norm3 = nn.LayerNorm(channels)

        self.ff = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels),
        )

    def forward(self, x, context, attention_mask=None):
        batch, channels, height, width = x.shape

        # [B,C,H,W] -> [B,H*W,C]
        tokens = x.flatten(2).transpose(1, 2)

        # Self-Attention
        h = self.norm1(tokens)
        h, _ = self.self_attn(h, h, h, need_weights=False)
        tokens = tokens + h

        # Text Cross-Attention
        h = self.norm2(tokens)
        context = self.context_proj(context)

        # MultiheadAttention 中 True 表示忽略该文本位置
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = ~attention_mask.bool()

        h, _ = self.cross_attn(
            h,
            context,
            context,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        tokens = tokens + h

        # Feed Forward
        tokens = tokens + self.ff(self.norm3(tokens))

        # [B,H*W,C] -> [B,C,H,W]
        return tokens.transpose(1, 2).reshape(batch, channels, height, width)


class DownBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        time_dim,
        context_dim,
        use_attention=True,
    ):
        super().__init__()

        self.res1 = ResBlock(in_channels, out_channels, time_dim)
        self.res2 = ResBlock(out_channels, out_channels, time_dim)

        self.attn = (
            SpatialTransformerBlock(out_channels, context_dim)
            if use_attention
            else nn.Identity()
        )

        self.downsample = Downsample(out_channels, out_channels)

    def forward(self, x, time_emb, context, attention_mask):
        x = self.res1(x, time_emb)
        x = self.res2(x, time_emb)

        if not isinstance(self.attn, nn.Identity):
            x = self.attn(x, context, attention_mask)

        skip = x
        x = self.downsample(x)

        return x, skip


class UpBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
        time_dim,
        context_dim,
        use_attention=True,
    ):
        super().__init__()

        self.upsample = Upsample(in_channels, out_channels)

        self.res1 = ResBlock(
            out_channels + skip_channels,
            out_channels,
            time_dim,
        )
        self.res2 = ResBlock(out_channels, out_channels, time_dim)

        self.attn = (
            SpatialTransformerBlock(out_channels, context_dim)
            if use_attention
            else nn.Identity()
        )

    def forward(self, x, skip, time_emb, context, attention_mask):
        x = self.upsample(x)

        if x.shape[-2:] != skip.shape[-2:]:
            raise ValueError(f"Skip shape mismatch: {x.shape} vs {skip.shape}")

        x = torch.cat([x, skip], dim=1)

        x = self.res1(x, time_emb)
        x = self.res2(x, time_emb)

        if not isinstance(self.attn, nn.Identity):
            x = self.attn(x, context, attention_mask)

        return x


class DiffusionUNet(nn.Module):
    """教学版文本条件 Latent Diffusion U-Net。"""

    def __init__(
        self,
        latent_channels=4,
        base_channels=320,
        context_dim=768,
        time_dim=1280,
        heads=8,
    ):
        super().__init__()

        self.time_embedding = TimeEmbedding(time_dim)

        self.input_conv = nn.Conv2d(
            latent_channels,
            base_channels,
            kernel_size=3,
            padding=1,
        )

        # Encoder: 32 -> 16 -> 8
        self.down1 = DownBlock(
            base_channels,
            base_channels * 2,
            time_dim,
            context_dim,
            use_attention=False,
        )

        self.down2 = DownBlock(
            base_channels * 2,
            base_channels * 4,
            time_dim,
            context_dim,
            use_attention=True,
        )

        # Bottleneck
        self.mid_res1 = ResBlock(
            base_channels * 4,
            base_channels * 4,
            time_dim,
        )

        self.mid_attn = SpatialTransformerBlock(
            base_channels * 4,
            context_dim,
            heads,
        )

        self.mid_res2 = ResBlock(
            base_channels * 4,
            base_channels * 4,
            time_dim,
        )

        # Decoder: 8 -> 16 -> 32
        self.up1 = UpBlock(
            in_channels=base_channels * 4,
            skip_channels=base_channels * 4,
            out_channels=base_channels * 2,
            time_dim=time_dim,
            context_dim=context_dim,
            use_attention=True,
        )

        self.up2 = UpBlock(
            in_channels=base_channels * 2,
            skip_channels=base_channels * 2,
            out_channels=base_channels,
            time_dim=time_dim,
            context_dim=context_dim,
            use_attention=False,
        )

        self.output_norm = nn.GroupNorm(32, base_channels)

        self.output_conv = nn.Conv2d(
            base_channels,
            latent_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(
        self,
        x,
        t,
        encoder_hidden_states,
        attention_mask=None,
    ):
        # Time embedding
        time_emb = self.time_embedding(t)

        # Input
        x = self.input_conv(x)

        # Encoder
        x, skip1 = self.down1(x, time_emb, encoder_hidden_states, attention_mask)

        x, skip2 = self.down2(x, time_emb, encoder_hidden_states, attention_mask)

        # Bottleneck
        x = self.mid_res1(x, time_emb)
        x = self.mid_attn(x, encoder_hidden_states, attention_mask)
        x = self.mid_res2(x, time_emb)

        # Decoder
        x = self.up1(x, skip2, time_emb, encoder_hidden_states, attention_mask)

        x = self.up2(x, skip1, time_emb, encoder_hidden_states, attention_mask)

        # Predict noise
        x = F.silu(self.output_norm(x))
        return self.output_conv(x)


if __name__ == "__main__":
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = DiffusionUNet(
        latent_channels=4,
        base_channels=32,
        context_dim=128,
        time_dim=128,
        heads=4,
    ).to(device)

    batch_size = 2

    # 模拟带噪潜变量
    noisy_latents = torch.randn(batch_size, 4, 32, 32, device=device)

    # 模拟扩散时间步
    timesteps = torch.randint(0, 1000, (batch_size,), device=device)

    # 模拟文本编码器输出
    text_hidden_states = torch.randn(batch_size, 77, 128, device=device)

    # 最后 7 个位置作为 Padding
    attention_mask = torch.ones(batch_size, 77, dtype=torch.bool, device=device)
    attention_mask[:, -7:] = False

    # Forward
    predicted_noise = model(
        noisy_latents,
        timesteps,
        text_hidden_states,
        attention_mask,
    )

    print("Input:", noisy_latents.shape)
    print("Output:", predicted_noise.shape)

    # Gradient test
    target_noise = torch.randn_like(predicted_noise)

    loss = torch.nn.functional.mse_loss(predicted_noise, target_noise)

    loss.backward()

    print("Loss:", loss.item())
    print("Gradient:", model.input_conv.weight.grad is not None)
