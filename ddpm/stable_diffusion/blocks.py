import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEmbedding(nn.Module):
    """扩散时间步正弦余弦编码 + MLP。"""

    def __init__(self, dim: int):
        super().__init__()

        if dim % 2 != 0:
            raise ValueError("TimeEmbedding dim must be even.")

        self.dim = dim

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t):
        half_dim = self.dim // 2

        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(
                half_dim,
                device=t.device,
                dtype=torch.float32,
            )
            / half_dim
        )

        angles = t.float()[:, None] * frequencies[None, :]

        embedding = torch.cat(
            [torch.sin(angles), torch.cos(angles)],
            dim=-1,
        )

        return self.mlp(embedding)


class ResBlock(nn.Module):
    """带时间条件注入的残差卷积块。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        groups: int = 32,
        dropout: float = 0.0,
    ):
        super().__init__()

        if in_channels % groups != 0:
            raise ValueError("in_channels must be divisible by groups.")

        if out_channels % groups != 0:
            raise ValueError("out_channels must be divisible by groups.")

        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        self.time_proj = nn.Linear(time_dim, out_channels)

        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.dropout = nn.Dropout(dropout)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x, time_emb):
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)

        time_emb = self.time_proj(F.silu(time_emb))
        h = h + time_emb[:, :, None, None]

        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return h + self.shortcut(x)


class Downsample(nn.Module):
    """使用 stride=2 卷积进行下采样。"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
        )

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    """最近邻插值 + 卷积进行上采样。"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x):
        x = F.interpolate(
            x,
            scale_factor=2,
            mode="nearest",
        )

        return self.conv(x)


class DownBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        time_dim,
        downsample=True,
    ):
        super().__init__()

        self.res1 = ResBlock(in_channels, out_channels, time_dim)

        self.res2 = ResBlock(out_channels, out_channels, time_dim)

        self.downsample = (
            Downsample(out_channels, out_channels) if downsample else nn.Identity()
        )

    def forward(self, x, time_emb):
        x = self.res1(x, time_emb)
        x = self.res2(x, time_emb)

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
    ):
        super().__init__()

        self.upsample = Upsample(in_channels, out_channels)

        self.res1 = ResBlock(
            out_channels + skip_channels,
            out_channels,
            time_dim,
        )

        self.res2 = ResBlock(out_channels, out_channels, time_dim)

    def forward(self, x, skip, time_emb):
        x = self.upsample(x)

        if x.shape[-2:] != skip.shape[-2:]:
            raise ValueError(f"Spatial mismatch: {x.shape} vs {skip.shape}")

        x = torch.cat([x, skip], dim=1)

        x = self.res1(x, time_emb)
        x = self.res2(x, time_emb)

        return x


if __name__ == "__main__":
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    time_dim = 1280

    time_encoder = TimeEmbedding(time_dim).to(device)
    t = torch.randint(0, 1000, (2,), device=device)
    time_emb = time_encoder(t)

    # Encoder
    x = torch.randn(2, 320, 32, 32, device=device)

    down1 = DownBlock(320, 640, time_dim).to(device)
    x, skip1 = down1(x, time_emb)

    print("Down 1:", x.shape, skip1.shape)

    # Decoder
    up1 = UpBlock(
        in_channels=640,
        skip_channels=640,
        out_channels=320,
        time_dim=time_dim,
    ).to(device)

    x = up1(x, skip1, time_emb)

    print("Up 1:", x.shape)

    loss = x.square().mean()
    loss.backward()

    print("Gradient:", down1.res1.conv1.weight.grad is not None)
