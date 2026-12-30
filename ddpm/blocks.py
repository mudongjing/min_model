import math

import torch
import torch.nn as nn


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.dim = dim

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim)
        )

    def forward(self, t):
        half = self.dim // 2

        freq = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / half
        )

        emb = t.float()[:, None] * freq[None, :]

        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

        return self.mlp(emb)


class ClassEmbedding(nn.Module):
    def __init__(self, num_classes, time_dim):
        super().__init__()

        # 最后一个 ID 留给空条件
        self.embedding = nn.Embedding(num_classes + 1, time_dim)

    def forward(self, labels):
        return self.embedding(labels)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()

        self.block1 = nn.Sequential(
            nn.GroupNorm(8, in_ch), nn.SiLU(), nn.Conv2d(in_ch, out_ch, 3, padding=1)
        )

        self.time_proj = nn.Linear(time_dim, out_ch)

        self.block2 = nn.Sequential(
            nn.GroupNorm(8, out_ch), nn.SiLU(), nn.Conv2d(out_ch, out_ch, 3, padding=1)
        )

        self.shortcut = (
            nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x, t):
        h = self.block1(x)

        h = h + self.time_proj(t)[:, :, None, None]

        h = self.block2(h)

        return h + self.shortcut(x)
