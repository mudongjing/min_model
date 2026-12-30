import torch
import torch.nn as nn

from .blocks import ClassEmbedding, ResBlock, TimeEmbedding


class DiffusionUNet(nn.Module):
    def __init__(self, in_channels=3, base_channels=64, num_classes=10):
        super().__init__()

        c = base_channels
        time_dim = c * 4

        self.time_embedding = TimeEmbedding(time_dim)
        self.class_embedding = ClassEmbedding(num_classes, time_dim=time_dim)
        self.input_conv = nn.Conv2d(in_channels, c, 3, padding=1)

        # Encoder
        self.enc1 = ResBlock(c, c, time_dim)
        self.down = nn.Conv2d(c, c, 3, stride=2, padding=1)

        self.enc2 = ResBlock(c, c * 2, time_dim)

        # Bottleneck
        self.mid = ResBlock(c * 2, c * 2, time_dim)

        # Decoder
        self.dec2 = ResBlock(c * 4, c, time_dim)

        self.up = nn.ConvTranspose2d(c, c, 4, stride=2, padding=1)

        self.dec1 = ResBlock(c * 2, c, time_dim)

        # Output
        self.output = nn.Sequential(
            nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, in_channels, 3, padding=1)
        )

    def forward(self, x, t, labels=None):
        t = self.time_embedding(t)
        # c = self.class_embedding(labels)
        # t = t + c

        x = self.input_conv(x)

        # Encoder
        h1 = self.enc1(x, t)

        h2 = self.down(h1)
        h2 = self.enc2(h2, t)

        # Bottleneck
        h = self.mid(h2, t)

        # Decoder
        h = torch.cat([h, h2], dim=1)
        h = self.dec2(h, t)

        h = self.up(h)

        h = torch.cat([h, h1], dim=1)
        h = self.dec1(h, t)

        return self.output(h)
