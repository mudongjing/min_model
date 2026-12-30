import torch
import torch.nn as nn


class SpatialEncoder(nn.Module):
    def __init__(self, latent_channels=4):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(),
        )

        self.mu = nn.Conv2d(128, latent_channels, 3, padding=1)

        self.logvar = nn.Conv2d(128, latent_channels, 3, padding=1)

    def forward(self, x):
        h = self.encoder(x)

        return self.mu(h), self.logvar(h)


class SpatialDecoder(nn.Module):
    def __init__(self, latent_channels=4):
        super().__init__()

        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, 128, 3, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.decoder(z)


class SpatialVAE(nn.Module):
    def __init__(self, latent_channels=4):
        super().__init__()

        self.encoder = SpatialEncoder(latent_channels)
        self.decoder = SpatialDecoder(latent_channels)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)

        return mu + std * eps

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)

        reconstruction = self.decoder(z)

        return reconstruction, mu, logvar, z
