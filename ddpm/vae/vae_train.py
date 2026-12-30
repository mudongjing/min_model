import os

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from ddpm.vae.spatial_vae import SpatialVAE

from .loss import vae_loss
from .vae_config import (
    BATCH_SIZE,
    BETA,
    CHECKPOINT_DIR,
    DATA_DIR,
    DEVICE,
    EPOCHS,
    LATENT_CHANNELS,
    LR,
    SAVE_EVERY,
)


def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    )

    dataset = datasets.CIFAR10(
        root=DATA_DIR, train=True, download=True, transform=transform
    )

    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True
    )

    model = SpatialVAE(latent_channels=LATENT_CHANNELS).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0
        total_recon = 0
        total_kl = 0

        for x, _ in loader:
            x = x.to(DEVICE)

            reconstruction, mu, logvar, z = model(x)

            loss, recon_loss, kl_loss = vae_loss(reconstruction, x, mu, logvar, BETA)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()

        count = len(loader)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {total_loss / count:.2f} | "
            f"Recon: {total_recon / count:.2f} | "
            f"KL: {total_kl / count:.2f}"
        )

        if (epoch + 1) % SAVE_EVERY == 0:
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                f"{CHECKPOINT_DIR}/vae_{epoch + 1}.pt",
            )


if __name__ == "__main__":
    main()
