import os

import torch
from torchvision import datasets, transforms
from torchvision.utils import save_image

from .spatial_vae import SpatialVAE
from .vae_config import (
    CHECKPOINT_DIR,
    DATA_DIR,
    DEVICE,
    EPOCHS,
    LATENT_CHANNELS,
    OUTPUT_DIR,
)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    )

    dataset = datasets.CIFAR10(
        root=DATA_DIR, train=False, download=True, transform=transform
    )

    x = torch.stack([dataset[i][0] for i in range(16)]).to(DEVICE)

    checkpoint = torch.load(
        f"{CHECKPOINT_DIR}/vae_{EPOCHS}.pt", map_location=DEVICE, weights_only=True
    )

    model = SpatialVAE(latent_channels=LATENT_CHANNELS).to(DEVICE)

    model.load_state_dict(checkpoint["model"])
    model.eval()

    with torch.no_grad():
        reconstruction, mu, logvar, z = model(x)

        original = (x + 1) / 2
        reconstructed = (reconstruction + 1) / 2

        comparison = torch.cat([original, reconstructed], dim=0)

        save_image(comparison, f"{OUTPUT_DIR}/reconstruction.png", nrow=16)

    print("Reconstruction saved.")
    print("Latent shape:", z.shape)
    print("Latent mean:", z.mean().item())
    print("Latent std:", z.std().item())


if __name__ == "__main__":
    main()
