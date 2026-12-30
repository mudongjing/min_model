import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from ..diffusion.scheduler import DDPMScheduler
from ..unet import DiffusionUNet
from ..vae.spatial_vae import SpatialVAE
from .latent_config import (
    BASE_CHANNELS,
    BATCH_SIZE,
    CHECKPOINT_DIR,
    DATA_DIR,
    DEVICE,
    EPOCHS,
    LATENT_CHANNELS,
    LR,
    SAVE_EVERY,
    SCALING_FACTOR,
    TIMESTEPS,
    VAE_CHECKPOINT,
)


def load_vae():
    vae = SpatialVAE(latent_channels=LATENT_CHANNELS).to(DEVICE)

    checkpoint = torch.load(VAE_CHECKPOINT, map_location=DEVICE, weights_only=True)

    vae.load_state_dict(checkpoint["model"])
    vae.eval()

    for param in vae.parameters():
        param.requires_grad = False

    return vae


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

    # 加载冻结的 VAE
    vae = load_vae()

    # 创建潜变量扩散 U-Net
    model = DiffusionUNet(in_channels=LATENT_CHANNELS, base_channels=BASE_CHANNELS).to(
        DEVICE
    )

    # 创建 Scheduler
    scheduler = DDPMScheduler(timesteps=TIMESTEPS).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0.0

        for images, _ in loader:
            images = images.to(DEVICE)

            # 1. VAE 编码
            with torch.no_grad():
                mu, logvar = vae.encoder(images)
                z = vae.reparameterize(mu, logvar)

                # 潜变量缩放
                z = z * SCALING_FACTOR

            # 2. 随机采样时间步
            t = torch.randint(0, TIMESTEPS, (images.shape[0],), device=DEVICE)

            # 3. 潜变量加噪
            z_t, noise = scheduler.add_noise(z, t)

            # 4. U-Net 预测噪声
            predicted_noise = model(z_t, t)

            # 5. 计算损失
            loss = F.mse_loss(predicted_noise, noise)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        print(f"Epoch {epoch + 1}/{EPOCHS} Loss: {avg_loss:.6f}")

        if (epoch + 1) % SAVE_EVERY == 0:
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaling_factor": SCALING_FACTOR,
                },
                f"{CHECKPOINT_DIR}/latent_{epoch + 1}.pt",
            )


def test():
    vae = load_vae()

    model = DiffusionUNet(in_channels=4, base_channels=64).to(DEVICE)

    x = torch.randn(2, 3, 32, 32).to(DEVICE)
    t = torch.randint(0, 1000, (2,), device=DEVICE)

    with torch.no_grad():
        mu, logvar = vae.encoder(x)
        z = vae.reparameterize(mu, logvar)
        z = z * SCALING_FACTOR

        output = model(z, t)

    print("Input:", x.shape)
    print("Latent:", z.shape)
    print("Prediction:", output.shape)


if __name__ == "__main__":
    main()
    # test()
