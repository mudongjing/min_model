import os

import torch
from torchvision.utils import save_image

from ddpm.latent_diffusion.latent_config import (
    BASE_CHANNELS,
    CHECKPOINT_DIR,
    DEVICE,
    LATENT_CHANNELS,
    TIMESTEPS,
    VAE_CHECKPOINT,
)
from ddpm.vae.vae_config import OUTPUT_DIR

from ..diffusion.scheduler import DDPMScheduler
from ..unet import DiffusionUNet
from ..vae.spatial_vae import SpatialVAE
from .latent_sampler import LatentDDPMSampler


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. 加载 VAE
    vae = SpatialVAE(latent_channels=LATENT_CHANNELS).to(DEVICE)

    vae_checkpoint = torch.load(VAE_CHECKPOINT, map_location=DEVICE, weights_only=True)

    vae.load_state_dict(vae_checkpoint["model"])

    # 2. 加载 Diffusion U-Net
    model = DiffusionUNet(in_channels=LATENT_CHANNELS, base_channels=BASE_CHANNELS).to(
        DEVICE
    )

    diffusion_checkpoint = torch.load(
        f"{CHECKPOINT_DIR}/latent_50.pt", map_location=DEVICE, weights_only=True
    )

    model.load_state_dict(diffusion_checkpoint["model"])

    # 使用 checkpoint 中保存的缩放系数
    scaling_factor = diffusion_checkpoint["scaling_factor"]

    # 3. Scheduler
    scheduler = DDPMScheduler(timesteps=TIMESTEPS).to(DEVICE)

    # 4. Sampler
    sampler = LatentDDPMSampler(
        model=model,
        vae=vae,
        scheduler=scheduler,
        scaling_factor=scaling_factor,
        device=DEVICE,
    )

    # 5. 生成图像
    images = sampler.sample(
        batch_size=16, latent_channels=LATENT_CHANNELS, latent_size=4
    )

    # 6. 保存
    save_image(images, f"{OUTPUT_DIR}/latent_generated.png", nrow=4)

    print("Generated images saved.")


if __name__ == "__main__":
    main()
