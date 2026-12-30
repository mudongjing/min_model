import torch
from torchvision.utils import save_image

from . import ddpm_config as config
from .diffusion.cfg_sampler import CFGSampler
from .diffusion.scheduler import DDPMScheduler
from .unet import DiffusionUNet

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def generate(class_name="cat", guidance_scale=3.0):
    device = torch.device(config.DEVICE)

    model = DiffusionUNet(
        in_channels=3, base_channels=config.BASE_CHANNELS, num_classes=10
    ).to(device)

    scheduler = DDPMScheduler(timesteps=config.TIMESTEPS).to(device)

    checkpoint = torch.load(
        "./checkpoints/ddpm_latest.pt", map_location=device, weights_only=False
    )

    model.load_state_dict(checkpoint["model"])
    scheduler.load_state_dict(checkpoint["scheduler"])

    sampler = CFGSampler(model, scheduler)

    class_id = CLASS_NAMES.index(class_name)

    labels = torch.full((16,), class_id, device=device, dtype=torch.long)

    images = sampler.sample(
        labels=labels, sampling_steps=50, guidance_scale=guidance_scale, eta=0.0
    )

    save_image(images, f"./generated_{class_name}.png", nrow=4)

    print("Generated:", class_name)


if __name__ == "__main__":
    generate(class_name="cat", guidance_scale=3.0)
