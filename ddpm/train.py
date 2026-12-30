# train.py

import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from . import ddpm_config as config
from .diffusion.scheduler import DDPMScheduler
from .unet import DiffusionUNet


def load_data():
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    )

    dataset = datasets.CIFAR10(
        root=config.DATA_DIR, train=True, download=True, transform=transform
    )

    return DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        drop_last=True,
    )


def save_checkpoint(model, scheduler, optimizer, epoch, step, loss):
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    path = os.path.join(config.CHECKPOINT_DIR, "ddpm_latest.pt")

    torch.save(
        {
            "epoch": epoch,
            "step": step,
            "loss": loss,
            "model": model.state_dict(),
            "scheduler": scheduler.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        path,
    )


def train():
    device = torch.device(config.DEVICE)

    loader = load_data()

    model = DiffusionUNet(in_channels=3, base_channels=config.BASE_CHANNELS).to(device)

    scheduler = DDPMScheduler(timesteps=config.TIMESTEPS).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)

    global_step = 0

    for epoch in range(config.EPOCHS):
        model.train()
        total_loss = 0.0

        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            drop_mask = torch.rand(labels.shape[0], device=device) < 0.1
            labels[drop_mask] = 10

            batch_size = images.shape[0]

            # 每个样本随机选择一个扩散时间步
            t = torch.randint(0, config.TIMESTEPS, (batch_size,), device=device)

            # 前向扩散：生成带噪图像
            noisy_images, noise = scheduler.add_noise(images, t)

            # 预测噪声
            predicted_noise = model(noisy_images, t, labels=labels)

            # 计算噪声预测误差
            loss = F.mse_loss(predicted_noise, noise)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            global_step += 1

        avg_loss = total_loss / len(loader)

        print(f"Epoch [{epoch + 1}/{config.EPOCHS}] Loss: {avg_loss:.6f}")

        if (epoch + 1) % config.SAVE_EVERY == 0:
            save_checkpoint(
                model, scheduler, optimizer, epoch + 1, global_step, avg_loss
            )

    save_checkpoint(model, scheduler, optimizer, config.EPOCHS, global_step, avg_loss)


if __name__ == "__main__":
    train()
