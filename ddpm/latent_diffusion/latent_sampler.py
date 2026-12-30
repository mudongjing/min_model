import torch


class LatentDDPMSampler:
    def __init__(self, model, vae, scheduler, scaling_factor, device):
        self.model = model
        self.vae = vae
        self.scheduler = scheduler
        self.scaling_factor = scaling_factor
        self.device = device

    @torch.no_grad()
    def sample(self, batch_size=16, latent_channels=4, latent_size=4):
        self.model.eval()
        self.vae.eval()

        # 1. 初始化随机潜变量
        z = torch.randn(
            batch_size, latent_channels, latent_size, latent_size, device=self.device
        )

        # 2. 反向扩散
        for t in reversed(range(self.scheduler.timesteps)):
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)

            predicted_noise = self.model(z, t_batch)

            z = self.scheduler.step(predicted_noise, t, z)

        # 3. 恢复 VAE 潜变量尺度
        z = z / self.scaling_factor

        # 4. VAE Decoder 解码
        images = self.vae.decoder(z)

        # 5. 转换为 [0, 1]
        images = (images.clamp(-1, 1) + 1) / 2

        return images
