import torch


class CFGSampler:
    def __init__(self, model, scheduler):
        self.model = model
        self.scheduler = scheduler

    @torch.no_grad()
    def sample(
        self,
        labels,
        image_shape=(3, 32, 32),
        sampling_steps=50,
        guidance_scale=3.0,
        eta=0.0,
    ):
        self.model.eval()

        device = labels.device
        batch_size = labels.shape[0]

        total_steps = self.scheduler.timesteps

        timesteps = torch.linspace(
            total_steps - 1, 0, sampling_steps, device=device
        ).long()

        x = torch.randn(batch_size, *image_shape, device=device)

        null_labels = torch.full_like(labels, 10)

        alpha_bar = self.scheduler.alpha_bar

        for i, t in enumerate(timesteps):
            t_value = t.item()

            if i + 1 < len(timesteps):
                prev_t = timesteps[i + 1].item()
                alpha_bar_prev = alpha_bar[prev_t]
            else:
                alpha_bar_prev = torch.ones((), device=device)

            alpha_bar_t = alpha_bar[t_value]

            t_batch = torch.full(
                (batch_size,), t_value, device=device, dtype=torch.long
            )

            # 无条件预测
            noise_uncond = self.model(x, t_batch, null_labels)

            # 有条件预测
            noise_cond = self.model(x, t_batch, labels)

            # CFG 组合
            predicted_noise = noise_uncond + guidance_scale * (
                noise_cond - noise_uncond
            )

            # 估计原始图像
            pred_x0 = (x - torch.sqrt(1 - alpha_bar_t) * predicted_noise) / torch.sqrt(
                alpha_bar_t
            )

            sigma = eta * torch.sqrt(
                ((1 - alpha_bar_prev) / (1 - alpha_bar_t))
                * (1 - alpha_bar_t / alpha_bar_prev)
            )

            direction_scale = torch.sqrt(
                torch.clamp(1 - alpha_bar_prev - sigma**2, min=0.0)
            )

            x = torch.sqrt(alpha_bar_prev) * pred_x0 + direction_scale * predicted_noise

            if eta > 0 and i + 1 < len(timesteps):
                x = x + sigma * torch.randn_like(x)

        return (x.clamp(-1, 1) + 1) / 2
