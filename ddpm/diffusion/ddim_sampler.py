import torch


class DDIMSampler:
    def __init__(self, model, scheduler):
        self.model = model
        self.scheduler = scheduler

    @torch.no_grad()
    def sample(
        self,
        batch_size,
        image_shape=(3, 32, 32),
        device="cpu",
        sampling_steps=50,
        eta=0.0,
    ):
        self.model.eval()

        total_steps = self.scheduler.timesteps

        if not 1 <= sampling_steps <= total_steps:
            raise ValueError("Invalid sampling_steps")

        if eta < 0:
            raise ValueError("eta must be non-negative")

        # 生成均匀分布的反向时间步
        timesteps = torch.linspace(
            total_steps - 1, 0, sampling_steps, device=device
        ).long()

        # 从标准高斯噪声开始
        x = torch.randn(batch_size, *image_shape, device=device)

        alpha_bar = self.scheduler.alpha_bar

        for i, t in enumerate(timesteps):
            # 当前时间步
            t_value = t.item()

            # 下一个更早的时间步
            if i + 1 < len(timesteps):
                prev_t = timesteps[i + 1].item()
                alpha_bar_prev = alpha_bar[prev_t]
            else:
                # 最终目标是 x_0，令 alpha_bar_prev = 1
                alpha_bar_prev = torch.ones((), device=device)

            alpha_bar_t = alpha_bar[t_value]

            t_batch = torch.full(
                (batch_size,), t_value, device=device, dtype=torch.long
            )

            # 预测噪声
            predicted_noise = self.model(x, t_batch)

            # 估计原始图像 x_0
            pred_x0 = (x - torch.sqrt(1 - alpha_bar_t) * predicted_noise) / torch.sqrt(
                alpha_bar_t
            )

            # 计算随机噪声系数
            sigma = eta * torch.sqrt(
                ((1 - alpha_bar_prev) / (1 - alpha_bar_t))
                * (1 - alpha_bar_t / alpha_bar_prev)
            )

            # 防止浮点误差造成负数
            direction_scale = torch.sqrt(
                torch.clamp(1 - alpha_bar_prev - sigma**2, min=0.0)
            )

            # DDIM 更新
            x = torch.sqrt(alpha_bar_prev) * pred_x0 + direction_scale * predicted_noise

            # eta > 0 时加入随机噪声
            if eta > 0 and i + 1 < len(timesteps):
                x = x + sigma * torch.randn_like(x)

        return (x.clamp(-1, 1) + 1) / 2
