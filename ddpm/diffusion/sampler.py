import torch


class DDPMSampler:
    def __init__(self, model, scheduler):
        self.model = model
        self.scheduler = scheduler

    @torch.no_grad()
    def sample(self, batch_size, image_shape=(3, 32, 32), device="cpu"):
        self.model.eval()

        # 从标准高斯噪声开始
        x = torch.randn(batch_size, *image_shape, device=device)

        timesteps = self.scheduler.timesteps

        # 从最后一个时间步反向执行
        for t in reversed(range(timesteps)):
            # 构造当前 batch 的时间步
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)

            # U-Net 预测噪声
            predicted_noise = self.model(x, t_batch)

            # 执行一次反向扩散
            x = self.scheduler.step(predicted_noise, t, x)

        # 将图像从 [-1, 1] 转换到 [0, 1]
        x = (x.clamp(-1, 1) + 1) / 2

        return x
