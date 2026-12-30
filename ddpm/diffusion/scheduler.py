import torch
import torch.nn as nn


class DDPMScheduler(nn.Module):
    def __init__(self, timesteps=1000):
        super().__init__()

        self.timesteps = timesteps

        # 线性噪声调度
        beta = torch.linspace(1e-4, 0.02, timesteps)
        alpha = 1.0 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)

        # 前一个时间步的累计乘积
        alpha_bar_prev = torch.cat([torch.ones(1), alpha_bar[:-1]])

        # 后验方差
        posterior_variance = beta * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)

        # 注册为 buffer，随模块自动移动设备
        self.register_buffer("beta", beta)
        self.register_buffer("alpha", alpha)
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("alpha_bar_prev", alpha_bar_prev)
        self.register_buffer("posterior_variance", posterior_variance)

    def extract(self, values, t, x_shape):
        """
        按照每个样本的时间步提取系数，
        并扩展维度以适配图像张量。
        """
        out = values.gather(0, t)
        return out.reshape(t.shape[0], *([1] * (len(x_shape) - 1)))

    def add_noise(self, x0, t):
        noise = torch.randn_like(x0)

        a = self.extract(self.alpha_bar.sqrt(), t, x0.shape)
        b = self.extract((1.0 - self.alpha_bar).sqrt(), t, x0.shape)

        xt = a * x0 + b * noise

        return xt, noise

    @torch.no_grad()
    def step(self, model_output, t, sample):
        """
        单步反向采样。
        t 是当前时间步整数，整个 Batch 使用相同时间步。
        """
        beta_t = self.beta[t]
        alpha_t = self.alpha[t]
        alpha_bar_t = self.alpha_bar[t]

        # 计算反向分布均值
        mean = (
            sample - beta_t / torch.sqrt(1.0 - alpha_bar_t) * model_output
        ) / torch.sqrt(alpha_t)

        # 最后一步不再添加随机噪声
        if t == 0:
            return mean

        variance = self.posterior_variance[t]
        noise = torch.randn_like(sample)

        return mean + torch.sqrt(variance) * noise
