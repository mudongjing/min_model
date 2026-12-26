import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()

        self.eps = eps

        # 可学习的缩放参数（等价于 LayerNorm 中的 gamma）
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x):
        # RMS(x) = sqrt(mean(x^2))，只缩放不减去均值
        rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().add(self.eps)

        return x / rms * self.weight
