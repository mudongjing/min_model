import torch

T = 1000

beta = torch.linspace(0.0001, 0.02, T)
alpha = 1.0 - beta
alpha_bar = torch.cumprod(alpha, dim=0)


# 已有训练好的噪声预测模型 model
@torch.no_grad()
def reverse_step(model, xt, t):
    a = alpha[t]
    ab = alpha_bar[t]
    b = beta[t]

    # 预测当前噪声
    eps = model(xt, t)

    # 计算反向均值
    mean = (xt - b / torch.sqrt(1 - ab) * eps) / torch.sqrt(a)

    # 后验方差
    ab_prev = alpha_bar[t - 1] if t > 0 else torch.tensor(1.0)

    variance = b * (1 - ab_prev) / (1 - ab)

    # 最后一步不再添加噪声
    if t == 0:
        return mean

    return mean + torch.sqrt(variance) * torch.randn_like(xt)
