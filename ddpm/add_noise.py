import torch

# 扩散参数
T = 1000
beta = torch.linspace(0.0001, 0.02, T)
alpha = 1.0 - beta

# 累积乘积
alpha_bar = torch.cumprod(alpha, dim=0)


def add_noise(x0, t):
    noise = torch.randn_like(x0)

    a = alpha_bar[t].view(-1, 1, 1, 1)

    xt = torch.sqrt(a) * x0 + torch.sqrt(1 - a) * noise

    return xt, noise


if __name__ == "__main__":
    x0 = torch.randn(1, 3, 28, 28)
    t = torch.tensor(100)
    xt, noise = add_noise(x0, t)
    print(xt.shape)
    print(noise.shape)
