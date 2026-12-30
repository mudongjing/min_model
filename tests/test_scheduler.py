import torch

from ddpm.diffusion.scheduler import DDPMScheduler

device = "mps" if torch.backends.mps.is_available() else "cpu"

scheduler = DDPMScheduler(timesteps=1000).to(device)

x0 = torch.randn(4, 3, 32, 32, device=device)

t = torch.tensor([10, 200, 500, 900], device=device)

xt, noise = scheduler.add_noise(x0, t)

print("x0:", x0.shape)
print("xt:", xt.shape)
print("noise:", noise.shape)

print("alpha_bar:", scheduler.alpha_bar[t])

# 检查累计保留系数是否递减
assert torch.all(scheduler.alpha_bar[1:] < scheduler.alpha_bar[:-1])


# 检查加噪前后形状
assert xt.shape == x0.shape
assert noise.shape == x0.shape

print("Scheduler test passed.")
