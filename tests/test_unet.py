import torch
import torch.nn.functional as F

from ddpm.diffusion.scheduler import DDPMScheduler
from ddpm.unet import DiffusionUNet

device = "mps" if torch.backends.mps.is_available() else "cpu"

model = DiffusionUNet().to(device)
scheduler = DDPMScheduler(1000).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)

# 模拟一批图像
x0 = torch.randn(4, 3, 32, 32, device=device)

# 随机选择时间步
t = torch.randint(0, 1000, (4,), device=device)

# 前向加噪
xt, noise = scheduler.add_noise(x0, t)

# U-Net 预测噪声
pred_noise = model(xt, t)

# 计算损失
loss = F.mse_loss(pred_noise, noise)

# 更新模型
optimizer.zero_grad()
loss.backward()
optimizer.step()

print("Loss:", loss.item())
