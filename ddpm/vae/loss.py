import torch
import torch.nn.functional as F


def vae_loss(reconstruction, x, mu, logvar, beta=1.0):
    # 图像重建损失
    recon_loss = F.mse_loss(reconstruction, x, reduction="sum") / x.shape[0]

    # KL Divergence
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.shape[0]

    total_loss = recon_loss + beta * kl_loss

    return total_loss, recon_loss, kl_loss
