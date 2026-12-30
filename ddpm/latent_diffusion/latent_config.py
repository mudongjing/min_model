import torch

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

DATA_DIR = "./data"
VAE_CHECKPOINT = "./checkpoints/vae_50.pt"
CHECKPOINT_DIR = "./checkpoints/diffusion"

BATCH_SIZE = 64
EPOCHS = 50
LR = 2e-4

TIMESTEPS = 1000
BASE_CHANNELS = 64
LATENT_CHANNELS = 4

# 必须替换为上一课实际测量得到的数值
SCALING_FACTOR = 1.0

SAVE_EVERY = 5
