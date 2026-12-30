import torch

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

DATA_DIR = "./data"
CHECKPOINT_DIR = "./checkpoints"
OUTPUT_DIR = "./outputs"

BATCH_SIZE = 32
EPOCHS = 50
LR = 2e-4

LATENT_DIM = 256
LATENT_CHANNELS = 4
BETA = 1.0

SAVE_EVERY = 50
