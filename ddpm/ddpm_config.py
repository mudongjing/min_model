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

BATCH_SIZE = 8
EPOCHS = 1
LEARNING_RATE = 2e-4

TIMESTEPS = 1000
BASE_CHANNELS = 32

SAVE_EVERY = 5
