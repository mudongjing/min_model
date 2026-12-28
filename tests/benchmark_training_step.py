import time

import torch
import torch.nn as nn

from config import BATCH_SIZE, SEQ_LEN
from model.mini_transformer import MiniTransformer

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# BATCH_SIZE = 4
# SEQ_LEN = 256
WARMUP = 5
REPEATS = 30

model = MiniTransformer().to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
criterion = nn.CrossEntropyLoss()

x = torch.randint(0, 16000, (BATCH_SIZE, SEQ_LEN), device=DEVICE)
y = torch.randint(0, 16000, (BATCH_SIZE, SEQ_LEN), device=DEVICE)


def train_step():
    optimizer.zero_grad(set_to_none=True)

    logits = model(x)

    loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

    loss.backward()
    optimizer.step()


# Warmup
model.train()

for _ in range(WARMUP):
    train_step()

if DEVICE == "mps":
    torch.mps.synchronize()

start = time.perf_counter()

for _ in range(REPEATS):
    train_step()

if DEVICE == "mps":
    torch.mps.synchronize()

elapsed = time.perf_counter() - start

tokens = BATCH_SIZE * SEQ_LEN * REPEATS

print("Device:", DEVICE)
print(f"Average step: {elapsed / REPEATS * 1000:.2f} ms")
print(f"Throughput: {tokens / elapsed:.2f} tokens/s")
