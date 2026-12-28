import torch
import torch.nn as nn

from model.mini_transformer import MiniTransformer

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

BATCH_SIZE = 32
SEQ_LEN = 64
STEPS = 500
LR = 3e-4

# 固定随机数据
# torch.manual_seed(42)
data = torch.arange(SEQ_LEN + 1).repeat(BATCH_SIZE, 1) % 100

x = data[:, :-1].to(DEVICE)
y = data[:, 1:].to(DEVICE)

model = MiniTransformer(
    vocab_size=16000,
    hidden_size=256,
    num_layers=4,
    num_heads=4,
    intermediate_size=1024,
    max_seq_len=256,
    attention_backend="sdpa",
).to(DEVICE)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

for step in range(STEPS):
    model.train()

    logits = model(x)

    loss = criterion(logits.reshape(-1, 16000), y.reshape(-1))

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % 50 == 0:
        print(f"Step {step:3d} | Loss: {loss.item():.4f}")
