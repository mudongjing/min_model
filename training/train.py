import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from config import BATCH_SIZE, EMBEDDING_DATA_PATH, GRAD_ACCUM_STEPS, SEQ_LEN
from model.mini_transformer import MiniTransformer
from training.dataset import LanguageDataset

# 配置
# DATA_PATH = "./data/processed/tokens.pt"
SAVE_PATH = "./checkpoints/mini_transformer.pt"

# SEQ_LEN = 256
# BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 3e-4

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# 加载数据
data = torch.load(EMBEDDING_DATA_PATH, map_location="cpu", weights_only=True)

train_dataset = LanguageDataset(data["train"], SEQ_LEN)
val_dataset = LanguageDataset(data["val"], SEQ_LEN)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True
)

val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

# 创建模型
model = MiniTransformer(vocab_size=data["vocab_size"], max_seq_len=SEQ_LEN).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
total_steps = len(train_loader) * EPOCHS
warmup_steps = int(total_steps * 0.05)

scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps,
    num_cycles=0.5,
)


def evaluate():
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)

            loss = F.cross_entropy(
                logits.reshape(-1, data["vocab_size"]), y.reshape(-1), reduction="sum"
            )

            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()

    model.train()

    return total_loss / max(1, total_tokens)


history = []
best_val_loss = float("inf")
# 开始训练
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    total_tokens = 0
    optimizer.zero_grad(set_to_none=True)
    for step, (x, y) in enumerate(train_loader):
        x, y = x.to(device), y.to(device)

        logits = model(x)

        loss = F.cross_entropy(logits.reshape(-1, data["vocab_size"]), y.reshape(-1))

        # 缩放 Loss，避免累积后的梯度变成总和
        (loss / GRAD_ACCUM_STEPS).backward()
        if (step + 1) % GRAD_ACCUM_STEPS == 0:
            # 防止梯度过大
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        total_loss += loss.item() * y.numel()
        total_tokens += y.numel()

        if step % 100 == 0:
            print(f"Epoch {epoch + 1} Step {step} Loss {loss.item():.4f}")
    # Epoch 结束后，处理剩余的梯度
    remaining = len(train_loader) % GRAD_ACCUM_STEPS

    if remaining:
        # 将剩余梯度重新缩放为正确的平均值
        scale = GRAD_ACCUM_STEPS / remaining

        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(scale)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()
        scheduler.step()
        # optimizer.zero_grad(set_to_none=True)

    train_loss = total_loss / max(1, total_tokens)
    val_loss = evaluate()
    history.append(
        {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_ppl": math.exp(min(train_loss, 20)),
            "val_ppl": math.exp(min(val_loss, 20)),
        }
    )

    print(history[-1])

    # print(f"Epoch {epoch + 1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss

        torch.save(
            {
                "model": model.state_dict(),
                "vocab_size": data["vocab_size"],
                "config": {
                    "hidden_size": 256,
                    "num_layers": 4,
                    "num_heads": 4,
                    "intermediate_size": 1024,
                    "max_seq_len": SEQ_LEN,
                },
                "best_val_loss": best_val_loss,
            },
            SAVE_PATH,
        )

        print("Best model saved!")

print("Training completed!")
