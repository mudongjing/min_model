import torch

from model.mini_transformer import MiniTransformer
from training.checkpoint import load_checkpoint, save_checkpoint

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

CONFIG = {
    "vocab_size": 16000,
    "hidden_size": 256,
    "num_layers": 4,
    "num_heads": 4,
    "intermediate_size": 1024,
    "max_seq_len": 256,
    "attention_backend": "sdpa",
}

# 创建模型
model = MiniTransformer(**CONFIG).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

# 模拟一次训练
x = torch.randint(0, 16000, (2, 64)).to(DEVICE)
y = torch.randint(0, 16000, (2, 64)).to(DEVICE)

loss = torch.nn.functional.cross_entropy(model(x).reshape(-1, 16000), y.reshape(-1))

loss.backward()
optimizer.step()

# 保存前的模型输出
model.eval()
with torch.no_grad():
    expected = model(x)

# 保存
save_checkpoint(model, optimizer, "checkpoints/test.pt", step=100, config=CONFIG)

# 创建一个全新的模型和优化器
restored_model = MiniTransformer(**CONFIG).to(DEVICE)
restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=3e-4)

# 恢复
step, config = load_checkpoint(
    restored_model, restored_optimizer, "checkpoints/test.pt", DEVICE
)

restored_model.eval()
with torch.no_grad():
    actual = restored_model(x)

print("恢复步数:", step)
print("输出一致:", torch.allclose(expected, actual))
print("最大误差:", (expected - actual).abs().max().item())
