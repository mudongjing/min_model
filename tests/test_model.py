import torch

from model.mini_transformer import MiniTransformer

model = MiniTransformer(
    vocab_size=16000,
    hidden_size=256,
    num_layers=4,
    num_heads=4,
    intermediate_size=1024,
    max_seq_len=256,
    attention_backend="sdpa",
)

device = "mps" if torch.backends.mps.is_available() else "cpu"
model = model.to(device)

input_ids = torch.randint(0, 16000, (2, 64)).to(device)

logits = model(input_ids)

print("输出形状:", logits.shape)

loss = logits.mean()
loss.backward()

print("梯度检查:", model.embedding.embedding.weight.grad is not None)

params = sum(p.numel() for p in model.parameters())
print(f"参数量: {params:,}")
