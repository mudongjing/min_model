import torch

from model.multi_head_attention import MultiHeadAttention

torch.manual_seed(42)

eager = MultiHeadAttention(dropout=0.0, attention_backend="eager")

sdpa = MultiHeadAttention(dropout=0.0, attention_backend="sdpa")

# 复制相同参数
sdpa.load_state_dict(eager.state_dict())

x1 = torch.randn(2, 32, 256, requires_grad=True)
x2 = x1.detach().clone().requires_grad_(True)

y1, weights = eager(x1)
y2, _ = sdpa(x2)

torch.testing.assert_close(y1, y2, atol=1e-5, rtol=1e-4)

y2.sum().backward()

assert x2.grad is not None

print("Attention 后端一致性测试通过")
print(y1.shape)
