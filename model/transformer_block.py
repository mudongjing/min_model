import torch
import torch.nn as nn

from .feed_forward import FeedForward
from .multi_head_attention import MultiHeadAttention
from .rms_norm import RMSNorm


class TransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_size=256,
        num_heads=4,
        intermediate_size=1024,
        max_seq_len=256,
        dropout=0.0,
        attention_backend="sdpa",
    ):
        super().__init__()

        self.attn_norm = RMSNorm(hidden_size)
        self.attention = MultiHeadAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            dropout=dropout,
            attention_backend=attention_backend,
        )

        self.ffn_norm = RMSNorm(hidden_size)
        self.ffn = FeedForward(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dropout=dropout,
        )

    def forward(self, x):
        # Attention 子层
        attn_output, _ = self.attention(self.attn_norm(x))
        x = x + attn_output

        # FFN 子层
        ffn_output = self.ffn(self.ffn_norm(x))
        x = x + ffn_output

        return x


if __name__ == "__main__":
    model = TransformerBlock(
        hidden_size=256, num_heads=4, intermediate_size=1024, max_seq_len=256
    )

    x = torch.randn(2, 7, 256, requires_grad=True)

    # 前向传播
    output = model(x)

    assert output.shape == (2, 7, 256)

    # 反向传播
    loss = output.square().mean()
    loss.backward()

    # 检查梯度
    assert x.grad is not None
    assert model.attention.q_proj.weight.grad is not None
    assert model.ffn.net[0].weight.grad is not None

    print("Transformer Block test passed!")
