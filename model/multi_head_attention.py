import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import ScaledDotProductAttention
from .rope import RoPE


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        hidden_size=256,
        num_heads=4,
        max_seq_len=256,
        dropout=0.0,
        attention_backend="eager",
    ):
        super().__init__()

        assert hidden_size % num_heads == 0
        assert attention_backend in ("eager", "sdpa")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.attention_backend = attention_backend

        # Q、K、V 投影
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)

        # 位置编码
        self.rope = RoPE(self.head_dim, max_seq_len=max_seq_len)

        # Attention 计算
        self.attention = ScaledDotProductAttention(dropout=dropout)

        # 多头合并后的输出投影
        self.o_proj = nn.Linear(hidden_size, hidden_size)

        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        batch, seq_len, _ = x.shape

        x = x.view(batch, seq_len, self.num_heads, self.head_dim)

        return x.transpose(1, 2)

    def merge_heads(self, x):
        batch, heads, seq_len, head_dim = x.shape

        x = x.transpose(1, 2).contiguous()

        return x.view(batch, seq_len, heads * head_dim)

    def forward(self, x):
        # x: [B, S, D]

        q = self.split_heads(self.q_proj(x))
        k = self.split_heads(self.k_proj(x))
        v = self.split_heads(self.v_proj(x))

        # 对 Q、K 进行旋转位置编码
        q, k = self.rope(q, k)

        # 计算多头 Attention
        if self.attention_backend == "eager":
            output, weights = self.attention(q, k, v)
        else:
            output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=True,
                dropout_p=(self.attention.dropout if self.training else 0.0),
            )
            weights = None

        # 合并多个 Head
        output = self.merge_heads(output)

        # 输出投影
        output = self.o_proj(output)

        output = self.dropout(output)

        return output, weights


if __name__ == "__main__":
    model = MultiHeadAttention(hidden_size=256, num_heads=4, max_seq_len=256)

    x = torch.randn(2, 7, 256)

    output, weights = model(x)

    print("Input:", x.shape)
    print("Output:", output.shape)
    print("Weights:", weights.shape)

    assert output.shape == (2, 7, 256)
    assert weights.shape == (2, 4, 7, 7)

    # 检查因果掩码
    upper = torch.triu(weights, diagonal=1)

    assert torch.allclose(upper, torch.zeros_like(upper), atol=1e-7)

    # 检查梯度
    loss = output.square().mean()
    loss.backward()

    assert model.q_proj.weight.grad is not None
    assert model.k_proj.weight.grad is not None
    assert model.v_proj.weight.grad is not None
    assert model.o_proj.weight.grad is not None

    print("Multi-Head Attention test passed!")
