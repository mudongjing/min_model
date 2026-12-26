import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.dropout = dropout

    def forward(self, q, k, v, causal=True):
        # q, k, v: [B, H, S, D]

        head_dim = q.shape[-1]

        # 计算 Query 和 Key 的匹配分数
        scores = torch.matmul(q, k.transpose(-2, -1)) / (head_dim**0.5)

        # 添加因果掩码
        if causal:
            seq_len = q.shape[-2]

            mask = torch.triu(
                torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool),
                diagonal=1,
            )

            scores = scores.masked_fill(mask, float("-inf"))

        # 计算注意力权重
        weights = F.softmax(scores, dim=-1)

        weights = F.dropout(weights, p=self.dropout, training=self.training)

        # 对 Value 进行加权求和
        output = torch.matmul(weights, v)

        return output, weights


if __name__ == "__main__":
    batch_size = 2
    num_heads = 4
    seq_len = 7
    head_dim = 64

    attention = ScaledDotProductAttention()

    q = torch.randn(batch_size, num_heads, seq_len, head_dim)

    k = torch.randn_like(q)
    v = torch.randn_like(q)

    output, weights = attention(q, k, v)

    print("Output:", output.shape)
    print("Weights:", weights.shape)

    assert output.shape == q.shape

    assert weights.shape == (batch_size, num_heads, seq_len, seq_len)

    # 检查每个位置的权重之和是否为 1
    assert torch.allclose(
        weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)), atol=1e-5
    )

    # 检查未来位置的权重是否为 0
    upper = torch.triu(weights, diagonal=1)

    assert torch.allclose(upper, torch.zeros_like(upper), atol=1e-7)

    print("Attention test passed!")
