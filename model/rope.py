import torch
import torch.nn as nn


class RoPE(nn.Module):
    def __init__(self, head_dim, max_seq_len=256, base=10000):
        super().__init__()

        assert head_dim % 2 == 0

        # 计算每组二维向量对应的旋转频率
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))

        # 计算所有位置的旋转角度
        positions = torch.arange(max_seq_len).float()
        angles = torch.outer(positions, inv_freq)

        self.register_buffer("cos", angles.cos())
        self.register_buffer("sin", angles.sin())

    def forward(self, q, k):
        seq_len = q.shape[-2]

        cos = self.cos[:seq_len].to(q.dtype)[None, None, :, :]
        sin = self.sin[:seq_len].to(q.dtype)[None, None, :, :]

        def rotate(x):
            # 将相邻维度组成二维向量
            x = x.reshape(*x.shape[:-1], -1, 2)

            x1 = x[..., 0]
            x2 = x[..., 1]

            # 二维旋转
            cos_x = cos
            sin_x = sin

            out1 = x1 * cos_x - x2 * sin_x
            out2 = x1 * sin_x + x2 * cos_x

            return torch.stack((out1, out2), dim=-1).flatten(-2)

        return rotate(q), rotate(k)


if __name__ == "__main__":
    batch_size = 2
    num_heads = 4
    seq_len = 7
    head_dim = 64

    rope = RoPE(head_dim, max_seq_len=256)

    q = torch.randn(batch_size, num_heads, seq_len, head_dim)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim)

    q_rot, k_rot = rope(q, k)

    print("Q:", q_rot.shape)
    print("K:", k_rot.shape)

    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape

    # 旋转不改变向量长度
    assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5)

    print("RoPE test passed!")
