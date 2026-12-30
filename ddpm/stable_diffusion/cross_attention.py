import math

import torch
import torch.nn as nn


class CrossAttention(nn.Module):
    def __init__(
        self,
        query_dim,
        context_dim,
        heads=8,
        head_dim=40,
    ):
        super().__init__()

        self.heads = heads
        self.head_dim = head_dim
        self.inner_dim = heads * head_dim

        self.to_q = nn.Linear(query_dim, self.inner_dim)
        self.to_k = nn.Linear(context_dim, self.inner_dim)
        self.to_v = nn.Linear(context_dim, self.inner_dim)

        self.to_out = nn.Linear(self.inner_dim, query_dim)

    def split_heads(self, x):
        B, N, D = x.shape

        x = x.reshape(B, N, self.heads, self.head_dim)

        return x.transpose(1, 2)

    def forward(self, x, context):
        # x: [B, C, H, W]
        # context: [B, L, D_text]

        B, C, H, W = x.shape

        # 视觉特征展平
        x = x.flatten(2).transpose(1, 2)
        # [B, H*W, C]

        # 生成 Q、K、V
        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)

        # 多头拆分
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        # Attention
        scores = torch.matmul(q, k.transpose(-2, -1))

        scores = scores / math.sqrt(self.head_dim)

        attn = torch.softmax(scores, dim=-1)

        out = torch.matmul(attn, v)

        # 合并 Head
        out = out.transpose(1, 2).contiguous()

        out = out.reshape(B, H * W, self.inner_dim)

        # 输出投影
        out = self.to_out(out)

        # 恢复空间形状
        out = out.transpose(1, 2).reshape(B, C, H, W)

        return out
