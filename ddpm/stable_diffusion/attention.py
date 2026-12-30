import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(
        self,
        query_dim,
        context_dim=None,
        heads=8,
        head_dim=40,
    ):
        super().__init__()

        self.heads = heads
        self.head_dim = head_dim
        self.inner_dim = heads * head_dim

        context_dim = context_dim or query_dim

        self.to_q = nn.Linear(query_dim, self.inner_dim)
        self.to_k = nn.Linear(context_dim, self.inner_dim)
        self.to_v = nn.Linear(context_dim, self.inner_dim)

        self.to_out = nn.Linear(self.inner_dim, query_dim)

    def split_heads(self, x):
        B, N, D = x.shape

        x = x.reshape(B, N, self.heads, self.head_dim)

        return x.transpose(1, 2)

    def forward(
        self,
        x,
        context=None,
        attention_mask=None,
    ):
        # Self-Attention: context=None
        # Cross-Attention: context=text_hidden_states

        if context is None:
            context = x

        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)

        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        # attention_mask:
        # [B, context_length]
        # True 表示有效 Token

        if attention_mask is not None:
            attention_mask = attention_mask[:, None, None, :].bool()

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attention_mask,
        )

        # 合并 Heads
        out = out.transpose(1, 2).contiguous()

        B, N, _, _ = out.shape

        out = out.reshape(B, N, self.inner_dim)

        return self.to_out(out)
