import torch
import torch.nn as nn

from .embedding import TokenEmbedding
from .transformer_block import TransformerBlock


class MiniTransformer(nn.Module):
    def __init__(
        self,
        vocab_size=16000,
        hidden_size=256,
        num_layers=4,
        num_heads=4,
        intermediate_size=1024,
        max_seq_len=256,
        dropout=0.0,
        attention_backend="sdpa",
    ):
        super().__init__()

        self.embedding = TokenEmbedding(vocab_size, hidden_size)
        self.attention_backend = attention_backend
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    intermediate_size=intermediate_size,
                    max_seq_len=max_seq_len,
                    dropout=dropout,
                    attention_backend=attention_backend,
                )
                for _ in range(num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids):
        x = self.embedding(input_ids)

        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        return logits


if __name__ == "__main__":
    model = MiniTransformer()

    input_ids = torch.randint(0, 16000, (2, 16))

    # 前向传播
    logits = model(input_ids)

    assert logits.shape == (2, 16, 16000)

    # 检查反向传播
    targets = torch.randint(0, 16000, (2, 16))

    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 16000), targets.reshape(-1)
    )

    loss.backward()

    assert model.embedding.embedding.weight.grad is not None
    assert model.layers[0].attention.q_proj.weight.grad is not None
    assert model.layers[-1].ffn.net[0].weight.grad is not None
    assert model.lm_head.weight.grad is not None

    print("Mini Transformer test passed!")
    print("Loss:", loss.item())
    total_params = sum(p.numel() for p in model.parameters())

    print(f"Parameters: {total_params:,}")
    print(f"Parameters (M): {total_params / 1e6:.2f}M")
