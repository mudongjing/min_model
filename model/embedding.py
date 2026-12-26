import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, hidden_size):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size, embedding_dim=hidden_size
        )

    def forward(self, input_ids):
        return self.embedding(input_ids)


if __name__ == "__main__":
    vocab_size = 16000
    hidden_size = 256

    model = TokenEmbedding(vocab_size, hidden_size)

    input_ids = torch.tensor([[101, 205, 308, 412, 516, 620, 724]])

    output = model(input_ids)

    print("Input:", input_ids.shape)
    print("Output:", output.shape)

    assert output.shape == (1, 7, 256)
    loss = output.sum()
    loss.backward()

    print(model.embedding.weight.grad.shape)
