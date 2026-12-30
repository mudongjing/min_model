import torch

from .attention import Attention
from .transformer import SpatialTransformerBlock


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    # 测试 Attention
    x = torch.randn(2, 256, 320, device=device)
    context = torch.randn(2, 77, 768, device=device)

    mask = torch.ones(2, 77, device=device, dtype=torch.bool)
    mask[:, 70:] = False

    attention = Attention(
        query_dim=320,
        context_dim=768,
        heads=8,
        head_dim=40,
    ).to(device)

    output = attention(
        x,
        context=context,
        attention_mask=mask,
    )

    print("Attention:", output.shape)

    # 测试 Spatial Transformer
    feature = torch.randn(2, 320, 16, 16, device=device)

    transformer = SpatialTransformerBlock(
        channels=320,
        context_dim=768,
        heads=8,
        head_dim=40,
    ).to(device)

    result = transformer(
        feature,
        context,
        mask,
    )

    print("Transformer:", result.shape)

    # 测试梯度
    loss = result.square().mean()
    loss.backward()

    print(
        "Gradient:",
        transformer.cross_attn.to_q.weight.grad is not None,
    )


if __name__ == "__main__":
    main()
