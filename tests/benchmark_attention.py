import time

import torch

from model.multi_head_attention import MultiHeadAttention

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

BATCH_SIZE = 2
HIDDEN_SIZE = 256
NUM_HEADS = 4

SEQ_LENGTHS = [256, 512, 1024, 2048]
WARMUP = 5
REPEATS = 20


def benchmark(backend, seq_len):
    model = MultiHeadAttention(
        hidden_size=HIDDEN_SIZE,
        num_heads=NUM_HEADS,
        dropout=0.0,
        attention_backend=backend,
    ).to(DEVICE)

    x = torch.randn(BATCH_SIZE, seq_len, HIDDEN_SIZE, device=DEVICE, requires_grad=True)

    model.train()

    def step():
        model.zero_grad(set_to_none=True)
        if x.grad is not None:
            x.grad = None

        output, _ = model(x)
        output.square().mean().backward()

    for _ in range(WARMUP):
        step()

    if DEVICE == "mps":
        torch.mps.synchronize()

    start = time.perf_counter()

    for _ in range(REPEATS):
        step()

    if DEVICE == "mps":
        torch.mps.synchronize()

    return (time.perf_counter() - start) / REPEATS * 1000


print("Device:", DEVICE)
print("单位：ms/step（Forward + Backward）")

for seq_len in SEQ_LENGTHS:
    eager_time = benchmark("eager", seq_len)
    sdpa_time = benchmark("sdpa", seq_len)

    print(
        f"Seq={seq_len:4d} | "
        f"Eager={eager_time:8.2f} ms | "
        f"SDPA={sdpa_time:8.2f} ms | "
        f"Speedup={eager_time / sdpa_time:.2f}x"
    )
