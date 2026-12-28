import time

import torch
from torch.utils.data import DataLoader

from config import EMBEDDING_DATA_PATH, SEQ_LEN
from training.dataset import LanguageDataset

# 替换成项目中实际创建的 dataset
# dataset = LanguageDataset(token_ids, seq_len=256)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
BATCH_SIZE = 16
WORKERS = [0, 2, 4]

# 加载数据
data = torch.load(EMBEDDING_DATA_PATH, map_location="cpu", weights_only=True)

dataset = LanguageDataset(data["train"], SEQ_LEN)


def benchmark(num_workers):
    kwargs = {
        "dataset": dataset,
        "batch_size": BATCH_SIZE,
        "shuffle": True,
        "num_workers": num_workers,
        "pin_memory": False,
    }

    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2

    loader = DataLoader(**kwargs)

    # 预热
    for i, (x, y) in enumerate(loader):
        if i >= 2:
            break

    start = time.perf_counter()
    total_batches = 0

    for x, y in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        total_batches += 1

    if DEVICE == "mps":
        torch.mps.synchronize()

    elapsed = time.perf_counter() - start

    return elapsed, total_batches


if __name__ == "__main__":
    print("Device:", DEVICE)

    for workers in WORKERS:
        elapsed, batches = benchmark(workers)

        print(
            f"Workers={workers} | "
            f"Time={elapsed:.3f}s | "
            f"Batches={batches} | "
            f"Throughput={batches / elapsed:.2f} batches/s"
        )
