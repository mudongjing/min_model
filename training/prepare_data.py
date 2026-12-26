import os

import torch
from tokenizers import Tokenizer

from config import DATA_PATH, TEST_PATH, TRAIN_USED_RATIO

TOKENIZER_PATH = "./tokenizer/tokenizer.json"
SAVE_PATH = "./data/processed/tokens.pt"

tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

eos_id = tokenizer.token_to_id("[EOS]")

with open(DATA_PATH, "r", encoding="utf-8") as f:
    train_texts = [line.strip() for line in f if line.strip()]
with open(TEST_PATH, "r", encoding="utf-8") as f:
    test_texts = [line.strip() for line in f if line.strip()]

# 按文档划分训练集和验证集
# val_texts = texts[split:]


def encode_texts(texts):
    ids = []

    for text in texts:
        ids.extend(tokenizer.encode(text).ids)
        ids.append(eos_id)

    return torch.tensor(ids, dtype=torch.long)


split = int(len(train_texts) * TRAIN_USED_RATIO)
train_ids = encode_texts(train_texts[:split])
test_ids = encode_texts(test_texts)

os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

torch.save(
    {"train": train_ids, "val": test_ids, "vocab_size": tokenizer.get_vocab_size()},
    SAVE_PATH,
)

print("Training tokens:", len(train_ids))
print("Validation tokens:", len(test_ids))
print("Vocabulary size:", tokenizer.get_vocab_size())
