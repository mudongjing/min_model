# sft_dataset.py

import json

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from config import MODEL_NAME, SFT_EXTRACT_TRAIN_PATH

MAX_LENGTH = 512


class SFTDataset(Dataset):
    def __init__(self, data_path, tokenizer):
        self.tokenizer = tokenizer
        self.samples = []

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                self.samples.append(json.loads(line))

        self.encoded = [self.encode_example(sample) for sample in self.samples]

    def encode_example(self, sample):
        # 只编码用户输入，并生成 assistant 起始标记
        prompt_ids = self.tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": (sample["instruction"] + "\n\n" + sample["input"]),
                }
            ],
            tokenize=True,
            add_generation_prompt=True,
        )["input_ids"]

        # 从基座模型提取停止符：Qwen2.5-0.5B base 的停止符是 <|endoftext|>(151643)。
        # chat_template 默认在 assistant 结尾追加 <|im_end|>(151645)，那是 Instruct 版模型
        # 才引入的标记，base 模型对它先验趋近于 0，直接训练几乎学不会停止。
        # 因此这里不沿用模板的结束符，而是直接用基座模型熟知的 eos_token 作为
        # assistant 回答的结尾，让训练目标与基座自身的停止符对齐。
        eos_id = self.tokenizer.eos_token_id
        answer_ids = self.tokenizer.encode(sample["output"], add_special_tokens=False)
        full_ids = prompt_ids + answer_ids + [eos_id]

        # 确保用户输入部分确实是完整序列的前缀
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError("Chat Template 前缀不匹配")

        if len(full_ids) > MAX_LENGTH:
            raise ValueError(f"样本长度 {len(full_ids)} 超过 MAX_LENGTH")

        # 只对 assistant 回答计算损失
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]

        return {"input_ids": full_ids, "labels": labels}

    def __len__(self):
        return len(self.encoded)

    def __getitem__(self, index):
        return self.encoded[index]


def create_collate_fn(pad_token_id):
    def collate_fn(batch):
        max_len = max(len(x["input_ids"]) for x in batch)

        input_ids = []
        attention_mask = []
        labels = []

        for item in batch:
            pad_len = max_len - len(item["input_ids"])

            input_ids.append(item["input_ids"] + [pad_token_id] * pad_len)

            attention_mask.append([1] * len(item["input_ids"]) + [0] * pad_len)

            labels.append(item["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attention_mask),
            "labels": torch.tensor(labels),
        }

    return collate_fn


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = SFTDataset(SFT_EXTRACT_TRAIN_PATH, tokenizer)
    print("样本数量:", len(train_dataset))
    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=create_collate_fn(tokenizer.pad_token_id),
    )

    batch = next(iter(train_loader))

    print(batch["input_ids"].shape)
    print(batch["attention_mask"].shape)
    print(batch["labels"].shape)

    print("有效训练 Token 数量:", (batch["labels"] != -100).sum().item())

    # 取 batch 中第一条样本做解码演示
    first_input_ids = batch["input_ids"][0].tolist()
    first_labels = batch["labels"][0].tolist()

    print("\n解码完整输入:")
    print(tokenizer.decode(first_input_ids))

    print("\n解码实际训练目标:")
    target_ids = [token for token in first_labels if token != -100]
    print(tokenizer.decode(target_ids))
