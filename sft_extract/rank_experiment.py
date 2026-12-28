import gc
import json
import os
import random
import time

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from config import (
    MODEL_NAME,
    SFT_EXTRACT_TRAIN_PATH,
    SFT_EXTRACT_VAL_PATH,
)

from .sft_dataset import SFTDataset, create_collate_fn

# =========================
# 实验配置
# =========================

DEVICE = "mps"

RANKS = [4, 8, 16, 32]

SEED = 42

EPOCHS = 3
BATCH_SIZE = 4
GRAD_ACCUM = 4

LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0

LORA_ALPHA_RATIO = 2
LORA_DROPOUT = 0.05

# 必须与上一轮正式实验保持一致
TARGET_MODULES = ["q_proj", "v_proj"]

OUTPUT_DIR = "./outputs/rank_experiments"


# =========================
# 随机种子
# =========================


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


# =========================
# LoRA 配置
# =========================


def build_lora_config(rank):
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=rank * LORA_ALPHA_RATIO,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        bias="none",
    )


# =========================
# 验证
# =========================


def evaluate(model, dataloader):
    model.eval()

    total_loss = 0.0
    steps = 0

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}

            outputs = model(**batch)

            total_loss += outputs.loss.item()
            steps += 1

    return total_loss / max(steps, 1)


# =========================
# 单组 Rank 实验
# =========================


def train_one_rank(rank, tokenizer, train_dataset, valid_dataset):
    print(f"\n{'=' * 50}")
    print(f"Starting Rank {rank}")
    print(f"{'=' * 50}")

    set_seed(SEED)

    rank_dir = os.path.join(OUTPUT_DIR, f"rank_{rank}")
    save_path = os.path.join(rank_dir, "best_adapter")

    os.makedirs(rank_dir, exist_ok=True)

    # 1. DataLoader
    generator = torch.Generator()
    generator.manual_seed(SEED)

    collate_fn = create_collate_fn(tokenizer.pad_token_id)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        generator=generator,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
    )

    # 2. 重新加载基础模型
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
    ).to(DEVICE)

    # 3. 注入 LoRA
    model = get_peft_model(
        model,
        build_lora_config(rank),
    )

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    total_params = sum(p.numel() for p in model.parameters())

    print(f"Rank: {rank}")
    print(f"Trainable params: {trainable_params:,}")
    print(f"Total params: {total_params:,}")
    print(f"Trainable ratio: {trainable_params / total_params:.4%}")

    # 4. Optimizer
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # 5. Scheduler
    updates_per_epoch = (len(train_loader) + GRAD_ACCUM - 1) // GRAD_ACCUM

    total_steps = updates_per_epoch * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # 6. Training
    best_valid_loss = float("inf")

    start_time = time.time()

    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()

        total_train_loss = 0.0

        for step, batch in enumerate(train_loader):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss

            total_train_loss += loss.item()

            (loss / GRAD_ACCUM).backward()

            is_last_batch = step + 1 == len(train_loader)

            should_update = (step + 1) % GRAD_ACCUM == 0 or is_last_batch

            if should_update:
                remainder = (step + 1) % GRAD_ACCUM

                if remainder != 0:
                    scale = GRAD_ACCUM / remainder

                    for param in model.parameters():
                        if param.grad is not None:
                            param.grad.mul_(scale)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    MAX_GRAD_NORM,
                )

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if (step + 1) % 10 == 0:
                print(
                    f"Rank {rank} "
                    f"Epoch {epoch + 1}/{EPOCHS} "
                    f"Step {step + 1}/{len(train_loader)} "
                    f"Loss {loss.item():.4f}"
                )

        # 7. Evaluation
        train_loss = total_train_loss / len(train_loader)

        valid_loss = evaluate(
            model,
            valid_loader,
        )

        print(
            f"\nRank {rank} "
            f"Epoch {epoch + 1}/{EPOCHS}"
            f"\nTrain Loss: {train_loss:.4f}"
            f"\nValid Loss: {valid_loss:.4f}"
        )

        # 8. 保存最佳 Adapter
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss

            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)

            print("Best adapter saved.")

    train_time = time.time() - start_time

    print(f"\nRank {rank} finished.")
    print(f"Best Valid Loss: {best_valid_loss:.4f}")
    print(f"Training Time: {train_time:.2f}s")

    result = {
        "rank": rank,
        "lora_alpha": rank * LORA_ALPHA_RATIO,
        "target_modules": TARGET_MODULES,
        "trainable_params": trainable_params,
        "trainable_ratio": trainable_params / total_params,
        "best_valid_loss": best_valid_loss,
        "train_time": train_time,
        "adapter_path": save_path,
    }

    # 9. 释放模型
    del optimizer
    del scheduler
    del model
    del train_loader
    del valid_loader

    gc.collect()

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return result


# =========================
# 实验入口
# =========================


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    set_seed(SEED)

    # Tokenizer 只加载一次
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Dataset 只加载一次
    train_dataset = SFTDataset(
        SFT_EXTRACT_TRAIN_PATH,
        tokenizer,
    )

    valid_dataset = SFTDataset(
        SFT_EXTRACT_VAL_PATH,
        tokenizer,
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Valid samples: {len(valid_dataset)}")

    results = []

    for rank in RANKS:
        result = train_one_rank(
            rank,
            tokenizer,
            train_dataset,
            valid_dataset,
        )

        results.append(result)

        # 每组结束立即保存
        summary_path = os.path.join(
            OUTPUT_DIR,
            "summary.json",
        )

        with open(
            summary_path,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                results,
                f,
                ensure_ascii=False,
                indent=2,
            )

    print("\n===== Rank Experiment Summary =====")

    for result in results:
        print(
            f"Rank={result['rank']} "
            f"Params={result['trainable_params']:,} "
            f"Valid Loss={result['best_valid_loss']:.4f} "
            f"Time={result['train_time']:.2f}s"
        )

    print(f"\nResults saved to: {OUTPUT_DIR}/summary.json")


if __name__ == "__main__":
    main()
