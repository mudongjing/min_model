# sft_train.py

import os

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from config import MODEL_NAME, SFT_EXTRACT_TRAIN_PATH, SFT_EXTRACT_VAL_PATH

from .sft_dataset import SFTDataset, create_collate_fn

# =========================
# 配置
# =========================

# MODEL_NAME = "Qwen/Qwen2.5-0.5B"
DEVICE = "mps"

EPOCHS = 3
BATCH_SIZE = 4
GRAD_ACCUM = 4

LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0

OUTPUT_DIR = "./outputs/sft_lora"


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

    model.train()

    return total_loss / max(steps, 1)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    collate_fn = create_collate_fn(tokenizer.pad_token_id)

    # 2. Dataset
    train_dataset = SFTDataset(SFT_EXTRACT_TRAIN_PATH, tokenizer)

    valid_dataset = SFTDataset(SFT_EXTRACT_VAL_PATH, tokenizer)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn
    )

    valid_loader = DataLoader(
        valid_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn
    )

    # 3. Base Model
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16).to(
        DEVICE
    )

    # 4. LoRA
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )

    model = get_peft_model(model, config)
    # model = model.to(torch.float16)
    model.print_trainable_parameters()

    # 检查 LoRA 参数精度
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(name, param.dtype)
            break

    # 5. Optimizer
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # 6. Scheduler
    updates_per_epoch = (len(train_loader) + GRAD_ACCUM - 1) // GRAD_ACCUM

    total_steps = updates_per_epoch * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)

    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # 7. Training
    best_valid_loss = float("inf")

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
                # 处理最后不足一个累积组的 Batch
                remainder = (step + 1) % GRAD_ACCUM

                if remainder != 0:
                    scale = GRAD_ACCUM / remainder

                    for param in model.parameters():
                        if param.grad is not None:
                            param.grad.mul_(scale)

                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if (step + 1) % 10 == 0:
                print(
                    f"Epoch {epoch + 1} "
                    f"Step {step + 1}/{len(train_loader)} "
                    f"Loss {loss.item():.4f}"
                )

        # 8. Evaluation
        train_loss = total_train_loss / len(train_loader)
        valid_loss = evaluate(model, valid_loader)

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS}"
            f"\nTrain Loss: {train_loss:.4f}"
            f"\nValid Loss: {valid_loss:.4f}"
        )

        # 9. Save best adapter
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss

            save_path = os.path.join(OUTPUT_DIR, "best_adapter")

            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)

            print("Best adapter saved.")

    print("Training finished.")


def test():
    ADAPTER_PATH = "./outputs/sft_lora/best_adapter"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16).to(
        "mps"
    )

    model = PeftModel.from_pretrained(model, ADAPTER_PATH)

    model.eval()

    messages = [
        {
            "role": "user",
            "content": (
                "从文本中提取公司名称、成立年份、国家和地点。"
                "只输出JSON，不要添加其他解释。\n\n"
                "文本：苹果公司于1976年在美国加利福尼亚州成立。"
            ),
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to("mps")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,  # <|endoftext|> 基座模型的停止符
            pad_token_id=tokenizer.pad_token_id,
        )

    result = outputs[0][inputs["input_ids"].shape[1] :]

    print(tokenizer.decode(result, skip_special_tokens=True))


if __name__ == "__main__":
    main()
    test()
