import json

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import MODEL_NAME, SFT_EXTRACT_TEST_PATH

from .sft_dataset import SFTDataset

# MODEL_NAME = "Qwen/Qwen2.5-0.5B"
ADAPTER_PATH = "./outputs/sft_lora/best_adapter"
TEST_PATH = SFT_EXTRACT_TEST_PATH
ERROR_PATH = "./data/sft_extract/errors.jsonl"

DEVICE = "mps"
FIELDS = ["company", "year", "country", "location"]


def generate(model, tokenizer, sample):
    messages = [
        {"role": "user", "content": (sample["instruction"] + "\n\n" + sample["input"])}
    ]

    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,  # <|endoftext|> 基座模型的停止符
            pad_token_id=tokenizer.pad_token_id,
        )

    result = outputs[0][inputs["input_ids"].shape[1] :]

    return tokenizer.decode(result, skip_special_tokens=True).strip()


def evaluate(model, tokenizer, samples, save_errors=False, rank=""):
    valid_json = 0
    valid_schema = 0
    exact_match = 0

    correct_fields = 0
    total_fields = 0
    errors = []

    for sample in samples:
        prediction = generate(model, tokenizer, sample)
        # print(prediction)
        expected = json.loads(sample["output"])

        try:
            actual = json.loads(prediction)
            valid_json += 1
        except json.JSONDecodeError:
            actual = {}

        schema_ok = (
            isinstance(actual, dict)
            and set(actual.keys()) == set(FIELDS)
            and all(isinstance(actual[k], str) for k in FIELDS)
        )

        if schema_ok:
            valid_schema += 1

        if actual == expected:
            exact_match += 1

        wrong_fields = []
        for field in FIELDS:
            total_fields += 1

            if actual.get(field) == expected.get(field):
                correct_fields += 1
            else:
                if save_errors:
                    wrong_fields.append(field)
        if wrong_fields and save_errors:
            errors.append(
                {
                    "input": sample["input"],
                    "expected": expected,
                    "predicted": actual,
                    "wrong_fields": wrong_fields,
                    "error_count": len(wrong_fields),
                }
            )
    if save_errors:
        with open(
            f"./data/sft_extract/errors_{rank}.jsonl", "w", encoding="utf-8"
        ) as f:
            for item in errors:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    n = len(samples)

    return {
        "JSON Valid Rate": valid_json / n,
        "Schema Accuracy": valid_schema / n,
        "Exact Match": exact_match / n,
        "Field Accuracy": correct_fields / total_fields,
    }


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    dataset = SFTDataset(TEST_PATH, tokenizer)
    samples = dataset.samples

    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16).to(
        DEVICE
    )

    model = PeftModel.from_pretrained(base, ADAPTER_PATH)

    model.eval()

    print("\n===== Base Model =====")

    with model.disable_adapter():
        base_result = evaluate(model, tokenizer, samples, False)

    for name, value in base_result.items():
        print(f"{name}: {value:.4f}")

    print("\n===== LoRA Model =====")

    lora_result = evaluate(model, tokenizer, samples, True)

    for name, value in lora_result.items():
        print(f"{name}: {value:.4f}")


def test_rank():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # dataset = SFTDataset(TEST_PATH, tokenizer)
    dataset = SFTDataset("./data/sft_extract/geo_testset.jsonl", tokenizer)
    samples = dataset.samples

    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16).to(
        DEVICE
    )
    ranks = [32]
    is_first = True
    for rank in ranks:
        adaper_path = f"./outputs/rank_experiments/rank_{rank}/best_adapter"
        model = PeftModel.from_pretrained(base, adaper_path)
        model.eval()
        if is_first:
            print("\n===== Base Model =====")
            is_first = False
            with model.disable_adapter():
                base_result = evaluate(model, tokenizer, samples, False)
            for name, value in base_result.items():
                print(f"{name}: {value:.4f}")
        print(f"\n===== Rank {rank} Model =====")
        lora_result = evaluate(model, tokenizer, samples, True, rank=rank)
        for name, value in lora_result.items():
            print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    # main()
    test_rank()
