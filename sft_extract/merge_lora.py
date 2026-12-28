import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import MODEL_NAME

# ===== 配置 =====
BASE_MODEL = MODEL_NAME

# 修改为实际 Rank32 best_adapter 路径
ADAPTER_PATH = "./outputs/rank_experiments/rank_32/best_adapter"

OUTPUT_PATH = f"./outputs/{MODEL_NAME}-rank32-merged"

# ===== 加载基座模型 =====
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="cpu",
)

# ===== 加载 LoRA =====
model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
)

# ===== 合并权重 =====
model = model.merge_and_unload(safe_merge=True)

# ===== 保存完整模型 =====
model.save_pretrained(
    OUTPUT_PATH,
    safe_serialization=True,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.save_pretrained(OUTPUT_PATH)

import json

# transformers 5.x 会把 extra_special_tokens 序列化为 list，
# 而 llama.cpp 转换依赖的 transformers 4.x 期望该字段为 dict（或缺失），
# 否则 GGUF 转换会报 AttributeError: 'list' object has no attribute 'keys'。
# 这些特殊 token 已完整保存在 tokenizer.json 的 added_tokens 中，直接移除该字段即可。
tcfg_path = os.path.join(OUTPUT_PATH, "tokenizer_config.json")
with open(tcfg_path, encoding="utf-8") as f:
    tcfg = json.load(f)
if "extra_special_tokens" in tcfg:
    del tcfg["extra_special_tokens"]
    with open(tcfg_path, "w", encoding="utf-8") as f:
        json.dump(tcfg, f, ensure_ascii=False, indent=2)

print("Merged model saved:", OUTPUT_PATH)
