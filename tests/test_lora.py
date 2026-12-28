import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16)

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none",
)

model = get_peft_model(model, lora_config)

model = model.to(DEVICE)

model.print_trainable_parameters()

for name, param in model.named_parameters():
    if param.requires_grad:
        print(name, param.shape)
trainable = 0
frozen = 0

for param in model.parameters():
    if param.requires_grad:
        trainable += param.numel()
    else:
        frozen += param.numel()

print("Trainable:", trainable)
print("Frozen:", frozen)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# 构造一条测试输入
inputs = tokenizer("人工智能正在改变世界。", return_tensors="pt").to(DEVICE)

# 前向传播
model.train()
outputs = model(**inputs, labels=inputs["input_ids"])
loss = outputs.loss

# 反向传播
loss.backward()

# 检查 LoRA 参数梯度
for name, param in model.named_parameters():
    if "lora_" in name:
        print(
            name,
            "requires_grad:",
            param.requires_grad,
            "grad exists:",
            param.grad is not None,
            "grad norm:",
            param.grad.norm().item() if param.grad is not None else None,
        )

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)

print("Trainable:", trainable)
print("Frozen:", frozen)
