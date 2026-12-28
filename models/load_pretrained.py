import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# 加载 Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# 加载预训练模型
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16).to(DEVICE)

model.eval()

config = model.config

print("模型加载成功")
print("Device:", DEVICE)
print("Dtype:", next(model.parameters()).dtype)

text = "人工智能的发展正在改变"

inputs = tokenizer(text, return_tensors="pt").to(DEVICE)

with torch.no_grad():
    outputs = model(**inputs)

print("\n输入 Token 数:", inputs["input_ids"].shape[1])
print("Logits Shape:", outputs.logits.shape)

next_token = outputs.logits[:, -1, :].argmax(dim=-1)
print("预测 Token:", tokenizer.decode(next_token))

# 查看第一层 Transformer
layer = model.model.layers[0]

print("\nAttention:")
print(layer.self_attn)

print("\nMLP:")
print(layer.mlp)

print("\nNormalization:")
print(layer.input_layernorm)
print(layer.post_attention_layernorm)

attn = layer.self_attn

print("\nQ Projection:", attn.q_proj.weight.shape)
print("K Projection:", attn.k_proj.weight.shape)
print("V Projection:", attn.v_proj.weight.shape)
print("O Projection:", attn.o_proj.weight.shape)

mlp = layer.mlp

print("\nGate Projection:", mlp.gate_proj.weight.shape)
print("Up Projection:", mlp.up_proj.weight.shape)
print("Down Projection:", mlp.down_proj.weight.shape)

print("\nRoPE Theta:", config.rope_parameters["rope_theta"])
print("Max Position:", config.max_position_embeddings)
print("Activation:", config.hidden_act)
print("RMSNorm Epsilon:", config.rms_norm_eps)
