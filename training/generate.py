import argparse

import torch
from tokenizers import Tokenizer

from model.mini_transformer import MiniTransformer

CHECKPOINT = "./checkpoints/mini_transformer.pt"
TOKENIZER_PATH = "./tokenizer/tokenizer.json"

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=True)

model = MiniTransformer(
    **{"vocab_size": checkpoint["vocab_size"], **checkpoint["config"]}
).to(device)

model.load_state_dict(checkpoint["model"])
model.eval()

# prompt = "北京"


def generate(prompt):
    input_ids = tokenizer.encode(prompt).ids
    input_ids = torch.tensor([input_ids], device=device)

    eos_id = tokenizer.token_to_id("[EOS]")

    with torch.no_grad():
        for _ in range(100):
            # 只保留模型允许的上下文长度
            context = input_ids[:, -256:]

            logits = model(context)
            next_logits = logits[:, -1, :]

            next_token = next_logits.argmax(dim=-1, keepdim=True)

            input_ids = torch.cat([input_ids, next_token], dim=1)

            if next_token.item() == eos_id:
                break

    print(tokenizer.decode(input_ids[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--pr", type=str, default="北京")
    args = args.parse_args()
    prompt = args.pr
    generate(prompt)
