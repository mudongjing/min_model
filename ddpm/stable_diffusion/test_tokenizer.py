from transformers import CLIPTokenizer

MODEL_ID = "openai/clip-vit-large-patch14"

tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID)

texts = [
    "A cat sitting on the grass",
    "A dog running in the park",
]

tokens = tokenizer(
    texts,
    padding="max_length",
    max_length=77,
    truncation=True,
    return_tensors="pt",
)

print(tokens.input_ids.shape)
print(tokens.attention_mask.shape)
