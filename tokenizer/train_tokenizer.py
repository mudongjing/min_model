from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from config import DATA_PATH

VOCAB_SIZE = 16000
# DATA_PATH = "./data/raw/863-benchmark-98.txt"
SAVE_PATH = "./tokenizer/tokenizer.json"

tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))

tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

trainer = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE, special_tokens=["[UNK]", "[BOS]", "[EOS]"]
)

tokenizer.train([DATA_PATH], trainer)

tokenizer.decoder = decoders.ByteLevel()
tokenizer.save(SAVE_PATH)

print("Tokenizer training completed!")
print("Actual vocabulary size:", tokenizer.get_vocab_size())
