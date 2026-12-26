from torch.utils.data import Dataset


class LanguageDataset(Dataset):
    def __init__(self, token_ids, seq_len=256):
        self.tokens = token_ids
        self.seq_len = seq_len

    def __len__(self):
        return max(0, (len(self.tokens) - 1) // self.seq_len)

    def __getitem__(self, idx):
        start = idx * self.seq_len
        chunk = self.tokens[start : start + self.seq_len + 1]

        x = chunk[:-1]
        y = chunk[1:]

        return x, y
