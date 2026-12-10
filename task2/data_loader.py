import math  # for rounding up
import torch
from pathlib import Path
from datasets import load_dataset
from tokenizers import ByteLevelBPETokenizer
from torch.utils.data import TensorDataset, random_split, DataLoader

# laid out in the assignment
VOCAB_SIZE = 8000
BLOCK = 256
BATCH_SIZE = 32
SEED = 42
VAL_FRACTION = 0.05
IGNORE = -100 # skip targets with this value
TOKENIZER_PREFIX = "babylm_bpe"
BASE_DIR = Path(__file__).resolve().parent


def load_texts():
    ds = load_dataset("BabyLM-community/BabyLM-2026-Strict-Small")
    return ds["train"]["text"]


def get_tokenizer(prefix=TOKENIZER_PREFIX):
    return ByteLevelBPETokenizer(
        str(BASE_DIR / f"{prefix}-vocab.json"),
        str(BASE_DIR / f"{prefix}-merges.txt"),
    )


def get_token_stream(tokenizer, separator="eos"):
    if separator == "eos":
        sep_ids = [tokenizer.token_to_id("<|endoftext|>")]
    elif separator == "newline":
        sep_ids = tokenizer.encode("\n").ids
    else:
        raise ValueError("separator must be 'eos' or 'newline'")
    
    texts = load_texts()
    encodings = tokenizer.encode_batch(texts)


    all_ids = []
    for enc in encodings:
        for token_id in enc.ids:
            all_ids.append(token_id)
        for token_id in sep_ids:
            all_ids.append(token_id)
    
    return torch.tensor(all_ids, dtype=torch.long)


def make_chunks(ids, block_size, pad_id):
    inputs = ids[:-1]
    targets = ids[1:]

    num_targets = len(targets)
    num_chunks = math.ceil(num_targets / block_size)
    n_pad = num_chunks * block_size - num_targets

    inputs = torch.cat([inputs, torch.full((n_pad,), pad_id)])
    targets = torch.cat([targets, torch.full((n_pad,), IGNORE)])

    x_all = inputs.view(num_chunks, block_size)
    y_all = targets.view(num_chunks, block_size)
    return x_all, y_all


def make_collate_fn(pad_id):
    def collate_fn(batch):
        all_x = []
        all_y = []

        for x, y in batch:
            all_x.append(x)
            all_y.append(y)

        x = torch.stack(all_x)
        y = torch.stack(all_y)

        mask = (x != pad_id).unsqueeze(1).unsqueeze(2)
        return x, y, mask
    return collate_fn


def get_dataloaders(prefix=TOKENIZER_PREFIX, block=BLOCK, separator="eos"):
    torch.manual_seed(SEED)

    tokenizer = get_tokenizer(prefix)
    pad_id = tokenizer.token_to_id("<pad>")

    if prefix == TOKENIZER_PREFIX:
        assert tokenizer.get_vocab_size() == VOCAB_SIZE, "tokenizer/model vocab mismatch"

    ids = get_token_stream(tokenizer, separator)
    x_all, y_all = make_chunks(ids, block, pad_id)
    full_ds = TensorDataset(x_all, y_all)

    n_val = int(VAL_FRACTION * len(full_ds))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED),
    )


    collate_fn = make_collate_fn(pad_id)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    return train_dl, val_dl, tokenizer


if __name__ == "__main__":
    for sep in ["eos", "newline"]:
        train_dl, val_dl, tokenizer = get_dataloaders(separator=sep)
        x, y, mask = next(iter(train_dl))
        print(f"separator = {sep}")
        print(x.shape, y.shape, mask.shape)
        print(torch.equal(x[0, 1:], y[0, :-1]))
        print(x.max().item() < tokenizer.get_vocab_size())