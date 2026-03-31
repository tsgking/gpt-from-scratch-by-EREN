"""HellaSwag download and evaluation utilities.

Can be imported by train.py for in-loop evaluation, or run directly
to score a pretrained GPT-2 checkpoint on the full validation set.

    python eval.py                        # scores gpt2 on cuda
    python eval.py -m gpt2-xl -d cpu      # scores gpt2-xl on cpu
"""

import argparse
import json
import os

import requests
import tiktoken
import torch
import torch.nn.functional as F
from tqdm import tqdm

DATA_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hellaswag")

enc = tiktoken.get_encoding("gpt2")

_URLS = {
    "train": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_train.jsonl",
    "val"  : "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl",
    "test" : "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_test.jsonl",
}


def _download(split):
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)
    dest = os.path.join(DATA_CACHE_DIR, f"hellaswag_{split}.jsonl")
    if not os.path.exists(dest):
        print(f"downloading hellaswag {split} split...")
        resp  = requests.get(_URLS[split], stream=True)
        total = int(resp.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="iB", unit_scale=True) as bar:
            for chunk in resp.iter_content(chunk_size=1024):
                bar.update(f.write(chunk))
    return dest


def iterate_examples(split):
    """Yield one HellaSwag example dict at a time from the cached jsonl file."""
    path = _download(split)
    with open(path) as f:
        for line in f:
            yield json.loads(line)


def render_example(example):
    """Convert a HellaSwag example into padded token and mask tensors.

    Returns:
        example : the raw dict
        tokens  : LongTensor (4, T) — context + each of 4 endings
        mask    : LongTensor (4, T) — 1 at ending positions, 0 at context
        label   : int (0-3) — ground truth ending index
    """
    ctx    = example["ctx"]
    label  = example["label"]

    ctx_tokens = enc.encode(ctx)
    tok_rows, mask_rows = [], []
    for end in example["endings"]:
        end_tokens = enc.encode(" " + end)
        tok_rows.append(ctx_tokens + end_tokens)
        mask_rows.append([0] * len(ctx_tokens) + [1] * len(end_tokens))

    max_len = max(len(r) for r in tok_rows)
    tokens  = torch.zeros((4, max_len), dtype=torch.long)
    mask    = torch.zeros((4, max_len), dtype=torch.long)
    for i, (tr, mr) in enumerate(zip(tok_rows, mask_rows)):
        tokens[i, :len(tr)] = torch.tensor(tr)
        mask[i,   :len(mr)] = torch.tensor(mr)

    return example, tokens, mask, label


def get_most_likely_row(tokens, mask, logits):
    """Return the index (0-3) of the ending with the lowest average loss.

    Only loss on ending tokens (mask == 1) contributes to the score.
    """
    shift_logits = logits[..., :-1, :].contiguous()
    shift_tokens = tokens[..., 1:].contiguous()
    losses = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_tokens.view(-1),
        reduction="none",
    ).view(tokens.size(0), -1)
    shift_mask = mask[..., 1:].contiguous()
    avg_loss   = (losses * shift_mask).sum(dim=1) / shift_mask.sum(dim=1)
    return avg_loss.argmin().item()


@torch.no_grad()
def evaluate(model_type, device):
    """Score a pretrained GPT-2 variant on the full HellaSwag val set.

    GPT-2 124M baseline  : ~29.5 %
    GPT-2-XL 1.5B        : ~52.0 %
    State of the art      : ~95.0 %
    """
    from train import GPT, GPTConfig  # local import avoids circular dependency

    torch.set_float32_matmul_precision("high")
    device_type = "cuda" if device.startswith("cuda") else "cpu"

    model = GPT.from_pretrained(model_type).eval().to(device)

    correct = total = 0
    for example in iterate_examples("val"):
        _, tokens, mask, label = render_example(example)
        tokens, mask = tokens.to(device), mask.to(device)
        with torch.autocast(device_type=device_type, dtype=torch.float16):
            logits, _ = model(tokens)
        correct += int(get_most_likely_row(tokens, mask, logits) == label)
        total   += 1
        if total % 100 == 0:
            print(f"{total:5d}  acc: {correct}/{total} = {correct/total:.4f}")

    print(f"\nHellaSwag val — {correct}/{total} = {correct/total:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model_type", default="gpt2",
                        choices=["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"])
    parser.add_argument("-d", "--device", default="cuda")
    args = parser.parse_args()
    evaluate(args.model_type, args.device)
