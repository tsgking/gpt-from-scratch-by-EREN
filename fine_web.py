"""Download and tokenize the FineWeb-Edu dataset into binary shards.

Shards are written to edu_finweb108/ as .npy files (uint16 token ids).
The first shard is always the validation split; the rest are training shards.

Usage:
    python fine_web.py

Authentication (optional but recommended for full download speed):
    Set your HuggingFace token once in PowerShell:
        [System.Environment]::SetEnvironmentVariable("HF_TOKEN", "hf_...", "User")
    Then restart your terminal. Without a token downloads are throttled to ~1 MB/s.
    Get a token at: https://huggingface.co/settings/tokens
"""

import multiprocessing as mp
import os

import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

LOCAL_DIR   = "edu_finweb108"
REMOTE_NAME = "sample-10BT"
SHARD_SIZE  = int(1e8)  # 100 M tokens per shard

DATA_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), LOCAL_DIR)
os.makedirs(DATA_CACHE_DIR, exist_ok=True)

enc = tiktoken.get_encoding("gpt2")
EOT = enc._special_tokens["<|endoftext|>"]


def tokenize(doc):
    tokens = [EOT] + enc.encode_ordinary(doc["text"])
    arr    = np.array(tokens, dtype=np.uint16)
    assert arr.min() >= 0 and arr.max() < 2**16
    return arr


def write_shard(path, tokens):
    np.save(path, tokens)


if __name__ == "__main__":
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        from huggingface_hub import login
        try:
            login(token=hf_token)
            print("HuggingFace: authenticated — full-speed downloads enabled")
        except Exception as e:
            print(f"HuggingFace: login failed ({e}) — continuing unauthenticated")
    else:
        print("HF_TOKEN not set — downloads throttled to ~1 MB/s")

    nproc = max(1, (os.cpu_count() or 1) // 2)
    os.environ.setdefault("HF_DATASETS_NUM_PROC", str(nproc))

    fw = load_dataset("HuggingFaceFW/fineweb-edu", name=REMOTE_NAME, split="train", num_proc=nproc)

    with mp.Pool(nproc) as pool:
        shard_index  = 0
        buf          = np.empty((SHARD_SIZE,), dtype=np.uint16)
        token_count  = 0
        progress_bar = None

        for tokens in pool.imap(tokenize, fw, chunksize=16):
            if token_count + len(tokens) < SHARD_SIZE:
                buf[token_count : token_count + len(tokens)] = tokens
                token_count += len(tokens)
                if progress_bar is None:
                    progress_bar = tqdm(total=SHARD_SIZE, unit="tok", desc=f"Shard {shard_index}")
                progress_bar.update(len(tokens))
            else:
                split      = "val" if shard_index == 0 else "train"
                path       = os.path.join(DATA_CACHE_DIR, f"edufineweb_{split}_{shard_index:06d}")
                remainder  = SHARD_SIZE - token_count
                if progress_bar is not None:
                    progress_bar.update(remainder)
                buf[token_count : token_count + remainder] = tokens[:remainder]
                write_shard(path, buf)
                shard_index += 1
                progress_bar = None
                leftover     = len(tokens) - remainder
                buf[:leftover] = tokens[remainder:]
                token_count    = leftover

        if token_count:
            split = "val" if shard_index == 0 else "train"
            path  = os.path.join(DATA_CACHE_DIR, f"edufineweb_{split}_{shard_index:06d}")
            write_shard(path, buf[:token_count])

    print(f"Done. {shard_index + 1} shards written to {DATA_CACHE_DIR}/")
