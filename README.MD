# GPT-2 reproducation

A clean PyTorch reproduction of GPT-2 (124 M parameters) trained on FineWeb-Edu.
Includes Flash Attention, float16 mixed precision, gradient accumulation, DDP,
HellaSwag evaluation, and text generation samples during training.

## Requirements

- Python 3.10+
- CUDA-capable GPU (tested on RTX 3050 6 GB)
- ~30 GB free disk space for dataset shards

```bash
pip install -r requirements.txt
```

## Project Layout

```
.
├── train.py       # model architecture + training loop
├── eval.py        # HellaSwag download and evaluation
├── fine_web.py    # FineWeb-Edu download and tokenization
└── edu_finweb108/ # pretokenized shards (generated, not committed)
```

## Step 1 — Prepare the Dataset

Downloads the FineWeb-Edu 10BT sample (~27 GB) and tokenizes it into shards.

```bash
python fine_web.py
```

For full-speed downloads, set your HuggingFace token first:

```powershell
# PowerShell (Windows) — do this once, then restart your terminal
[System.Environment]::SetEnvironmentVariable("HF_TOKEN", "hf_your_token_here", "User")
```

Get a token at https://huggingface.co/settings/tokens (requires a verified email).
Without a token downloads are throttled to ~1 MB/s and still work.

## Step 2 — Train

```bash
cd path/to/this/repo
python train.py
```

Validation loss, HellaSwag accuracy, and text samples are printed every 250 steps.

**Multi-GPU (Linux only):**

```bash
torchrun --standalone --nproc_per_node=2 train.py
```

## Step 3 — Evaluate a Pretrained GPT-2

Scores any HuggingFace GPT-2 variant on the full HellaSwag val set (10 042 examples).

```bash
python eval.py                          # gpt2 on cuda
python eval.py -m gpt2-xl -d cpu       # gpt2-xl on cpu
```

Expected accuracy: gpt2 ~29.5 %, gpt2-xl ~52.0 %.

## Key Hyperparameters

| Parameter | Value |
|---|---|
| Model | GPT-2 124 M |
| Vocab size | 50 304 (nearest multiple of 64) |
| Context length | 1 024 |
| Effective batch size | 524 288 tokens |
| Micro-batch (B) | 2 (RTX 3050 6 GB) |
| Max LR | 6e-4 |
| Precision | float16 |
| Steps | 19 073 (~1 epoch on 10 BT) |

## Notes

- `torch.compile` is disabled by default — Triton is not available on Windows.
  Uncomment the line in `train.py` when running on Linux for ~20 % speedup.
- `bfloat16` is replaced with `float16` throughout — `bfloat16` causes
  `cudaErrorIllegalInstruction` on RTX 30-series under Windows CUDA drivers.
- B=2 is set for 6 GB VRAM. Increase to B=4 or higher on larger GPUs.
