"""GPT-2 scale language model — architecture and training loop.

Model classes (GPT, GPTConfig, dataloaderLITE) are importable by other
modules. The training loop executes only when this file is run directly.
All paths are resolved relative to the repository root.
"""

import inspect
import math
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

from eval import get_most_likely_row, iterate_examples, render_example

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT    = os.path.join(PROJECT_ROOT, "edu_finweb108")
master_process = True  # overridden inside __main__ for DDP runs


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with Flash Attention."""

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(
                1, 1, config.block_size, config.block_size
            ),
        )

    def forward(self, x):
        B, T, C = x.size()
        qkv      = self.c_attn(x)
        q, k, v  = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    """Position-wise feed-forward network."""

    def __init__(self, config):
        super().__init__()
        self.c_fc   = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.gelu   = nn.GELU(approximate="tanh")
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    """Pre-norm transformer block."""

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.mlp  = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    """Hyperparameters for a GPT-2 style decoder-only transformer."""
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer:    int = 12
    n_head:     int = 12
    n_embd:     int = 768


class GPT(nn.Module):
    """Minimal GPT-2 implementation compatible with HuggingFace checkpoints."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte  = nn.Embedding(config.vocab_size, config.n_embd),
            wpe  = nn.Embedding(config.block_size, config.n_embd),
            h    = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "NANOGPT_SCALE_INIT"):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        assert T <= self.config.block_size, (
            f"Sequence length {T} exceeds block size {self.config.block_size}"
        )
        pos     = torch.arange(T, dtype=torch.long, device=idx.device)
        x       = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for block in self.transformer.h:
            x = block(x)
        logits = self.lm_head(self.transformer.ln_f(x))
        loss   = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @classmethod
    def from_pretrained(cls, model_type):
        """Load GPT-2 weights from HuggingFace into this implementation."""
        assert model_type in {"gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"}
        from transformers import GPT2LMHeadModel
        from tqdm import tqdm

        config_args = {
            "gpt2"        : dict(n_layer=12, n_head=12, n_embd=768),
            "gpt2-medium" : dict(n_layer=24, n_head=16, n_embd=1024),
            "gpt2-large"  : dict(n_layer=36, n_head=20, n_embd=1280),
            "gpt2-xl"     : dict(n_layer=48, n_head=25, n_embd=1600),
        }[model_type]
        config_args["vocab_size"] = 50257
        config_args["block_size"] = 1024

        model    = GPT(GPTConfig(**config_args))
        sd       = model.state_dict()
        sd_keys  = [k for k in sd if not k.endswith(".attn.bias")]

        sd_hf      = GPT2LMHeadModel.from_pretrained(model_type).state_dict()
        sd_keys_hf = [k for k in sd_hf if not k.endswith((".attn.masked_bias", ".attn.bias"))]

        transposed = [
            "attn.c_attn.weight", "attn.c_proj.weight",
            "mlp.c_fc.weight",    "mlp.c_proj.weight",
        ]
        assert len(sd_keys_hf) == len(sd_keys), (
            f"key count mismatch: {len(sd_keys_hf)} != {len(sd_keys)}"
        )
        for k in tqdm(sd_keys_hf, desc=f"Loading {model_type}"):
            if any(k.endswith(w) for w in transposed):
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])
        return model

    def configure_optimizers(self, weight_decay, learning_rate, device):
        params         = {n: p for n, p in self.named_parameters() if p.requires_grad}
        decay_params   = [p for p in params.values() if p.dim() >= 2]
        nodecay_params = [p for p in params.values() if p.dim() < 2]
        print(f"decayed tensors: {len(decay_params)}, params: {sum(p.numel() for p in decay_params):,}")
        print(f"non-decayed tensors: {len(nodecay_params)}, params: {sum(p.numel() for p in nodecay_params):,}")
        fused = "fused" in inspect.signature(torch.optim.AdamW).parameters and "cuda" in device
        print(f"fused AdamW: {fused}")
        return torch.optim.AdamW(
            [
                {"params": decay_params,   "weight_decay": weight_decay},
                {"params": nodecay_params, "weight_decay": 0.0},
            ],
            lr=learning_rate, betas=(0.9, 0.95), eps=1e-8,
            **{"fused": fused} if "fused" in inspect.signature(torch.optim.AdamW).parameters else {},
        )


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_tokens(path):
    return torch.tensor(np.load(path), dtype=torch.long)


class dataloaderLITE:
    """Shard-aware dataloader for pretokenized FineWeb-Edu shards."""

    def __init__(self, B, T, process_rank, num_process, split):
        self.B, self.T          = B, T
        self.process_rank       = process_rank
        self.num_process        = num_process
        assert split in {"train", "val"}

        if not os.path.isdir(DATA_ROOT):
            raise FileNotFoundError(
                f"Data directory not found: {DATA_ROOT}\n"
                "Run fine_web.py first to download and tokenize the dataset."
            )

        shards = sorted(s for s in os.listdir(DATA_ROOT) if split in s)
        self.shards = [os.path.join(DATA_ROOT, s) for s in shards]
        assert self.shards, f"no shards found for split '{split}' in {DATA_ROOT}"

        if master_process:
            print(f"found {len(self.shards)} shards for split '{split}'")
        self.reset()

    def reset(self):
        self.current_shard    = 0
        self.tokens           = load_tokens(self.shards[0])
        self.current_position = self.B * self.T * self.process_rank

    def next_batch(self):
        B, T   = self.B, self.T
        buf    = self.tokens[self.current_position : self.current_position + B * T + 1].clone()
        x, y   = buf[:-1].view(B, T), buf[1:].view(B, T)
        self.current_position += B * T * self.num_process
        if self.current_position + B * T * self.num_process + 1 > len(self.tokens):
            self.current_shard    = (self.current_shard + 1) % len(self.shards)
            self.tokens           = load_tokens(self.shards[self.current_shard])
            self.current_position = self.B * self.T * self.process_rank
        return x, y


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time
    import tiktoken
    import torch.distributed as dist
    from torch.distributed import destroy_process_group, init_process_group
    from torch.nn.parallel import DistributedDataParallel as DDP

    ddp = int(os.environ.get("RANK", -1)) != -1

    if ddp:
        assert torch.cuda.is_available(), "CUDA required for DDP"
        init_process_group(backend="nccl")
        ddp_rank       = int(os.environ["RANK"])
        ddp_local_rank = int(os.environ["LOCAL_RANK"])
        ddp_world_size = int(os.environ["WORLD_SIZE"])
        device         = f"cuda:{ddp_local_rank}"
        torch.cuda.set_device(device)
        master_process = ddp_rank == 0
    else:
        ddp_rank = ddp_local_rank = 0
        ddp_world_size = 1
        master_process = True
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"

    device_type = "cuda" if device.startswith("cuda") else "cpu"
    print(f"device: {device}")

    torch.manual_seed(1337)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1337)
    torch.set_float32_matmul_precision("high")

    # Effective batch size is kept fixed; micro-batch B is tuned to VRAM.
    # B=2 fits an RTX 3050 6 GB. Increase B on larger GPUs.
    total_batch_size = 524288          # 2**19 tokens
    B, T             = 2, 1024
    assert total_batch_size % (B * T) == 0
    grad_accum_steps = total_batch_size // (B * T * ddp_world_size)
    if master_process:
        print(f"total batch: {total_batch_size} | grad accum steps: {grad_accum_steps}")

    train_loader = dataloaderLITE(B=B, T=T, process_rank=ddp_rank, num_process=ddp_world_size, split="train")
    val_loader   = dataloaderLITE(B=B, T=T, process_rank=ddp_rank, num_process=ddp_world_size, split="val")

    # vocab_size=50304 is the nearest multiple of 64 above GPT-2's 50257.
    model    = GPT(GPTConfig(vocab_size=50304)).to(device)
    # Uncomment on Linux (Triton unavailable on Windows):
    # model = torch.compile(model)

    if ddp:
        model = DDP(model, device_ids=[ddp_local_rank])
    raw_model = model.module if ddp else model

    enc = tiktoken.get_encoding("gpt2")

    # Cosine LR decay with linear warmup — matches Karpathy's build-nanogpt.
    # For a full 10B-token run set max_steps=19073, warmup_steps=715.
    max_lr       = 6e-4
    min_lr       = max_lr * 0.1
    max_steps    = 19073
    warmup_steps = 715

    def get_lr(step):
        if step < warmup_steps:
            return max_lr * (step + 1) / warmup_steps
        if step > max_steps:
            return min_lr
        ratio = (step - warmup_steps) / (max_steps - warmup_steps)
        return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (max_lr - min_lr)

    optimizer = raw_model.configure_optimizers(0.1, max_lr, device)

    for step in range(max_steps):
        t0        = time.time()
        last_step = step == max_steps - 1

        # Validation loss
        if step % 250 == 0 or last_step:
            model.eval()
            val_loader.reset()
            with torch.no_grad():
                val_loss = 0.0
                for _ in range(20):
                    x, y = val_loader.next_batch()
                    with torch.autocast(device_type=device_type, dtype=torch.float16):
                        _, loss = model(x.to(device), y.to(device))
                    val_loss += loss.detach() / 20
            if ddp:
                dist.all_reduce(val_loss, op=dist.ReduceOp.AVG)
            if master_process:
                print(f"val loss: {val_loss.item():.4f}")

        # HellaSwag evaluation (first 200 examples — full val set is 10 042)
        if (step % 250 == 0 or last_step) and (not ddp or ddp_rank == 0):
            model.eval()
            correct = total = 0
            for i, example in enumerate(iterate_examples("val")):
                if i >= 200:
                    break
                _, tokens, mask, label = render_example(example)
                tokens, mask = tokens.to(device), mask.to(device)
                with torch.no_grad():
                    with torch.autocast(device_type=device_type, dtype=torch.float16):
                        logits, _ = model(tokens)
                pred   = get_most_likely_row(tokens, mask, logits)
                total += 1
                correct += int(pred == label)
            print(f"HellaSwag: {correct}/{total} = {correct / total:.4f}")

        # Text generation sanity check
        if (step % 250 == 0 or last_step) and master_process:
            model.eval()
            prompt    = torch.tensor(enc.encode("Hello, I'm a language model,"), dtype=torch.long)
            xgen      = prompt.unsqueeze(0).repeat(4, 1).to(device)
            rng       = torch.Generator(device=device)
            rng.manual_seed(42)
            while xgen.size(1) < 32:
                with torch.no_grad():
                    with torch.autocast(device_type=device_type, dtype=torch.float16):
                        logits, _ = model(xgen)
                probs            = F.softmax(logits[:, -1, :], dim=-1)
                topk_p, topk_idx = torch.topk(probs, 50, dim=-1)
                xgen = torch.cat((xgen, torch.gather(topk_idx, -1, torch.multinomial(topk_p, 1, generator=rng))), dim=1)
            print(f"\n--- step {step} samples ---")
            for i in range(4):
                print(f"  [{i}] {enc.decode(xgen[i, :32].tolist())}")
            print()

        # Training step
        model.train()
        optimizer.zero_grad()
        loss_accum = 0.0
        for micro_step in range(grad_accum_steps):
            x, y = train_loader.next_batch()
            x, y = x.to(device), y.to(device)
            if ddp:
                model.require_backward_grad_sync = micro_step == grad_accum_steps - 1
            with torch.autocast(device_type=device_type, dtype=torch.float16):
                _, loss = model(x, y)
            loss       = loss / grad_accum_steps
            loss_accum += loss.detach()
            loss.backward()

        if ddp:
            dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)

        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr   = get_lr(step)
        for g in optimizer.param_groups:
            g["lr"] = lr
        optimizer.step()
        if device_type == "cuda":
            torch.cuda.synchronize()

        dt  = time.time() - t0
        tps = train_loader.B * train_loader.T * grad_accum_steps * ddp_world_size / dt
        if master_process:
            print(f"step {step:5d} | loss {loss_accum.item():.4f} | lr {lr:.2e} | norm {norm:.3f} | {dt*1000:.0f}ms | {tps:.0f} tok/s")

    if ddp:
        destroy_process_group()
