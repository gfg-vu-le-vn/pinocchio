"""Measure, don't estimate: can this 2080 Ti train GPT-2 medium / large?

Builds a faithful GPT-2 block stack (pre-LN, tied embeddings, 4x MLP, GELU,
causal SDPA) at a given size and runs real forward+backward+AdamW steps on
random tokens. Reports peak VRAM and tokens/sec, or the OOM.

Scratchpad only -- this is a hardware capacity probe, not the project's model.
"""
import argparse, json, math, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

CONFIGS = {  # name: (n_layer, n_head, n_embd)
    "tiny1024":  ( 4,  4, 1024),
    "small1024": ( 6,  8, 1024),
    "l12x1024":  (12, 16, 1024),
    "tiny":       ( 4,  4,  256),
    "small":      ( 6,  6,  384),
    "gpt2-117M":  (12, 12,  768),
    "gpt2-345M":  (24, 16, 1024),
    "gpt2-762M":  (36, 20, 1280),
    "gpt2-1558M": (48, 25, 1600),
}

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.n_head = n_head
        self.ln1 = nn.LayerNorm(n_embd); self.ln2 = nn.LayerNorm(n_embd)
        self.attn = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.fc = nn.Linear(n_embd, 4 * n_embd)
        self.fc2 = nn.Linear(4 * n_embd, n_embd)
    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.attn(self.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, T, C))
        return x + self.fc2(F.gelu(self.fc(self.ln2(x))))

class GPT(nn.Module):
    def __init__(self, n_layer, n_head, n_embd, block_size, vocab=50257, ckpt=False):
        super().__init__()
        self.ckpt = ckpt
        self.wte = nn.Embedding(vocab, n_embd); self.wpe = nn.Embedding(block_size, n_embd)
        self.h = nn.ModuleList(Block(n_embd, n_head) for _ in range(n_layer))
        self.lnf = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab, bias=False)
        self.head.weight = self.wte.weight           # GPT-2 ties input/output embeddings
    def forward(self, idx, targets):
        x = self.wte(idx) + self.wpe(torch.arange(idx.size(1), device=idx.device))
        for b in self.h:
            x = checkpoint(b, x, use_reentrant=False) if self.ckpt else b(x)
        logits = self.head(self.lnf(x))
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))

def run(name, block_size, batch, ckpt, amp, optim="adamw", steps=5, with_eval=False):
    n_layer, n_head, n_embd = CONFIGS[name]
    torch.manual_seed(0); torch.cuda.reset_peak_memory_stats(); torch.cuda.empty_cache()
    dev = "cuda"
    m = GPT(n_layer, n_head, n_embd, block_size, ckpt=ckpt).to(dev)
    n_params = sum(p.numel() for p in m.parameters())
    # GPT-2's reported parameter count excludes the tied output head (shared weight).
    if optim == "adamw":
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
    elif optim == "adafactor":
        # Factored second moments: O(rows+cols) state per matrix instead of
        # O(rows*cols), i.e. ~8 bytes/param of Adam state collapses to ~0.
        opt = torch.optim.Adafactor(m.parameters(), lr=1e-4)
    elif optim == "sgdm":
        opt = torch.optim.SGD(m.parameters(), lr=1e-4, momentum=0.9)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == "fp16"))
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "off": None}[amp]
    x = torch.randint(0, 50257, (batch, block_size), device=dev)
    y = torch.randint(0, 50257, (batch, block_size), device=dev)

    mem_states = None
    for i in range(steps + 3):
        if i == 3:
            torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            loss = m(x, y)
        scaler.scale(loss).backward() if amp == "fp16" else loss.backward()
        if amp == "fp16":
            scaler.step(opt); scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        if i == 2:  # after one full step: params+grads(freed)+Adam states are resident
            torch.cuda.synchronize(); mem_states = torch.cuda.memory_allocated() / 2**30
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / steps

    train_peak = torch.cuda.max_memory_allocated() / 2**30
    if with_eval:
        # A real run evaluates while the training graph's allocations are still
        # resident. Measuring training steps alone understates peak memory and
        # is why a probe-approved batch can OOM in production.
        m.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            m(x, y)
        m.train()
        torch.cuda.synchronize()
    return {
        "config": name, "params_M": round(n_params / 1e6, 1), "ctx": block_size,
        "batch": batch, "grad_ckpt": ckpt, "amp": amp, "optim": optim,
        "peak_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "train_only_peak_GiB": round(train_peak, 2),
        "eval_overhead_GiB": round(torch.cuda.max_memory_allocated() / 2**30 - train_peak, 2),
        "with_eval": with_eval,
        "resident_state_GiB": round(mem_states, 2),
        "sec_per_step": round(dt, 4),
        "tokens_per_sec": round(batch * block_size / dt),
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1); ap.add_argument("--ckpt", action="store_true")
    ap.add_argument("--amp", default="fp16", choices=["fp16", "bf16", "off"])
    ap.add_argument("--optim", default="adamw", choices=["adamw", "adafactor", "sgdm"])
    ap.add_argument("--with-eval", action="store_true", help="include an evaluation forward pass, as a real run does")
    a = ap.parse_args()
    try:
        print(json.dumps(run(a.config, a.ctx, a.batch, a.ckpt, a.amp, a.optim, with_eval=a.with_eval)))
    except torch.cuda.OutOfMemoryError as e:
        print(json.dumps({"config": a.config, "ctx": a.ctx, "batch": a.batch,
                          "grad_ckpt": a.ckpt, "amp": a.amp, "optim": a.optim, "result": "OOM",
                          "peak_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}))
