"""Phase 7 -- Pretrain.

Records what the README demands, and records it per *token* rather than per
step, because steps are not comparable across batch sizes and tokens are:

    train/val loss, val perplexity, tokens processed, learning rate,
    gradient norm, tokens/sec, wall time, peak GPU memory, fixed-prompt samples

Deviations from the paper, stated rather than invented. The paper reports a
batch size of 512 and context 1024, and says each model's learning rate was
tuned by hand on a 5% held-out WebText sample. It does not give the schedule,
warmup, weight decay, betas, or gradient clipping, so those cannot be
"reproduced" -- only chosen and recorded:

  - cosine decay to 10% of peak, linear warmup (the common GPT-2-era recipe)
  - AdamW, betas (0.9, 0.95), weight decay 0.1 on matrices only
  - gradient clipping at 1.0
  - fp16 autocast with a GradScaler, NOT bf16: this card is Turing (sm_75) and
    emulates bf16 at 4.7x the cost of fp16 (reports/phase_00_compute_envelope.md)

**Checkpoint selection is by validation loss only, never by sample quality.**
Samples are logged because they are diagnostic, not because they select.

Usage:
    python -m src.train --data data/tokenized/owt_repaired --run loop1_tiny \
        --max-tokens 50_000_000
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .dataset import EpochSampler, deterministic_windows, get_batch, load_split
from .model import GPT, GPTConfig
from .tokenizer import EOT_ID, decode

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = PROJECT_ROOT / "checkpoints"
REPORTS_DIR = PROJECT_ROOT / "reports"

FIXED_PROMPTS = ["The", "In 2016, researchers", "The best way to"]


def lr_at(step: int, *, peak: float, warmup: int, total: int, floor_frac: float = 0.1) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    if step >= total:
        return peak * floor_frac
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (floor_frac + (1 - floor_frac) * 0.5 * (1 + math.cos(math.pi * progress)))


def make_optimizer(model, lr: float, weight_decay: float):
    """Decay matrices, not biases or LayerNorm gains. Applying weight decay to a
    LayerNorm gain pulls it toward zero, which silently scales down the whole
    residual stream."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), eps=1e-8,
    )


@torch.no_grad()
def evaluate(model, data, block_size: int, batch_size: int, device: str,
             max_windows: int | None = 200) -> tuple[float, float]:
    """Deterministic non-overlapping windows: every validation token is predicted
    exactly once, so the number is an average over the split rather than over a
    random sample of it."""
    model.eval()
    offs = deterministic_windows(data, block_size)
    if max_windows is not None:
        offs = offs[:max_windows]
    total, n = 0.0, 0
    for i in range(0, len(offs), batch_size):
        chunk = offs[i:i + batch_size]
        xn, yn, _ = get_batch(data, len(chunk), block_size, offsets=chunk)
        x = torch.from_numpy(xn).to(device); y = torch.from_numpy(yn).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            _, loss = model(x, y)
        total += loss.item() * len(chunk); n += len(chunk)
    model.train()
    ce = total / max(n, 1)
    return ce, math.exp(ce)


@torch.no_grad()
def sample(model, device: str, seed: int = 1234, max_new: int = 48) -> list[dict]:
    from .tokenizer import encode
    model.eval()
    out = []
    for prompt in FIXED_PROMPTS:
        ids = torch.tensor([[EOT_ID] + encode(prompt)], device=device)
        g = torch.Generator(device=device).manual_seed(seed)
        greedy = model.generate(ids, max_new, temperature=0.0)
        topk = model.generate(ids, max_new, temperature=0.8, top_k=40, generator=g)
        out.append({"prompt": prompt,
                    "greedy": decode(greedy[0].tolist()),
                    "top_k_0.8": decode(topk[0].tolist())})
    model.train()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True, help="run name; names the checkpoints and report")
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=256)
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=50_000_000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.02)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-windows", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="gradient checkpointing: recompute activations in backward to save memory")
    ap.add_argument("--sampler", default="random", choices=["random", "epoch"],
                    help="'random' draws window offsets with replacement (fine while D << corpus); "
                         "'epoch' draws without replacement, required when D approaches the corpus size")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = a.device
    data_dir = Path(a.data)
    train_data, val_data = load_split(data_dir, "train"), load_split(data_dir, "val")

    cfg = GPTConfig(block_size=a.block_size, n_layer=a.n_layer,
                    n_head=a.n_head, n_embd=a.n_embd)
    model = GPT(cfg).to(dev)
    model.grad_checkpoint = a.grad_ckpt
    opt = make_optimizer(model, a.lr, a.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

    tokens_per_step = a.batch_size * a.block_size * a.grad_accum
    total_steps = max(1, a.max_tokens // tokens_per_step)
    warmup = max(1, int(a.warmup_frac * total_steps))

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = CKPT_DIR / f"{a.run}_best.pt"
    final_path = CKPT_DIR / f"{a.run}_final.pt"

    print(f"[train] {model.num_parameters():,} params | {total_steps:,} steps "
          f"x {tokens_per_step:,} tokens = {total_steps*tokens_per_step:,} tokens", flush=True)

    sampler = EpochSampler(len(train_data), a.block_size, a.seed) if a.sampler == "epoch" else None
    if sampler:
        print(f"[train] epoch sampler: {sampler.n_windows:,} unique windows "
              f"({sampler.n_windows * a.block_size / 1e9:.2f}B tokens per epoch)", flush=True)

    history, best_val, overflows = [], float("inf"), 0
    t0 = time.perf_counter()
    tokens_done = 0
    rng_seed = a.seed

    for step in range(total_steps):
        lr = lr_at(step, peak=a.lr, warmup=warmup, total=total_steps)
        for g in opt.param_groups:
            g["lr"] = lr

        for micro in range(a.grad_accum):
            rng_seed += 1
            if sampler is not None:
                xn, yn, _ = get_batch(train_data, a.batch_size, a.block_size,
                                      offsets=sampler.next_offsets(a.batch_size))
            else:
                xn, yn, _ = get_batch(train_data, a.batch_size, a.block_size, seed=rng_seed)
            x = torch.from_numpy(xn).to(dev, non_blocking=True)
            y = torch.from_numpy(yn).to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                _, loss = model(x, y)
            scaler.scale(loss / a.grad_accum).backward()
            tokens_done += x.numel()

        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip).item()
        prev_scale = scaler.get_scale()
        scaler.step(opt); scaler.update()
        if scaler.get_scale() < prev_scale:
            overflows += 1          # fp16 loss-scale overflow: the step was skipped
        opt.zero_grad(set_to_none=True)

        if step % a.eval_every == 0 or step == total_steps - 1:
            val_ce, val_ppl = evaluate(model, val_data, a.block_size, a.batch_size,
                                       dev, a.eval_windows)
            elapsed = time.perf_counter() - t0
            rec = {"step": step, "tokens": tokens_done, "train_loss": round(loss.item(), 4),
                   "val_loss": round(val_ce, 4), "val_ppl": round(val_ppl, 2),
                   "lr": round(lr, 8), "grad_norm": round(gnorm, 4),
                   "tokens_per_sec": round(tokens_done / elapsed),
                   "elapsed_s": round(elapsed, 1),
                   "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)
                   if dev == "cuda" else 0.0,
                   "fp16_overflows": overflows}
            history.append(rec)
            print(f"[{step:>6}] tok {tokens_done:>12,} train {rec['train_loss']:6.3f} "
                  f"val {rec['val_loss']:6.3f} ppl {rec['val_ppl']:9.2f} "
                  f"lr {lr:.2e} gn {gnorm:5.2f} {rec['tokens_per_sec']:>7,} tok/s", flush=True)

            # Selection is by validation loss only.
            if val_ce < best_val:
                best_val = val_ce
                torch.save({"config": cfg.__dict__, "state_dict": model.state_dict(),
                            "step": step, "tokens": tokens_done, "val_loss": val_ce,
                            "args": vars(a)}, best_path)

    torch.save({"config": cfg.__dict__, "state_dict": model.state_dict(),
                "step": total_steps, "tokens": tokens_done, "val_loss": history[-1]["val_loss"],
                "args": vars(a)}, final_path)

    samples = sample(model, dev)
    wall = time.perf_counter() - t0
    out = {"run": a.run, "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "config": cfg.__dict__, "args": vars(a),
           "parameters": model.num_parameters(),
           "tokens_trained": tokens_done, "optimizer_steps": total_steps,
           "effective_batch_tokens": tokens_per_step,
           "sampler": a.sampler,
           "epochs_completed": (sampler.epoch + sampler.pos / max(1, len(sampler.order))) if sampler else None,
           # Chinchilla (Hoffmann et al. 2022) found compute-optimal training at
           # roughly D/N = 20 tokens per parameter. Below that a model is
           # data-starved: adding parameters cannot help, because the parameters
           # it already has are undertrained. Recorded per run so the scaling
           # table can say *why* a capacity step did or did not pay off.
           "tokens_per_parameter": round(tokens_done / model.num_parameters(), 3),
           "chinchilla_optimal_tokens": int(20 * model.num_parameters()),
           "chinchilla_ratio": round(tokens_done / (20 * model.num_parameters()), 4),
           "wall_seconds": round(wall, 1), "best_val_loss": round(best_val, 4),
           "best_val_ppl": round(math.exp(best_val), 2),
           "fp16_overflows": overflows,
           "history": history, "samples": samples,
           "deviations_from_paper": [
               "schedule: linear warmup + cosine decay to 10% (paper does not specify)",
               "AdamW betas (0.9, 0.95), weight decay 0.1 on matrices only (paper does not specify)",
               "gradient clipping 1.0 (paper does not specify)",
               "fp16 autocast, not bf16: Turing emulates bf16 at 4.7x the cost",
               f"effective batch {tokens_per_step:,} tokens vs the paper's 524,288",
           ]}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"phase_07_train_{a.run}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[train] best val loss {best_val:.4f} (ppl {math.exp(best_val):.2f}) -> {best_path}")
    print(f"[train] final -> {final_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
