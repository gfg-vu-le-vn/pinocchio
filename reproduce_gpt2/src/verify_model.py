"""Phase 6 -- Verify initial loss, masking, and overfit.

Seven gates, run in order. A long training run must not start if any fails:
a falling loss cannot compensate for future-token leakage or target
misalignment -- both produce beautiful curves and worthless models.

Gate 1 deserves a note. The expected initial loss is log(vocab_size), but that
holds only when targets are independent of inputs. With **tied embeddings** the
residual stream carries wte[token], so logit_i = x . wte_i peaks at i = the
input token: an untrained GPT-2 already ranks the current token ~155th of
50,257 rather than ~25,000th, a built-in copy prior. Scoring targets == inputs
therefore reports ~9.67 instead of ~10.82 and looks like a broken gate when the
model is fine. This suite scores real next-token targets.

Usage:
    python -m src.verify_model --data data/tokenized/owt_repaired
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .dataset import get_batch, load_split
from .model import GPT, GPTConfig
from .tokenizer import VOCAB_SIZE

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"


def gate_initial_loss(model, x, y) -> dict:
    model.eval()
    with torch.no_grad():
        _, loss = model(x, y)
    expected = math.log(VOCAB_SIZE)
    got = loss.item()
    return {"gate": "1. initial loss near log(vocab_size)",
            "expected": round(expected, 4), "got": round(got, 4),
            "abs_error": round(abs(got - expected), 4),
            "pass": abs(got - expected) < 0.5}


def gate_causal_mask_is_exact(model, x) -> dict:
    model.eval()
    with torch.no_grad():
        _, _, attentions = model(x, need_weights=True)
    T = x.size(1)
    upper = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    worst = max(float(att[:, :, upper].abs().max()) for att in attentions)
    rowsum_err = max(float((att.sum(-1) - 1).abs().max()) for att in attentions)
    return {"gate": "2. attention above the causal diagonal is exactly zero",
            "max_prob_above_diagonal": worst,
            "max_row_sum_error": round(rowsum_err, 8),
            "layers_checked": len(attentions),
            "pass": worst == 0.0}


def gate_no_future_influence(model, x) -> dict:
    """Change the LAST token and require every earlier position's logits to be
    bit-identical. This catches leaks the mask inspection cannot: a bad reshape,
    an off-by-one in position ids, or normalization over the time axis."""
    model.eval()
    x2 = x.clone()
    x2[:, -1] = (x2[:, -1] + 1) % VOCAB_SIZE
    with torch.no_grad():
        l1, _ = model(x)
        l2, _ = model(x2)
    diff = (l1[:, :-1] - l2[:, :-1]).abs().max().item()
    changed = (l1[:, -1] - l2[:, -1]).abs().max().item()
    return {"gate": "3. a future token cannot change earlier-position logits",
            "max_diff_before_change": diff,
            "max_diff_at_changed_position": round(changed, 6),
            "pass": diff == 0.0 and changed > 0.0}


def gate_overfit_one_batch(model, x, y, steps: int | None = None, lr: float = 1e-3) -> dict:
    """Steps scale with the number of tokens to memorize, not with a constant.

    The original 400 was tuned for 8x128 = 1,024 tokens. At 4x1024 = 4,096 the
    same budget reaches loss 0.161 / 95.6% accuracy -- clearly memorizing, but
    short of the thresholds. The correct response is more steps, NOT looser
    thresholds: the gate exists to prove the model CAN drive a fixed batch to
    near-zero loss, and relaxing the bar would retire the only check that
    catches a model too weak to fit anything."""
    if steps is None:
        steps = max(400, int(400 * x.numel() / 1024))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    first = None
    for i in range(steps):
        _, loss = model(x, y)
        if i == 0:
            first = loss.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    final = loss.item()
    model.eval()
    with torch.no_grad():
        logits, _ = model(x, y)
        acc = (logits.argmax(-1) == y).float().mean().item()
    return {"gate": "4/5. one tiny batch overfits; greedy accuracy on it",
            "loss_start": round(first, 4), "loss_end": round(final, 6),
            "greedy_accuracy": round(acc, 4), "steps": steps,
            "pass": final < 0.05 and acc > 0.99}


def gate_save_load_identical(model, x) -> dict:
    model.eval()
    with torch.no_grad():
        before, _ = model(x)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ckpt.pt"
        torch.save({"config": model.config.__dict__, "state_dict": model.state_dict()}, p)
        blob = torch.load(p, map_location="cpu", weights_only=False)
        clone = GPT(GPTConfig(**blob["config"]))
        clone.load_state_dict(blob["state_dict"])
        clone.to(x.device).eval()
        with torch.no_grad():
            after, _ = clone(x)
    diff = (before - after).abs().max().item()
    return {"gate": "6. save/reload produces identical logits in eval mode",
            "max_logit_diff": diff, "pass": diff == 0.0}


def gate_generation_reproducible(model, x) -> dict:
    model.eval()
    prompt = x[:1, :8]
    # The generator must live on the same device as the tensors it samples.
    dev = prompt.device.type
    g1 = torch.Generator(device=dev).manual_seed(1234)
    g2 = torch.Generator(device=dev).manual_seed(1234)
    a = model.generate(prompt, 24, temperature=0.8, top_k=40, generator=g1)
    b = model.generate(prompt, 24, temperature=0.8, top_k=40, generator=g2)
    greedy1 = model.generate(prompt, 24, temperature=0.0)
    greedy2 = model.generate(prompt, 24, temperature=0.0)
    return {"gate": "7. fixed seed + fixed decoding reproduces generation exactly",
            "sampled_identical": bool(torch.equal(a, b)),
            "greedy_identical": bool(torch.equal(greedy1, greedy2)),
            "pass": bool(torch.equal(a, b) and torch.equal(greedy1, greedy2))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg = GPTConfig(block_size=args.block_size)
    data = load_split(Path(args.data), "train")
    xn, yn, _ = get_batch(data, args.batch_size, args.block_size, seed=args.seed)
    x, y = torch.from_numpy(xn), torch.from_numpy(yn)

    results = []
    model = GPT(cfg).to(args.device)
    x, y = x.to(args.device), y.to(args.device)
    results.append(gate_initial_loss(model, x, y))
    results.append(gate_causal_mask_is_exact(model, x))
    results.append(gate_no_future_influence(model, x))
    results.append(gate_save_load_identical(model, x))
    results.append(gate_generation_reproducible(model, x))
    # Overfit last: it mutates the weights, so every other gate must run first.
    results.append(gate_overfit_one_batch(model, x, y))

    ok = all(r["pass"] for r in results)
    out = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "data": args.data, "config": cfg.__dict__,
           "parameters": model.num_parameters(), "all_pass": ok, "gates": results}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "phase_06_gates.json").write_text(json.dumps(out, indent=2) + "\n")

    L = ["# Phase 6 — Model verification gates", "",
         f"Generated {out['generated_utc']} by `src/verify_model.py`.", "",
         f"Model: {model.num_parameters():,} parameters, "
         f"n_layer={cfg.n_layer} n_head={cfg.n_head} n_embd={cfg.n_embd} "
         f"block_size={cfg.block_size}, tied embeddings={cfg.tie_embeddings}.",
         f"Batch drawn from `{args.data}` with seed {args.seed}.", "",
         f"**Overall: {'ALL GATES PASS' if ok else 'FAILURE — do not start a long run'}**", "",
         "| Gate | Result | Evidence |", "|---|---|---|"]
    for r in results:
        ev = ", ".join(f"{k}={v}" for k, v in r.items() if k not in ("gate", "pass"))
        L.append(f"| {r['gate']} | {'PASS' if r['pass'] else 'FAIL'} | {ev} |")
    L += ["", "## Note on gate 1", "",
          "The expected initial loss is log(vocab_size) = 10.8249, but only when targets",
          "are independent of inputs. Tied embeddings put wte[token] into the residual",
          "stream, so logit_i = x . wte_i peaks at the input token: at initialization the",
          "model ranks the current token ~155th of 50,257, a built-in copy prior. Scoring",
          "targets == inputs reports ~9.67 and looks like a failure when nothing is wrong.",
          "This suite scores real next-token targets.", ""]
    (REPORTS_DIR / "phase_06_gates.md").write_text("\n".join(L) + "\n")

    for r in results:
        print(f"[{'PASS' if r['pass'] else 'FAIL'}] {r['gate']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
