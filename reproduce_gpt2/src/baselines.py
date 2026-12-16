"""Phase 4 -- Dumb baselines.

Three numbers the Transformer must beat, all measured on the SAME validation
tokens the model is scored on. Without them, a falling loss curve is
uninterpretable: 4.5 nats could be a triumph or a failure depending on what a
frequency table already achieves.

  1. Uniform  -- every token equally likely. Cross-entropy is exactly
                 log(vocab_size); no data needed. This is the "model learned
                 nothing at all" line.
  2. Unigram  -- probability depends only on token frequency. Beating uniform
                 only proves the model learned which tokens are common.
  3. Bigram   -- probability depends only on the previous token. This is the
                 real floor for a *context-using* model: a Transformer that
                 barely beats bigram has learned almost nothing about context
                 beyond one position.

Perplexity = exp(mean next-token cross-entropy). Comparable only when the
tokenization and prediction unit match, which is why these are computed with
the same tokenizer and the same uint16 streams as training.

Smoothing: the bigram model is interpolated with the unigram distribution,
P(c|p) = L * P_bigram(c|p) + (1 - L) * P_unigram(c). Without interpolation an
unseen validation bigram gets probability zero and cross-entropy is infinite --
which would say more about the smoothing choice than about the corpus.

Usage:
    python -m src.baselines --data data/tokenized/owt_repaired
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .tokenizer import VOCAB_SIZE

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"


def load(data_dir: Path, split: str) -> np.ndarray:
    return np.memmap(data_dir / f"{split}.bin", dtype=np.uint16, mode="r")


def uniform_baseline() -> dict:
    ce = math.log(VOCAB_SIZE)
    return {"name": "uniform", "cross_entropy": ce, "perplexity": math.exp(ce)}


def unigram_baseline(train: np.ndarray, val: np.ndarray, alpha: float = 1.0) -> dict:
    counts = np.bincount(np.asarray(train, dtype=np.int64), minlength=VOCAB_SIZE).astype(np.float64)
    probs = (counts + alpha) / (counts.sum() + alpha * VOCAB_SIZE)   # add-alpha
    logp = np.log(probs)
    ce = float(-logp[np.asarray(val, dtype=np.int64)].mean())
    return {
        "name": "unigram", "cross_entropy": ce, "perplexity": math.exp(ce),
        "add_alpha": alpha,
        "distinct_tokens_seen": int((counts > 0).sum()),
        "vocab_coverage": float((counts > 0).sum() / VOCAB_SIZE),
    }


def bigram_baseline(train: np.ndarray, val: np.ndarray, lam: float = 0.9,
                    alpha: float = 1.0) -> dict:
    """Interpolated bigram. Counts are held sparsely: a dense 50,257 x 50,257
    table would be 2.5 billion cells, while the corpus can contain at most
    len(train) distinct bigrams."""
    tr = np.asarray(train, dtype=np.int64)
    uni_counts = np.bincount(tr, minlength=VOCAB_SIZE).astype(np.float64)
    uni = (uni_counts + alpha) / (uni_counts.sum() + alpha * VOCAB_SIZE)

    keys = tr[:-1] * VOCAB_SIZE + tr[1:]
    uniq, cnt = np.unique(keys, return_counts=True)
    prev_totals = np.bincount(tr[:-1], minlength=VOCAB_SIZE).astype(np.float64)

    va = np.asarray(val, dtype=np.int64)
    vkeys = va[:-1] * VOCAB_SIZE + va[1:]
    idx = np.searchsorted(uniq, vkeys)
    idx_clipped = np.clip(idx, 0, len(uniq) - 1)
    hit = uniq[idx_clipped] == vkeys
    bigram_counts = np.where(hit, cnt[idx_clipped], 0).astype(np.float64)

    denom = prev_totals[va[:-1]]
    p_bigram = np.divide(bigram_counts, denom, out=np.zeros_like(bigram_counts),
                         where=denom > 0)
    p = lam * p_bigram + (1.0 - lam) * uni[va[1:]]
    ce = float(-np.log(p).mean())
    return {
        "name": "bigram", "cross_entropy": ce, "perplexity": math.exp(ce),
        "interpolation_lambda": lam, "add_alpha": alpha,
        "distinct_bigrams_in_train": int(len(uniq)),
        "val_bigrams_seen_in_train": float(hit.mean()),
        "note": "scored on len(val)-1 positions; the first validation token has no predecessor",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--lam", type=float, default=0.9)
    ap.add_argument("--fit-tokens", default="all",
                    help="comma list of training-token budgets to fit on, e.g. '10000000,all'. "
                         "A baseline fitted on MORE data than the model saw is not a comparator "
                         "for that model -- it answers a different question.")
    args = ap.parse_args()

    d = Path(args.data)
    train, val = load(d, "train"), load(d, "val")

    budgets = []
    for tok in args.fit_tokens.split(","):
        tok = tok.strip()
        budgets.append(len(train) if tok == "all" else min(int(tok), len(train)))

    results = [uniform_baseline()]
    for n in budgets:
        tr = train[:n]
        for fn in (unigram_baseline, bigram_baseline):
            r = fn(tr, val) if fn is unigram_baseline else fn(tr, val, args.lam)
            r["fit_tokens"] = int(n)
            r["name"] = f"{r['name']}@{n/1e6:.0f}M"
            results.append(r)

    meta = json.loads((d / "meta.json").read_text())
    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": str(d), "train_tokens": int(len(train)), "val_tokens": int(len(val)),
        "vocab_size": VOCAB_SIZE, "baselines": results,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "phase_04_baselines.json").write_text(json.dumps(out, indent=2) + "\n")

    L = ["# Phase 4 — Dumb baselines", "",
         f"Generated {out['generated_utc']} by `src/baselines.py`.", "",
         f"Corpus `{d}` — {len(train):,} train tokens, {len(val):,} validation tokens,",
         f"vocabulary {VOCAB_SIZE:,}, same uint16 streams the model trains on.", "",
         "| Baseline | Fitted on | Cross-entropy (nats) | Perplexity |", "|---|---:|---:|---:|"]
    for r in results:
        fit = f"{r['fit_tokens']/1e6:,.0f}M" if "fit_tokens" in r else "—"
        L.append(f"| {r['name']} | {fit} | {r['cross_entropy']:.4f} | {r['perplexity']:,.1f} |")
    L += ["", "## Matched data, or the comparison is invalid", "",
          "A baseline fitted on the full training split is **not** a comparator for a model",
          "trained on a fraction of it. Loop 1 saw 10M tokens; the bigram fitted on the full",
          "66M split reaches 297.7 perplexity and appears to beat the Transformer's 396.7,",
          "while the bigram fitted on the same 10M reaches 432.3 and loses to it. Same model,",
          "same validation set, opposite conclusion -- the only thing that changed was how much",
          "data the *baseline* was given. Always quote the row whose `Fitted on` matches the",
          "model's training tokens."]
    L += ["", "## What each number licenses you to claim", "",
          f"- Beating **uniform** ({results[0]['perplexity']:,.0f} ppl) means the model learned *something*.",
          f"- Beating **unigram** ({results[1]['perplexity']:,.0f} ppl) means it learned which tokens are common.",
          f"- Beating **bigram** ({results[2]['perplexity']:,.0f} ppl) is the first evidence it uses context "
          "beyond the immediately preceding token. A Transformer that lands near bigram has a bug, not a result.",
          "",
          "## Details", "",
          f"- unigram: {results[1]['distinct_tokens_seen']:,} of {VOCAB_SIZE:,} vocabulary entries "
          f"appear in training ({100*results[1]['vocab_coverage']:.1f}% coverage), add-α = {results[1]['add_alpha']}",
          f"- bigram: {results[2]['distinct_bigrams_in_train']:,} distinct bigrams in training; "
          f"{100*results[2]['val_bigrams_seen_in_train']:.1f}% of validation bigrams were seen in training; "
          f"interpolation λ = {results[2]['interpolation_lambda']}", ""]
    (REPORTS_DIR / "phase_04_baselines.md").write_text("\n".join(L) + "\n")
    for r in results:
        print(f"{r['name']:9} CE {r['cross_entropy']:7.4f} nats   ppl {r['perplexity']:12,.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
