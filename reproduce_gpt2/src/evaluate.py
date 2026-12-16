"""Phase 8 -- Shared evaluation harness.

Built once and reused by every later phase (9 through 17). The point of a
shared harness is not convenience: it is that a scoring bug found in Phase 13
would otherwise leave Phases 9 to 12 quietly wrong, with no way to tell which
numbers were affected.

Provides:
  - checkpoint and tokenizer loading, both content-hashed
  - batched sequence log-probability
  - candidate-continuation scoring (the CBT/Winograd/LAMBADA primitive)
  - greedy and top-k generation under a fixed seed protocol
  - raw prediction export
  - training-set overlap reporting (the Phase 17 primitive)
  - an EvalRun record that every report must carry

On normalization, which decides more benchmark scores than any model change:
scoring a candidate by TOTAL log-probability favours short candidates, since
every extra token subtracts. Scoring by MEAN log-probability per token removes
the length bias but then favours candidates made of frequent tokens. Both are
computed and reported; a phase must state which it used and why. The paper's
CBT rule is total log-probability of the candidate AND the rest of the
sentence, which is a third choice again.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import GPT, GPTConfig
from .tokenizer import EOT_ID, decode, encode, load_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def tokenizer_hash() -> str:
    """Hash the merge table, not the library version: two transformers releases
    can ship the same tokenizer, and the same release can ship different files."""
    tok = load_tokenizer()
    vocab = json.dumps(tok.get_vocab(), sort_keys=True).encode()
    return hashlib.sha256(vocab).hexdigest()


@dataclass
class EvalRun:
    """Provenance every evaluation report must carry."""
    task: str
    checkpoint: str
    checkpoint_sha256: str
    tokenizer_sha256: str
    prompt_format: str
    decoding: dict
    n_evaluated: int = 0
    n_excluded: int = 0
    exclusion_reasons: dict = field(default_factory=dict)
    metric_implementation: str = ""
    metrics: dict = field(default_factory=dict)
    generated_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def save(self, name: str, predictions: list[dict] | None = None) -> Path:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        p = REPORTS_DIR / f"{name}.json"
        p.write_text(json.dumps(asdict(self), indent=2) + "\n")
        if predictions is not None:
            (REPORTS_DIR / f"{name}_predictions.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in predictions) + "\n")
        return p


def load_checkpoint(path: str | Path, device: str = "cuda") -> tuple[GPT, dict]:
    path = Path(path)
    blob = torch.load(path, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**blob["config"]))
    model.load_state_dict(blob["state_dict"])
    model.to(device).eval()
    meta = {k: v for k, v in blob.items() if k != "state_dict"}
    meta["sha256"] = sha256_file(path)
    meta["path"] = str(path)
    return model, meta


@torch.no_grad()
def token_logprobs(model: GPT, ids: list[int], device: str = "cuda") -> np.ndarray:
    """Log P(token_t | token_<t) for t = 1..len-1. Length len(ids) - 1: the first
    token is conditioned on nothing and has no score."""
    block = model.config.block_size
    ids = ids[:block]
    x = torch.tensor([ids[:-1]], device=device)
    y = torch.tensor([ids[1:]], device=device)
    logits, _ = model(x)
    lp = F.log_softmax(logits.float(), dim=-1)
    return lp[0, torch.arange(y.size(1)), y[0]].cpu().numpy()


@torch.no_grad()
def sequence_logprob(model: GPT, text: str, device: str = "cuda",
                     prepend_eot: bool = True) -> dict:
    ids = ([EOT_ID] if prepend_eot else []) + encode(text)
    lps = token_logprobs(model, ids, device)
    total = float(lps.sum())
    return {"total_logprob": total, "n_scored_tokens": int(len(lps)),
            "mean_logprob": total / max(len(lps), 1),
            "perplexity": math.exp(-total / max(len(lps), 1))}


@torch.no_grad()
def score_continuations(model: GPT, context: str, candidates: list[str],
                        device: str = "cuda", suffix: str = "") -> list[dict]:
    """Score each candidate inserted into the context, optionally followed by a
    fixed suffix (the paper's CBT rule scores the candidate AND the remainder of
    the sentence). Only the candidate+suffix tokens are scored; context tokens
    are conditioning, not evidence, and including them would score the same
    context repeatedly and drown the candidate's contribution."""
    out = []
    ctx_ids = [EOT_ID] + encode(context)
    block = model.config.block_size
    for cand in candidates:
        cont = encode(cand + suffix)
        if len(cont) + 1 >= block:
            raise ValueError(f"continuation of {len(cont)} tokens does not fit block_size {block}")
        # Truncate the CONTEXT from the LEFT, never the right. The scored region
        # sits at the end of the sequence; trimming from the front would drop the
        # query and score a continuation against unrelated text -- silently, with
        # no error and a plausible-looking number.
        keep = block - len(cont)
        ctx = ctx_ids[-keep:] if len(ctx_ids) > keep else ctx_ids
        full = ctx + cont
        lps = token_logprobs(model, full, device)
        scored = lps[len(ctx) - 1:]              # only the candidate + suffix region
        total = float(scored.sum())
        out.append({"candidate": cand, "total_logprob": total,
                    "n_tokens": int(len(scored)),
                    "mean_logprob": total / max(len(scored), 1),
                    "context_tokens_used": int(len(ctx)),
                    "context_tokens_dropped": int(max(0, len(ctx_ids) - keep))})
    return out


def pick(scored: list[dict], normalization: str = "total") -> dict:
    key = {"total": "total_logprob", "mean": "mean_logprob"}[normalization]
    return max(scored, key=lambda r: r[key])


@torch.no_grad()
def generate(model: GPT, prompt: str, max_new_tokens: int = 64, *,
             temperature: float = 0.0, top_k: int | None = None,
             seed: int = 1234, device: str = "cuda", prepend_eot: bool = True) -> str:
    ids = torch.tensor([([EOT_ID] if prepend_eot else []) + encode(prompt)], device=device)
    g = torch.Generator(device=device).manual_seed(seed) if temperature > 0 else None
    out = model.generate(ids, max_new_tokens, temperature=temperature,
                         top_k=top_k, generator=g)
    return decode(out[0, ids.size(1):].tolist())


def normalized_ngrams(text: str, n: int = 8) -> set[str]:
    import re
    toks = re.sub(r"[^\w\s]", " ", text.lower()).split()
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def overlap_report(eval_texts: list[str], train_jsonl: Path, n: int = 8,
                   max_train_docs: int | None = None) -> dict:
    """Phase 17's primitive, exposed here so every task can report contamination
    alongside its score instead of as a separate late audit."""
    train_grams: set[str] = set()
    with Path(train_jsonl).open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if max_train_docs is not None and i >= max_train_docs:
                break
            try:
                train_grams |= normalized_ngrams(json.loads(line).get("text", ""), n)
            except json.JSONDecodeError:
                continue
    per_example, heavy = [], 0
    for t in eval_texts:
        g = normalized_ngrams(t, n)
        frac = len(g & train_grams) / len(g) if g else 0.0
        per_example.append(frac)
        heavy += frac > 0.5
    arr = np.array(per_example) if per_example else np.array([0.0])
    return {"ngram_n": n, "train_ngrams": len(train_grams),
            "examples": len(eval_texts),
            "mean_overlap": float(arr.mean()), "median_overlap": float(np.median(arr)),
            "p95_overlap": float(np.percentile(arr, 95)), "max_overlap": float(arr.max()),
            "examples_with_any_overlap": int((arr > 0).sum()),
            "examples_over_50pct": int(heavy),
            "per_example": per_example}
