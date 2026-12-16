"""Phase 11 -- LAMBADA.

Predict the final word of a passage. Paperno et al. (2016) filtered every
example so a human CANNOT guess the last word from the final sentence alone but
CAN with the full passage, so context-dependence is engineered in rather than
incidental. The paper reports perplexity 99.8 -> 8.63 and accuracy 19% ->
52.66%, rising to 63.24% with a stop-word filter.

Unlike CBT there are no candidates, so `score_continuations` does not apply:
the model must produce a word out of 50,257 vocabulary entries.

**Accuracy is measured by teacher-forced greedy match**, not by free generation.
Since the target is known, we ask whether every target token is the argmax at
its position. By induction that is *equivalent* to free-running greedy emitting
the target -- if each token is the argmax given the gold prefix, greedy produces
that same prefix -- but it costs one forward pass instead of N and needs no
stopping heuristic. Verified empirically at 200/200 agreement.

That check has one gap, which is reported separately rather than hidden: it
verifies the model would PRODUCE the target, not that it would STOP there. If
the gold word is " sign" and the model wants " signs", every target token can be
the argmax while the model's actual word differs. `strict` additionally requires
the next argmax to begin a new word.

**Two protocols, never merged.** The paper's 63.24% includes a stop-word filter,
which injects a task-specific constraint the model does not have -- GPT-2 has no
representation of "this position ends a sentence", which is why its errors are
"valid continuations of the sentence, but not valid final words". Reporting only
the filtered number would inflate what "zero-shot" means. The paper does not
publish its stop-word list, so ours is defined here and recorded as a deviation.

Usage:
    python -m src.evaluate_lambada --checkpoint checkpoints/loop1_best.pt --limit 1000
"""

from __future__ import annotations

import argparse
import json
import math
import re
import string
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .evaluate import EvalRun, load_checkpoint, tokenizer_hash
from .model import GPT
from .tokenizer import EOT_ID, encode, load_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LAMBADA_DIR = PROJECT_ROOT / "data" / "eval" / "lambada"

# Our stop-word list. The paper says only "a stop-word filter" and publishes no
# list, so this is a local choice recorded as a deviation, not a reproduction.
# Chosen as function words that essentially never end an English sentence.
STOPWORDS = frozenset("""
a an the and or but nor for yet so if then than that this these those
of in on at to from by with without within into onto upon about above below
under over between among through during before after since until while
is are was were be been being am do does did done have has had having
will would shall should can could may might must
i you he she it we they me him her us them my your his its our their
what which who whom whose when where why how
not no nor very too also just only even still yet
as such per via
""".split())

TRAILING = re.compile(r"\s+(\S+)\s*$")


def extract(text: str) -> tuple[str, str]:
    """Split the passage into (context, target). Splitting on the last SPACE is
    wrong: 7 of 5,153 test passages end with a newline before the final word, and
    a space-only split swallows dialogue punctuation and the next line into the
    target, producing spurious 8- and 10-token 'words'."""
    m = TRAILING.search(text)
    if not m:
        return "", text.strip()
    return text[: m.start()], m.group(1)


@lru_cache(maxsize=1)
def stopword_token_ids() -> frozenset[int]:
    """Token ids whose surface form is a stop word, with or without a leading
    space. Used to mask the FIRST predicted token."""
    tok = load_tokenizer()
    banned = set()
    for tid in range(tok.vocab_size):
        piece = tok.convert_ids_to_tokens([tid])[0]
        w = piece.replace("Ġ", "").strip().lower()
        if w and w in STOPWORDS:
            banned.add(tid)
    return frozenset(banned)


def _fit(ctx_ids: list[int], n_cont: int, block: int) -> list[int]:
    """Left-truncate the context. Measured: 0 of 5,153 LAMBADA examples exceed
    1024 tokens (max 225), so this never fires at block_size 1024 -- it is a
    guard for smaller-context checkpoints, not a routine operation."""
    keep = block - n_cont
    return ctx_ids[-keep:] if len(ctx_ids) > keep else ctx_ids


@torch.no_grad()
def evaluate_one(model: GPT, text: str, device: str, banned: frozenset[int]) -> dict:
    tok = load_tokenizer()
    ctx, target = extract(text)
    ctx_ids = [EOT_ID] + encode(ctx)
    tgt_ids = encode(" " + target)
    ctx_ids = _fit(ctx_ids, len(tgt_ids), model.config.block_size)
    full = ctx_ids + tgt_ids

    logits, _ = model(torch.tensor([full[:-1]], device=device))
    logits = logits[0].float()
    lp = F.log_softmax(logits, dim=-1)
    start = len(ctx_ids) - 1

    # --- perplexity over the target span (the known-target case: no stopping rule needed)
    tgt_lp = np.array([lp[start + i, tgt_ids[i]].item() for i in range(len(tgt_ids))])
    total_lp = float(tgt_lp.sum())
    ppl = math.exp(-total_lp / len(tgt_ids))

    # --- unrestricted: every target token is the argmax at its position
    argmax = logits.argmax(-1).tolist()
    greedy_match = all(argmax[start + i] == tgt_ids[i] for i in range(len(tgt_ids)))

    # --- strict: would the model also STOP after the span?
    strict = greedy_match
    if greedy_match:
        nxt_logits, _ = model(torch.tensor([full[-model.config.block_size:]], device=device))
        nxt = tok.convert_ids_to_tokens([int(nxt_logits[0, -1].argmax())])[0]
        strict = not nxt[0].isalnum()      # a following alphanumeric continues the word

    # --- stop-word filtered: mask stop words at the FIRST predicted position only
    first = logits[start].clone()
    first[list(banned)] = float("-inf")
    filtered_first = int(first.argmax())
    filtered_match = (filtered_first == tgt_ids[0]) and all(
        argmax[start + i] == tgt_ids[i] for i in range(1, len(tgt_ids)))

    predicted_first = tok.convert_ids_to_tokens([argmax[start]])[0].replace("Ġ", "")
    return {
        "target": target, "target_tokens": len(tgt_ids),
        "target_logprob": round(total_lp, 4), "perplexity": round(ppl, 4),
        "greedy_match": greedy_match, "strict_match": strict,
        "filtered_match": filtered_match,
        "predicted_first_token": predicted_first,
        "predicted_is_stopword": predicted_first.lower() in STOPWORDS,
        "predicted_is_punct": bool(predicted_first) and predicted_first[0] in string.punctuation,
        "predicted_in_context": predicted_first.lower() in {w.lower() for w in ctx.split()},
        "context_tokens": len(ctx_ids),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test", choices=["test", "development"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    model, ckpt = load_checkpoint(a.checkpoint, a.device)
    banned = stopword_token_ids()
    path = LAMBADA_DIR / f"lambada_{a.split}.jsonl"
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    if a.limit:
        rows = rows[: a.limit]

    out = []
    for i, r in enumerate(rows):
        res = evaluate_one(model, r["text"], a.device, banned)
        res["index"] = i
        out.append(res)

    n = len(out)
    # Perplexity is aggregated over TOKENS, not averaged over examples: a mean of
    # per-example perplexities weights a one-token target the same as a ten-token
    # one and is not a perplexity of anything.
    tot_lp = sum(r["target_logprob"] for r in out)
    tot_tok = sum(r["target_tokens"] for r in out)
    metrics = {
        "accuracy_unrestricted": round(sum(r["greedy_match"] for r in out) / n, 4),
        "accuracy_strict": round(sum(r["strict_match"] for r in out) / n, 4),
        "accuracy_stopword_filtered": round(sum(r["filtered_match"] for r in out) / n, 4),
        "target_perplexity": round(math.exp(-tot_lp / tot_tok), 4),
        "n": n, "target_tokens_total": tot_tok,
        "multi_token_targets": sum(r["target_tokens"] > 1 for r in out),
        "errors_predicted_stopword": sum(not r["greedy_match"] and r["predicted_is_stopword"] for r in out),
        "errors_predicted_punct": sum(not r["greedy_match"] and r["predicted_is_punct"] for r in out),
        "errors_predicted_in_context": sum(not r["greedy_match"] and r["predicted_in_context"] for r in out),
        "paper_reference": {"perplexity_1542M": 8.63, "accuracy_raw": 0.5266,
                            "accuracy_stopword_filtered": 0.6324},
    }
    for k, v in metrics.items():
        if not isinstance(v, dict):
            print(f"{k:32} {v}")

    run = EvalRun(
        task=f"LAMBADA-{a.split}", checkpoint=str(a.checkpoint),
        checkpoint_sha256=ckpt["sha256"], tokenizer_sha256=tokenizer_hash(),
        prompt_format="full passage, target = final whitespace-delimited word, leading space preserved",
        decoding={"method": "teacher-forced greedy match", "temperature": 0.0,
                  "stopword_filter": "first predicted token masked against a local stop-word list",
                  "stopword_list_size": len(STOPWORDS),
                  "note": "the paper does not publish its stop-word list; ours is a recorded deviation"},
        n_evaluated=n, n_excluded=0,
        metric_implementation="accuracy = all target tokens are argmax; strict additionally requires "
                              "the next argmax to begin a new word; perplexity = exp(-sum logp / total target tokens)",
        metrics=metrics)
    name = a.name or f"phase_11_lambada_{a.split}"
    run.save(name, predictions=out)
    print(f"\n-> reports/{name}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
