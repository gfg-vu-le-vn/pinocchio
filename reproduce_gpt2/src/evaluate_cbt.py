"""Phase 10 -- Children's Book Test.

Each example gives 20 context sentences and a 21st sentence with one word
replaced by XXXXX, plus 10 candidate words. Random choice scores 10%; that is
the floor any result must clear before it means anything.

**The scoring rule is the paper's, and it is not the obvious one.** §3.2:
"we compute the probability of each choice and the rest of the sentence
conditioned on this choice according to the LM, and predict the one with the
highest probability." So the scored span is the candidate AND everything after
it in the 21st sentence:

    context(20 sentences) + query_prefix   <- conditioning, not scored
    candidate + query_suffix               <- scored

Scoring the candidate alone would throw away most of the evidence. In
    "Do you think she will see that young XXXXX sitting under the tree?"
the words `sitting under the tree` are what make `man` beat `maiden`; the
candidate in isolation is nearly uninformative.

**Detokenization.** CBT ships Penn-Treebank-tokenized text: `-LRB- 3 -RRB-`
for "(3)", backtick quotes, and spaces before punctuation. GPT-2 never saw
prose shaped this way, so a raw score partly measures how alien the formatting
is. The paper uses invertible de-tokenizers and reports gains of 2.5-5
perplexity from them. Both raw and detokenized are scored here and reported
separately: reporting only the detokenized number hides a domain-adaptation
step inside a zero-shot claim, and reporting only the raw number understates
the model.

**Which split.** The paper reports VALIDATION for CBT because one test book,
The Jungle Book, overlapped WebText. Validation is the primary number here for
comparability; test is reported alongside with the overlap caveat attached.

Usage:
    python -m src.evaluate_cbt --checkpoint checkpoints/loop1_best.pt \
        --subset CN --split valid --limit 500
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from .evaluate import (EvalRun, load_checkpoint, pick, score_continuations,
                       sha256_file, tokenizer_hash)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CBT_DIR = PROJECT_ROOT / "data" / "eval" / "cbt" / "CBTest" / "data"
RANDOM_BASELINE = 0.10          # 10 candidates

FILES = {
    ("CN", "valid"): "cbtest_CN_valid_2000ex.txt",
    ("CN", "test"): "cbtest_CN_test_2500ex.txt",
    ("NE", "valid"): "cbtest_NE_valid_2000ex.txt",
    ("NE", "test"): "cbtest_NE_test_2500ex.txt",
    # V and P are NOT reported by the paper. CBT has four subsets; the paper
    # uses only CN and NE because verbs and prepositions are largely solvable
    # from local syntax -- "he ___ to the store" constrains the verb without any
    # of the 20 context sentences -- so they sit near ceiling and carry no signal
    # about long-range memory, which is what CBT was built to probe. They are
    # included here as a CONTROL: if V/P score much higher than CN/NE, that
    # confirms the model is using local syntax rather than context.
    ("V", "valid"): "cbtest_V_valid_2000ex.txt",
    ("V", "test"): "cbtest_V_test_2500ex.txt",
    ("P", "valid"): "cbtest_P_valid_2000ex.txt",
    ("P", "test"): "cbtest_P_test_2500ex.txt",
}

# Penn Treebank -> natural text. Invertible in the sense that matters: it only
# removes tokenization artifacts, it does not add or drop content words.
_BRACKETS = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]",
             "-LCB-": "{", "-RCB-": "}"}


def detokenize(text: str) -> str:
    for k, v in _BRACKETS.items():
        text = text.replace(k, v)
    text = text.replace("``", '"').replace("''", '"')
    text = re.sub(r"\s+([,.;:!?%])", r"\1", text)          # ` ,` -> `,`
    text = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    text = re.sub(r"\$\s+", "$", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_cbt(path: Path):
    """Yield {'context', 'prefix', 'suffix', 'answer', 'candidates'}."""
    block: list[str] = []
    for line in path.open(encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip():
            if len(block) >= 21:
                yield _make_example(block)
            block = []
            continue
        block.append(line)
    if len(block) >= 21:
        yield _make_example(block)


def _make_example(block: list[str]) -> dict:
    context = " ".join(l.split(" ", 1)[1] for l in block[:20])
    parts = block[20].split("\t")
    query = parts[0].split(" ", 1)[1]
    answer = parts[1].strip()
    candidates = [c for c in parts[-1].strip().split("|") if c]
    prefix, _, suffix = query.partition("XXXXX")
    return {"context": context, "prefix": prefix, "suffix": suffix,
            "answer": answer, "candidates": candidates}


def evaluate_example(model, ex: dict, device: str, normalization: str,
                     detok: bool) -> dict:
    ctx = ex["context"] + " " + ex["prefix"]
    suffix = ex["suffix"]
    if detok:
        ctx, suffix = detokenize(ctx), detokenize(suffix)
        cands = [detokenize(c) for c in ex["candidates"]]
        answer = detokenize(ex["answer"])
    else:
        cands, answer = ex["candidates"], ex["answer"]
    # A leading space matters: GPT-2's BPE encodes " man" and "man" as different
    # tokens, and mid-sentence the word is preceded by a space.
    scored = score_continuations(model, ctx.rstrip(), [" " + c for c in cands],
                                 device=device, suffix=" " + suffix if suffix else "")
    best = pick(scored, normalization)
    predicted = best["candidate"].strip()
    return {"predicted": predicted, "answer": answer,
            "correct": predicted == answer,
            "scores": {s["candidate"].strip(): round(s["total_logprob"], 3) for s in scored},
            "context_tokens_used": scored[0]["context_tokens_used"],
            "context_tokens_dropped": scored[0]["context_tokens_dropped"]}


def binomial_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval. With 2000 examples a percentage point is 20 examples;
    the interval keeps small differences from being read as real."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--subset", default="CN", choices=["CN", "NE", "V", "P", "both", "all"])
    ap.add_argument("--split", default="valid", choices=["valid", "test", "both"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--normalization", default="total", choices=["total", "mean"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    model, ckpt_meta = load_checkpoint(a.checkpoint, a.device)
    subsets = {"both": ["CN", "NE"], "all": ["CN", "NE", "V", "P"]}.get(a.subset, [a.subset])
    splits = ["valid", "test"] if a.split == "both" else [a.split]

    all_metrics = {}
    for subset in subsets:
        for split in splits:
            path = CBT_DIR / FILES[(subset, split)]
            if not path.exists():
                print(f"missing {path}"); continue
            examples = list(parse_cbt(path))
            if a.limit:
                examples = examples[: a.limit]

            rows, excluded = [], {}
            for mode in ("raw", "detok"):
                correct = 0
                n = 0
                for i, ex in enumerate(examples):
                    if len(ex["candidates"]) != 10:
                        excluded["candidate_count_not_10"] = excluded.get("candidate_count_not_10", 0) + 1
                        continue
                    r = evaluate_example(model, ex, a.device, a.normalization,
                                         detok=(mode == "detok"))
                    r.update({"index": i, "mode": mode})
                    rows.append(r)
                    correct += r["correct"]; n += 1
                lo, hi = binomial_ci(correct, n)
                all_metrics[f"{subset}_{split}_{mode}"] = {
                    "accuracy": round(correct / max(n, 1), 4),
                    "correct": correct, "n": n,
                    "ci95": [round(lo, 4), round(hi, 4)],
                    "random_baseline": RANDOM_BASELINE,
                    "beats_random": (correct / max(n, 1)) > RANDOM_BASELINE,
                }
                print(f"[{subset} {split} {mode:5}] {correct}/{n} = "
                      f"{100*correct/max(n,1):.2f}%  CI95 [{100*lo:.2f}, {100*hi:.2f}]")

            run = EvalRun(
                task=f"CBT-{subset}-{split}",
                checkpoint=str(a.checkpoint),
                checkpoint_sha256=ckpt_meta["sha256"],
                tokenizer_sha256=tokenizer_hash(),
                prompt_format="20 context sentences + query prefix | scored: candidate + query suffix",
                decoding={"method": "candidate scoring, no sampling",
                          "normalization": a.normalization,
                          "detokenized_variant": True},
                n_evaluated=all_metrics[f"{subset}_{split}_raw"]["n"],
                n_excluded=sum(excluded.values()),
                exclusion_reasons=excluded,
                metric_implementation="accuracy = argmax_c logP(c + rest_of_sentence | context) == answer; "
                                      "Wilson 95% interval",
                metrics={k: v for k, v in all_metrics.items() if k.startswith(f"{subset}_{split}")},
            )
            # --name is a PREFIX, not a filename: with --subset all this loop runs
            # four times, and a fixed name would overwrite three of the reports.
            name = f"{a.name}_{subset}_{split}" if a.name else f"phase_10_cbt_{subset}_{split}"
            run.save(name, predictions=rows)
            print(f"  -> reports/{name}.json")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
