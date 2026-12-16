"""Phase 12 -- Winograd Schema Challenge.

Resolve an ambiguous pronoun by substituting each candidate referent and taking
the more probable sentence. The schemas come in minimal pairs built so that no
statistical shortcut works on both halves:

    "The city councilmen refused the demonstrators a permit because they
     FEARED violence."      -> they = the councilmen
    "The city councilmen refused the demonstrators a permit because they
     ADVOCATED violence."   -> they = the demonstrators

One word changes and the referent flips. Syntax and word frequencies are
essentially identical, so only world knowledge separates them.

**Two scoring methods, both reported**, following the paper ("we visualize the
performance of our models with both full and partial scoring techniques"):

  full     -- log P(entire sentence with the substitution)
  partial  -- log P(text AFTER the pronoun | text before + substitution)

The shared prefix does not cancel in full scoring, because the substituted
phrases differ in length and in their own probability: "The city councilmen"
contributes its own log-probability, which is noise with respect to the
question. Partial scoring drops that term. The two can disagree, which is why
the paper reports both instead of choosing.

**Statistics.** The benchmark is 273 examples. One example is 0.37 percentage
points, so a 2-point gap between models is 5 examples and the 95% interval
around 70% is about +-5.4 points. Every number here carries the exact count and
a Wilson interval; a bare percentage on 273 examples invites over-reading.
Random choice is 50%, not 10% as in CBT -- the risk here is that a model which
learned nothing still looks respectable.

**273 of 285.** The collection ships 285 schemas; the standard benchmark is 273.
The final 12 (indices 273-284) are later appends from different contributors
(Sabri Meeran, "coming out of a Facebook discussion"), and two carry mojibake in
the source text. Taking the first 273 in document order is therefore a
documented, deterministic rule with evidence behind it -- but it is OUR rule,
and if the paper's 273 differ, the denominators differ and the comparison is
void. Both N=273 and N=285 are reported.

Usage:
    python -m src.evaluate_winograd --checkpoint checkpoints/loop1_tiny_best.pt
"""

from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

from .evaluate import EvalRun, load_checkpoint, sequence_logprob, tokenizer_hash
from .evaluate_cbt import binomial_ci
from .evaluate import score_continuations

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WSC_XML = PROJECT_ROOT / "data" / "eval" / "wsc273" / "WSCollection.xml"
CANONICAL_N = 273
RANDOM_BASELINE = 0.50

LEADING_DET = re.compile(r"^(The|A|An)\b")


def norm(s: str | None) -> str:
    return " ".join((s or "").split())


def parse_schemas(path: Path = WSC_XML) -> list[dict]:
    root = ET.parse(path).getroot()
    out = []
    for i, sc in enumerate(root):
        t = sc.find("text")
        answers = [norm(a.text) for a in sc.find("answers")]
        correct = norm(sc.find("correctAnswer").text).rstrip(".").upper()
        out.append({
            "index": i,
            "txt1": norm(t.find("txt1").text),
            "pron": norm(t.find("pron").text),
            "txt2": norm(t.find("txt2").text),
            "answers": answers,
            "correct_letter": correct,
            "correct": answers[0] if correct == "A" else answers[1],
            "source": norm(sc.find("source").text),
        })
    return out


def substitute(txt1: str, candidate: str, txt2: str) -> tuple[str, str]:
    """Return (prefix, suffix) with the candidate spliced in where the pronoun was.

    The pronoun is lower-case mid-sentence, so a candidate beginning with a
    determiner is lower-cased to match: "because The city councilmen feared" is
    not English and would be scored as the anomaly it is. Proper nouns ("Alice")
    keep their capital, which is why only leading determiners are touched."""
    cand = candidate
    if txt1 and not txt1.rstrip().endswith((".", "!", "?")):
        cand = LEADING_DET.sub(lambda m: m.group(1).lower(), cand)
    prefix = f"{txt1} {cand}".strip()
    return prefix, txt2


@torch.no_grad()
def evaluate_schema(model, sc: dict, device: str) -> dict:
    scores = {"full": [], "partial": []}
    for cand in sc["answers"]:
        prefix, suffix = substitute(sc["txt1"], cand, sc["txt2"])
        full_sentence = f"{prefix} {suffix}".strip()
        scores["full"].append(sequence_logprob(model, full_sentence, device)["total_logprob"])
        # partial: only the text AFTER the pronoun, conditioned on the substitution
        part = score_continuations(model, prefix, [" " + suffix], device=device)[0]
        scores["partial"].append(part["total_logprob"])

    res = {"index": sc["index"], "correct": sc["correct"], "answers": sc["answers"]}
    for method in ("full", "partial"):
        pick_i = 0 if scores[method][0] > scores[method][1] else 1
        res[f"{method}_predicted"] = sc["answers"][pick_i]
        res[f"{method}_correct"] = sc["answers"][pick_i] == sc["correct"]
        res[f"{method}_scores"] = [round(x, 3) for x in scores[method]]
    return res


def summarize(rows: list[dict], label: str) -> dict:
    n = len(rows)
    out = {"n": n}
    for method in ("full", "partial"):
        k = sum(r[f"{method}_correct"] for r in rows)
        lo, hi = binomial_ci(k, n)
        out[method] = {"correct": k, "n": n, "accuracy": round(k / n, 4),
                       "ci95": [round(lo, 4), round(hi, 4)],
                       "random_baseline": RANDOM_BASELINE,
                       "above_chance": lo > RANDOM_BASELINE}
        print(f"[{label:>4} {method:>7}] {k}/{n} = {100*k/n:.2f}%  "
              f"CI95 [{100*lo:.2f}, {100*hi:.2f}]  "
              f"{'ABOVE chance' if lo > RANDOM_BASELINE else 'not distinguishable from chance'}")
    agree = sum(r["full_correct"] == r["partial_correct"] for r in rows)
    out["methods_agree"] = agree
    out["methods_disagree"] = n - agree
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--name", default="phase_12_winograd")
    a = ap.parse_args()

    model, ckpt = load_checkpoint(a.checkpoint, a.device)
    schemas = parse_schemas()
    rows = [evaluate_schema(model, sc, a.device) for sc in schemas]

    metrics = {
        "wsc273": summarize(rows[:CANONICAL_N], "273"),
        "all285": summarize(rows, "285"),
        "paper_reference": {"accuracy_1542M": 0.7070, "n": 273},
    }
    print(f"\nmethods disagree on {metrics['wsc273']['methods_disagree']} of {CANONICAL_N} schemas")

    EvalRun(
        task="Winograd Schema Challenge",
        checkpoint=str(a.checkpoint), checkpoint_sha256=ckpt["sha256"],
        tokenizer_sha256=tokenizer_hash(),
        prompt_format="pronoun replaced by each candidate referent; leading determiner lower-cased mid-sentence",
        decoding={"method": "candidate scoring, no sampling",
                  "scoring": ["full (whole sentence)", "partial (text after the pronoun)"]},
        n_evaluated=CANONICAL_N, n_excluded=len(schemas) - CANONICAL_N,
        exclusion_reasons={"later_appends_indices_273_284": len(schemas) - CANONICAL_N},
        metric_implementation="accuracy = argmax_candidate logP == correct referent; Wilson 95% interval; "
                              "273-schema subset is the first 273 in document order (OUR rule, see module docstring)",
        metrics=metrics,
    ).save(a.name, predictions=rows)
    print(f"-> reports/{a.name}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
