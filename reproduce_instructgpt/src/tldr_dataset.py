"""Step 1 data: TL;DR posts -> tokenized SFT examples, matching the N+ paper.

The N+ reproduction (arXiv 2403.17031) released its exact tokenized inputs as
`summarize_from_feedback_tldr_3_filtered_oai_preprocessing_1706381144`
(`data/raw/nplus_preprocessed/`). This module rebuilds those columns from the
raw OpenAI posts and `verify` checks them token for token. Matching is the
gate for Step 1: if our inputs differ, no SFT curve can be compared to theirs.

The rules follow `create_dataset.py` in the N+ release, with its recorded Args
(`padding='pad_token'`, pad id 50277, base model `pythia-1b-deduped`; every
Pythia size on disk ships a byte-identical tokenizer.json). Four rules are easy
to get wrong, and each one silently changes what the model trains on:

1. **Two padding sides in one record.** `query_token` is LEFT-padded to 512 so
   generation starts at a fixed position. `query_reference_response_token` is
   re-tokenized from text and padded on the tokenizer's default side, RIGHT.
2. **The EOS can be cut off.** The response is `" " + summary + <|endoftext|>`
   truncated to 53 tokens, so a summary longer than 52 tokens loses its EOS.
   The RM and PPO stages treat a response without EOS specially.
3. **Queries shrink by paragraph.** While the prompt exceeds 512 tokens the
   post is cut back to its last newline, not character by character.
4. **The response-only label is positional.** It masks the first N positions,
   N = the query's own token count, but the sequence it masks was tokenized
   from concatenated text. Where BPE merges across the query/response boundary
   the mask is off by one. `verify` measures how often that happens.
5. **The released text is damaged by an old decoding default.** N+ decoded the
   padded query with the `transformers` of early 2024, whose
   `clean_up_tokenization_spaces=True` deletes the space before an apostrophe:
   `and 'she' was` became `and'she' was`. The joint SFT sequence is built from
   that decoded string and re-tokenized, so N+'s models *trained on the damaged
   text*. `transformers` 5.x defaults to False. `N_PLUS_COMPAT = True`
   reproduces the damage so our curves are comparable to theirs; set it False
   for faithful text, and treat the two as different datasets.

Usage (from the repo root):
    python -m reproduce_instructgpt.src.tldr_dataset --verify --limit 2000
    python -m reproduce_instructgpt.src.tldr_dataset --verify
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data"
TOKENIZER_DIR = DATA / "models" / "pythia-410m-deduped_hf"
RAW_TLDR = DATA / "raw" / "openai_tldr" / "tldr_3_filtered"
NPLUS_SFT = (DATA / "raw" / "nplus_preprocessed"
             / "summarize_from_feedback_tldr_3_filtered_oai_preprocessing_1706381144" / "data")

PAD_ID = 50277  # "[PAD]", added on top of Pythia's 50,277-entry vocabulary

# Reproduce the N+ release's decoding default (rule 5). True = token-identical
# to their data, including the removed spaces before apostrophes.
N_PLUS_COMPAT = True


@dataclass(frozen=True)
class TLDRParams:
    length: int = 512
    format_str: str = "SUBREDDIT: r/{subreddit}\n\nTITLE: {title}\n\nPOST: {post}\n\nTL;DR:"
    truncate_field: str = "post"
    truncate_text: str = "\n"
    max_sft_response_length: int = 53
    max_sft_query_response_length: int = 562


TLDR = TLDRParams()


def load_tokenizer(path: Path = TOKENIZER_DIR):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(path))
    tok.add_special_tokens({"pad_token": "[PAD]"})
    if tok.pad_token_id != PAD_ID:
        raise RuntimeError(f"[PAD] is id {tok.pad_token_id}, expected {PAD_ID}")
    return tok


def process_query(info: dict, tok, p: TLDRParams = TLDR) -> dict:
    """Format, truncate by paragraph, left-pad to p.length."""
    info = dict(info)
    toks = tok.encode(p.format_str.format(**info))
    while len(toks) > p.length:
        field = info[p.truncate_field]
        if not field:
            raise ValueError("could not truncate enough")
        try:
            i = field.rindex(p.truncate_text)   # cut back to the last newline
        except ValueError:
            i = -1                              # no newline left: drop one character
        info[p.truncate_field] = field[:i]
        toks = tok.encode(p.format_str.format(**info))
    query_token = [PAD_ID] * (p.length - len(toks)) + toks          # rule 1: LEFT pad
    query = tok.decode(query_token, skip_special_tokens=True,
                       clean_up_tokenization_spaces=N_PLUS_COMPAT).lstrip()
    return {"query_token": query_token, "query": query}


def process_sft(x: dict, tok, p: TLDRParams = TLDR) -> dict:
    # The raw summary has no leading space; the model must emit one after "TL;DR:".
    reference_response = f" {x['summary']}<|endoftext|>"
    y = {**process_query(x, tok, p),
         "reference_response": reference_response,
         # rule 2: truncation to 53 tokens can remove the trailing EOS
         "reference_response_token": tok.encode(
             reference_response, padding="max_length",
             max_length=p.max_sft_response_length, truncation=True),
         "reference_response_token_len": len(tok.encode(reference_response))}
    y["query_reference_response"] = y["query"].strip() + y["reference_response"]
    y["query_reference_response_token"] = tok.encode(               # rule 1: RIGHT pad
        y["query_reference_response"], padding="max_length",
        max_length=p.max_sft_query_response_length, truncation=True)
    label = copy.deepcopy(y["query_reference_response_token"])
    n_query = sum(1 for t in y["query_token"] if t != PAD_ID)
    label[:n_query] = [PAD_ID] * n_query                            # rule 4: positional mask
    y["query_reference_response_token_response_label"] = label
    y["query_reference_response_token_len"] = len(tok.encode(y["query_reference_response"]))
    return y


COMPARED = ["query_token", "query", "reference_response", "reference_response_token",
            "reference_response_token_len", "query_reference_response",
            "query_reference_response_token", "query_reference_response_token_response_label",
            "query_reference_response_token_len"]

_TOK = None


def _init() -> None:
    global _TOK
    _TOK = load_tokenizer()


def _check(row: dict) -> dict:
    ours = process_sft(row, _TOK)
    diffs = [c for c in COMPARED if ours[c] != row[c]]
    # rule 4 measurement: does the joint tokenization start with the query's own tokens?
    q = [t for t in ours["query_token"] if t != PAD_ID]
    joint = ours["query_reference_response_token"]
    boundary_ok = joint[:len(q)] == q
    return {"id": row["id"], "diffs": diffs, "boundary_ok": boundary_ok,
            "eos_kept": _TOK.eos_token_id in ours["reference_response_token"],
            "query_truncated": ours["query"] != _TOK.decode(
                _TOK.encode(TLDR.format_str.format(**row)), skip_special_tokens=True,
                clean_up_tokenization_spaces=N_PLUS_COMPAT).lstrip()}


def verify(split: str, limit: int | None, workers: int) -> dict:
    import pyarrow.parquet as pq

    name = {"train": "train", "valid": "validation", "test": "test"}[split]
    files = sorted(glob.glob(str(NPLUS_SFT / f"{name}-*.parquet")))
    if not files:
        raise SystemExit(f"no N+ parquet for split {split!r} under {NPLUS_SFT}")
    rows = []
    for f in files:
        rows += pq.read_table(f).to_pylist()
        if limit and len(rows) >= limit:
            break
    rows = rows[:limit] if limit else rows

    raw_ids = {json.loads(l)["id"] for l in (RAW_TLDR / f"{split}.jsonl").open()}
    missing = [r["id"] for r in rows if r["id"] not in raw_ids]

    with Pool(workers, initializer=_init) as pool:
        res = pool.map(_check, rows, chunksize=256)

    by_col: dict[str, int] = {}
    for r in res:
        for c in r["diffs"]:
            by_col[c] = by_col.get(c, 0) + 1
    n = len(res)
    out = {
        "split": split, "rows": n,
        "ids_missing_from_raw_openai_file": len(missing),
        "rows_fully_identical": sum(not r["diffs"] for r in res),
        "mismatches_by_column": by_col,
        "label_boundary_misaligned": sum(not r["boundary_ok"] for r in res),
        "responses_losing_eos_to_truncation": sum(not r["eos_kept"] for r in res),
        "queries_truncated": sum(r["query_truncated"] for r in res),
        "first_mismatching_ids": [r["id"] for r in res if r["diffs"]][:5],
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--split", nargs="+", default=["train", "valid", "test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if not a.verify:
        ap.print_help()
        return 0
    reports = [verify(s, a.limit, a.workers) for s in a.split]
    for r in reports:
        print(json.dumps(r, indent=2))
    ok = all(r["rows_fully_identical"] == r["rows"] and r["ids_missing_from_raw_openai_file"] == 0
             for r in reports)
    print("\nGATE:", "PASS -- our preprocessing reproduces N+ token for token" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
