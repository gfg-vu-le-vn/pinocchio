"""Phase 3 -- Build the pretraining dataset and batches.

GPT-2 pretraining is plain causal next-token prediction:

    tokens: [t0, t1, t2, ..., tN]
    input:  [t0, t1, ..., t(N-1)]
    target: [t1, t2, ..., tN]

Three decisions this module makes *explicitly*, because inheriting them
silently from a library is how alignment bugs survive to the end of a run:

1. **Packing.** Short documents ARE packed together into one contiguous token
   stream. The alternative -- one document per window, padded -- wastes compute
   proportional to the length distribution, and web corpora are heavily skewed
   short. Packing means a window may straddle a document boundary, so the model
   must learn that EOT resets context. That is the same regime GPT-2 trained in.

2. **Where EOT goes.** `<|endoftext|>` (50256) is *prepended* to every document:

       [EOT] doc0 tokens [EOT] doc1 tokens [EOT] doc2 tokens ...

   Prepending rather than appending means position 0 of the stream is a
   document start, every document is preceded by the same cue, and
   unconditional sampling (feed EOT, generate) matches a context the model
   actually saw in training. It also makes boundaries recoverable from the
   token stream alone -- no side-car index can drift out of sync with the data.

3. **Splitting.** Train/validation is assigned BY DOCUMENT, before any window
   is cut. Splitting by window would place two windows of one document on
   opposite sides of the split, leaking validation text into training. The
   assignment is a hash of the document index, so it is deterministic,
   order-independent, and reproducible without storing 8M identifiers.

Token ids are stored as uint16: the vocabulary is 50,257 < 65,536, so 2 bytes
per token is exact, not a compression. A 10B-token corpus costs 20 GB on disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterator

import numpy as np

from .tokenizer import EOT_ID, EOT_TOKEN, VOCAB_SIZE, decode, encode

DTYPE = np.uint16
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def split_of(doc_index: int, val_permille: int, seed: int) -> str:
    """Deterministic per-document split. Hash, not modulo of the index: modulo
    would correlate the split with corpus order, and web corpora are ordered by
    crawl, so a whole domain could land entirely in validation."""
    h = hashlib.blake2b(f"{seed}:{doc_index}".encode(), digest_size=8).digest()
    return "val" if int.from_bytes(h, "big") % 1000 < val_permille else "train"


def build_token_stream(
    docs: Iterator[dict],
    out_dir: Path,
    text_field: str = "text",
    val_permille: int = 10,
    seed: int = 1337,
    flush_every: int = 10_000,
) -> dict:
    """Tokenize documents into per-split flat uint16 streams on disk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {s: out_dir / f"{s}.bin" for s in ("train", "val")}
    handles = {s: p.open("wb") for s, p in paths.items()}
    buffers: dict[str, list[int]] = {"train": [], "val": []}
    counts = {"train": 0, "val": 0}
    docs_in = {"train": 0, "val": 0}
    literal_eot_docs = 0
    empty_docs = 0

    def flush(split: str) -> None:
        if buffers[split]:
            np.asarray(buffers[split], dtype=DTYPE).tofile(handles[split])
            buffers[split].clear()

    n_docs = 0
    for doc_index, rec in enumerate(docs):
        text = rec.get(text_field)
        if not isinstance(text, str) or not text.strip():
            empty_docs += 1
            continue
        # A document containing the literal string "<|endoftext|>" would encode
        # to the real EOT id and forge a document boundary inside a document.
        if EOT_TOKEN in text:
            text = text.replace(EOT_TOKEN, "<|end of text|>")
            literal_eot_docs += 1

        split = split_of(doc_index, val_permille, seed)
        ids = [EOT_ID] + encode(text)          # decision 2: prepend
        buffers[split].extend(ids)
        counts[split] += len(ids)
        docs_in[split] += 1
        n_docs += 1
        if len(buffers[split]) >= flush_every * 64:
            flush(split)

    for split in ("train", "val"):
        flush(split)
        handles[split].close()

    meta = {
        "tokenizer": "published GPT-2 byte-level BPE",
        "vocab_size": VOCAB_SIZE,
        "eot_id": EOT_ID,
        "eot_placement": "prepended to every document",
        "packing": "documents packed contiguously; windows may straddle boundaries",
        "split_rule": f"blake2b(seed:doc_index) % 1000 < {val_permille}",
        "split_seed": seed,
        "val_permille": val_permille,
        "dtype": "uint16",
        "documents_read": n_docs,
        "documents_skipped_empty": empty_docs,
        "documents_with_literal_eot_neutralized": literal_eot_docs,
        "documents": docs_in,
        "tokens": counts,
        "files": {
            s: {
                "path": paths[s].name,
                "bytes": paths[s].stat().st_size,
                "tokens": counts[s],
                "sha256": hashlib.sha256(paths[s].read_bytes()).hexdigest()
                if paths[s].stat().st_size < 2 << 30
                else "skipped (>2GB)",
            }
            for s in ("train", "val")
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def load_split(out_dir: Path, split: str) -> np.ndarray:
    """Memory-mapped so a 20 GB stream costs no RAM."""
    return np.memmap(out_dir / f"{split}.bin", dtype=DTYPE, mode="r")


def get_batch(
    data: np.ndarray, batch_size: int, block_size: int, *, seed: int | None = None,
    offsets: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """One causal LM batch. Returns (x, y, offsets).

    y is x shifted by exactly one token: y[i, t] is the token that follows
    x[i, t] in the stream. A window needs block_size + 1 tokens to produce
    block_size aligned (input, target) pairs, so offsets stop at len - 1 - block.
    """
    if offsets is None:
        rng = np.random.default_rng(seed)
        high = len(data) - block_size - 1
        if high <= 0:
            raise ValueError(f"stream of {len(data)} tokens is too short for block_size {block_size}")
        offsets = rng.integers(0, high, size=batch_size).tolist()
    x = np.stack([np.asarray(data[o : o + block_size], dtype=np.int64) for o in offsets])
    y = np.stack([np.asarray(data[o + 1 : o + 1 + block_size], dtype=np.int64) for o in offsets])
    return x, y, offsets


class EpochSampler:
    """Draw window offsets WITHOUT replacement: a shuffled permutation of every
    non-overlapping window, reshuffled when exhausted.

    The random-offset sampler draws with replacement, which is harmless while
    D << corpus but not at scale. Drawing D tokens from a C-token corpus leaves
    exp(-D/C) of it unseen: at D/C = 0.88 that is 41.6% never sampled while the
    rest is seen ~1.5x. An experiment about "more unique data" cannot use a
    sampler that silently repeats 42% of its budget.

    Each epoch's permutation is seeded by the epoch number, so the whole stream
    is reproducible from `seed` alone."""

    def __init__(self, n_tokens: int, block_size: int, seed: int = 1337):
        self.block_size = block_size
        self.seed = seed
        self.starts = np.arange(0, n_tokens - block_size - 1, block_size, dtype=np.int64)
        self.epoch = 0
        self._shuffle()

    def _shuffle(self) -> None:
        rng = np.random.default_rng(self.seed + self.epoch)
        self.order = rng.permutation(self.starts)
        self.pos = 0

    def next_offsets(self, batch_size: int) -> list[int]:
        out: list[int] = []
        while len(out) < batch_size:
            take = min(batch_size - len(out), len(self.order) - self.pos)
            out.extend(self.order[self.pos:self.pos + take].tolist())
            self.pos += take
            if self.pos >= len(self.order):
                self.epoch += 1
                self._shuffle()
        return out

    @property
    def n_windows(self) -> int:
        return len(self.starts)


def deterministic_windows(data: np.ndarray, block_size: int) -> list[int]:
    """Non-overlapping window starts for evaluation. Every validation token is
    predicted exactly once, so validation loss is an average over the split
    rather than over a random sample of it."""
    return list(range(0, len(data) - block_size - 1, block_size))


def inspect_batch(out_dir: Path, split: str, batch_size: int, block_size: int, seed: int) -> str:
    """Everything Phase 3 requires printed for one real batch."""
    meta = json.loads((out_dir / "meta.json").read_text())
    data = load_split(out_dir, split)
    x, y, offsets = get_batch(data, batch_size, block_size, seed=seed)

    L: list[str] = []
    w = L.append
    w(f"source              : {out_dir}")
    w(f"split               : {split}  ({meta['documents'][split]:,} documents, {meta['tokens'][split]:,} tokens)")
    w(f"split rule          : {meta['split_rule']} (seed {meta['split_seed']})")
    w(f"batch seed          : {seed}")
    w(f"window offsets      : {offsets}")
    w("")
    w(f"x shape/dtype       : {tuple(x.shape)} {x.dtype}")
    w(f"y shape/dtype       : {tuple(y.shape)} {y.dtype}")
    w("")

    # The gate: every target is the input shifted by exactly one token.
    shift_ok = all(
        np.array_equal(x[i, 1:], y[i, :-1]) and y[i, -1] == data[offsets[i] + block_size]
        for i in range(len(offsets))
    )
    w(f"target == input shifted by exactly 1 : {'PASS' if shift_ok else 'FAIL'}")

    r = 0
    w("")
    w(f"--- row 0, first/last alignment (offset {offsets[r]}) ---")
    w(f"x[0, :6]            : {x[r, :6].tolist()}")
    w(f"y[0, :6]            : {y[r, :6].tolist()}")
    w(f"first pair          : x[0,0]={x[r,0]} {decode([int(x[r,0])])!r} -> y[0,0]={y[r,0]} {decode([int(y[r,0])])!r}")
    w(f"last pair           : x[0,-1]={x[r,-1]} {decode([int(x[r,-1])])!r} -> y[0,-1]={y[r,-1]} {decode([int(y[r,-1])])!r}")
    w("")

    bounds = np.where(x[r] == EOT_ID)[0].tolist()
    w(f"document boundaries in row 0 (EOT positions): {bounds if bounds else 'none -- window lies inside one document'}")
    global_bounds = np.where(np.asarray(data[offsets[r] : offsets[r] + block_size]) == EOT_ID)[0]
    w(f"documents spanned   : {len(global_bounds) + 1}")
    w("")
    w("--- decoded input (row 0) ---")
    w(decode(x[r].tolist()))
    w("")
    w("--- decoded target (row 0) ---")
    w(decode(y[r].tolist()))
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--path", help="source corpus (parquet dir/file, or {'text':...} JSONL)")
    ap.add_argument("--out", required=True, help="output directory for train.bin/val.bin/meta.json")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--val-permille", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--build", action="store_true", help="tokenize and write the streams")
    ap.add_argument("--inspect", action="store_true", help="print one real batch")
    ap.add_argument("--split", default="train")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--batch-seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out)
    if a.build:
        from .inspect_data import iter_documents

        if not a.path:
            raise SystemExit("--build requires --path")
        meta = build_token_stream(
            iter_documents(Path(a.path), a.text_field, a.limit),
            out, a.text_field, a.val_permille, a.seed,
        )
        print(json.dumps(meta, indent=2))
    if a.inspect:
        print(inspect_batch(out, a.split, a.batch_size, a.block_size, a.batch_seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
