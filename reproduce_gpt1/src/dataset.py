"""Phase 3: pretraining corpus -> continuous token stream -> fixed-length batches.

Unlike the AIAYN translation setup (paired examples, padding, label masking),
GPT-1 pretraining is plain next-token prediction over one continuous stream:
every kept line from the repaired corpus is joined into a single document,
tokenized once, then sliced into non-overlapping `block_size`-token windows.
Every token contributes to the loss -- no padding, no masking.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# WikiText's own convention: a single "=" on each side marks an article title
# (top-level heading); "= =", "= = =", etc. are sections *within* an article.
# Repaired lines lost the original file's article grouping when they were
# flattened to one-line-per-JSONL-row, so this is the only signal left that a
# new, unrelated document is starting.
ARTICLE_TITLE_RE = re.compile(r"^= [^=].*[^=] =$")


def load_repaired_corpus_text(path: Path, doc_boundary_token: str | None = "<bos>") -> str:
    """Join repaired lines into one document.

    Without `doc_boundary_token`, next-token-prediction chunks that straddle
    an article boundary would ask the model to predict the start of an
    unrelated article from a completely unrelated preceding context, with no
    signal anything changed. Inserting a boundary token before each detected
    article title at least marks the reset explicitly -- the same fix GPT-2/3
    use (`<|endoftext|>` between packed documents); it doesn't prevent chunks
    from crossing boundaries, it makes the crossing visible to the model.
    """
    lines = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                lines.append(json.loads(line)["text"])

    if doc_boundary_token is None:
        return "\n".join(lines)

    pieces = []
    for line in lines:
        if ARTICLE_TITLE_RE.match(line):
            pieces.append(doc_boundary_token)
        pieces.append(line)
    return "\n".join(pieces)


def build_token_stream(text: str, tokenizer) -> list[int]:
    return tokenizer.encode(text)


class PretrainChunkDataset(Dataset):
    """Non-overlapping block_size+1 windows: input = window[:-1], target = window[1:]."""

    def __init__(self, token_ids: list[int], block_size: int) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        stride = block_size + 1
        n_chunks = len(token_ids) // stride
        if n_chunks == 0:
            raise ValueError(
                f"token stream has {len(token_ids)} tokens, too short for one "
                f"block_size={block_size} chunk (need >= {stride})"
            )
        self.token_ids = torch.tensor(token_ids[: n_chunks * stride], dtype=torch.long)
        self.n_chunks = n_chunks

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        stride = self.block_size + 1
        start = index * stride
        window = self.token_ids[start : start + stride]
        return {"input_ids": window[:-1], "labels": window[1:]}


class MemmapPretrainChunkDataset(Dataset):
    """Fixed windows over an on-disk int32 token stream.

    Full BookCorpus is too large to represent first as Python integers and
    then copy into a tensor. A copy-on-write memmap keeps the immutable token
    cache on the HDD while each item materializes only its 129-token window.
    """

    def __init__(self, token_path: Path, token_count: int, block_size: int) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if token_count <= 0:
            raise ValueError("token_count must be positive")
        expected_bytes = token_count * np.dtype("<i4").itemsize
        actual_bytes = Path(token_path).stat().st_size
        if actual_bytes < expected_bytes:
            raise ValueError(f"token cache is truncated: need at least {expected_bytes} bytes, found {actual_bytes}")
        self.block_size = block_size
        self.token_ids = np.memmap(token_path, dtype="<i4", mode="c", shape=(token_count,))
        self.n_chunks = token_count // (block_size + 1)
        if self.n_chunks == 0:
            raise ValueError(f"token stream has {token_count} tokens, too short for block_size={block_size}")

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        stride = self.block_size + 1
        start = index * stride
        # Embedding indices must be int64; converting only this tiny window
        # avoids expanding the full int32 cache to an 8-byte in-memory tensor.
        window = torch.from_numpy(self.token_ids[start : start + stride]).long()
        return {"input_ids": window[:-1], "labels": window[1:]}


def build_pretrain_dataloader(
    token_ids: list[int],
    block_size: int,
    batch_size: int,
    shuffle: bool = True,
) -> DataLoader:
    dataset = PretrainChunkDataset(token_ids, block_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def build_memmap_pretrain_dataloader(
    token_path: Path,
    token_count: int,
    block_size: int,
    batch_size: int,
    shuffle: bool = True,
) -> DataLoader:
    dataset = MemmapPretrainChunkDataset(token_path, token_count, block_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def describe_batch(batch: dict[str, torch.Tensor], tokenizer, max_items: int = 2) -> list[str]:
    lines = []
    n = min(max_items, batch["input_ids"].shape[0])
    for row in range(n):
        input_ids = batch["input_ids"][row].tolist()
        labels = batch["labels"][row].tolist()
        lines.append(f"example[{row}] block_size={len(input_ids)}")
        lines.append(f"  input decoded : {tokenizer.decode(input_ids)!r}")
        lines.append(f"  target decoded: {tokenizer.decode(labels)!r}")
        lines.append(f"  input_ids [:10] : {input_ids[:10]}")
        lines.append(f"  labels    [:10] : {labels[:10]}")
        shift_ok = input_ids[1:] == labels[:-1]
        lines.append(f"  shift-by-one check (input[1:] == labels[:-1]): {shift_ok}")
    return lines


def main() -> None:
    from tokenizer import load_gpt1_tokenizer

    repaired_path = Path(__file__).resolve().parent.parent / "data" / "repaired" / "wikitext2_train.repaired.jsonl"
    block_size = 128
    batch_size = 4

    tokenizer = load_gpt1_tokenizer()
    text = load_repaired_corpus_text(repaired_path)
    token_ids = build_token_stream(text, tokenizer)
    print(f"corpus chars: {len(text):,}")
    print(f"corpus tokens: {len(token_ids):,}")

    loader = build_pretrain_dataloader(token_ids, block_size=block_size, batch_size=batch_size, shuffle=False)
    print(f"block_size: {block_size}, batch_size: {batch_size}, num_chunks: {len(loader.dataset):,}")
    print()

    batch = next(iter(loader))
    print(f"batch input_ids shape: {tuple(batch['input_ids'].shape)}")
    print(f"batch labels shape:    {tuple(batch['labels'].shape)}")
    print()
    for line in describe_batch(batch, tokenizer):
        print(line)


if __name__ == "__main__":
    main()
