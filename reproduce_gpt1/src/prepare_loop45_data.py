"""Stream-repair and tokenize the full original BookCorpus for Loop 4.5."""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import struct
from collections import Counter
from pathlib import Path

import numpy as np

from data_filter import DEDUPE_MIN_TOKENS, corruption_reasons, normalize_text, token_count
from tokenizer import load_gpt1_tokenizer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
SOURCE_DIR = DATA_ROOT / "raw" / "pretrain" / "bookcorpus_source"
SOURCE_FILES = (SOURCE_DIR / "books_large_p1.txt", SOURCE_DIR / "books_large_p2.txt")
SOURCE_SHA256 = {
    "books_large_p1.txt": "ff8b0e8caf20ebce80f50e75d8db64ec9ae5359d5eaaf2adf1d3b5687125630a",
    "books_large_p2.txt": "567f67a0f8076ced662f849e320dc9c1aee9300710e08e086bd60b906f0b4369",
}
VALIDATION = DATA_ROOT / "repaired" / "loop3_medium_wikitext103" / "wikitext103_validation.repaired.jsonl"
OUT_DIR = DATA_ROOT / "repaired" / "loop4_5_large_bookcorpus"
REPAIRED = OUT_DIR / "bookcorpus_train.repaired.jsonl"
TOKEN_CACHE = OUT_DIR / "bookcorpus_train.tokens.i32"
METADATA = OUT_DIR / "metadata.json"
REPORT = PROJECT_ROOT / "reports" / "loop_4_5_data.md"
DEDUPE_TABLE_BITS = 27
PACKED_STRIDE = 129
VALIDATION_CHUNKS = 1_899


class DiskFingerprintSet:
    """Bounded-RAM open-addressing set for 128-bit fingerprints."""

    def __init__(self, path: Path, table_bits: int = DEDUPE_TABLE_BITS) -> None:
        self.path = path
        self.capacity = 1 << table_bits
        self.mask = self.capacity - 1
        self.count = 0
        self.file = path.open("w+b")
        self.file.truncate(self.capacity * 16)
        self.mapping = mmap.mmap(self.file.fileno(), 0)

    def add(self, digest: bytes) -> bool:
        low, high = struct.unpack("<QQ", digest)
        if low == 0 and high == 0:
            high = 1
        index = low & self.mask
        for _ in range(self.capacity):
            offset = index * 16
            old_low, old_high = struct.unpack_from("<QQ", self.mapping, offset)
            if old_low == 0 and old_high == 0:
                if self.count * 10 >= self.capacity * 7:
                    raise RuntimeError("dedupe table exceeded safe 70% load factor")
                struct.pack_into("<QQ", self.mapping, offset, low, high)
                self.count += 1
                return True
            if old_low == low and old_high == high:
                return False
            index = (index + 1) & self.mask
        raise RuntimeError("dedupe table is full")

    def close(self) -> None:
        self.mapping.flush()
        self.mapping.close()
        self.file.close()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validation_keys() -> set[str]:
    keys: set[str] = set()
    with VALIDATION.open("r", encoding="utf-8") as source:
        for raw in source:
            text = normalize_text(json.loads(raw)["text"])
            if token_count(text) >= DEDUPE_MIN_TOKENS:
                keys.add(text.casefold())
    return keys


def digest_key(text: str) -> bytes:
    # At 74M inputs, a 128-bit birthday collision has probability < 1e-22.
    # Storing fixed-size digests keeps exact-line dedupe within bounded RAM.
    return hashlib.blake2b(text.casefold().encode("utf-8"), digest_size=16).digest()


def run_repair() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite prepared data: {OUT_DIR}")
    for path in SOURCE_FILES:
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256(path)
        if actual != SOURCE_SHA256[path.name]:
            raise RuntimeError(f"source checksum mismatch for {path}: {actual}")
    forbidden = validation_keys()
    OUT_DIR.mkdir(parents=True)

    table_path = OUT_DIR / "dedupe_table.u128.tmp"
    seen = DiskFingerprintSet(table_path)
    reasons: Counter[str] = Counter()
    word_histogram: Counter[int] = Counter()
    total = kept = 0
    with REPAIRED.open("w", encoding="utf-8") as output:
        for source_path in SOURCE_FILES:
            with source_path.open("r", encoding="utf-8", errors="replace") as source:
                for raw in source:
                    total += 1
                    text = normalize_text(raw)
                    words = token_count(text)
                    bad = []
                    if words == 0:
                        bad.append("empty")
                    if words > 1024:
                        bad.append("too_long")
                    bad.extend(corruption_reasons(text))
                    if not bad and words >= DEDUPE_MIN_TOKENS:
                        folded = text.casefold()
                        key = digest_key(text)
                        if folded in forbidden:
                            bad.append("validation_overlap")
                        elif not seen.add(key):
                            bad.append("duplicate_line")
                    if bad:
                        reasons.update(bad)
                        continue
                    output.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                    word_histogram[words] += 1
                    kept += 1
                    if total % 1_000_000 == 0:
                        print(f"repair read={total:,} kept={kept:,} reasons={dict(reasons)}", flush=True)

    seen.close()
    table_path.unlink()
    stats = {
        "source_sentences": total,
        "kept_sentences": kept,
        "removed_sentences": total - kept,
        "removed_reasons": dict(reasons),
        "validation_keys": len(forbidden),
        "source_sha256": SOURCE_SHA256,
        "book_boundaries_available": False,
        "dedupe_digest_bits": 128,
        "dedupe_unique_fingerprints": seen.count,
        "word_histogram": {str(k): v for k, v in sorted(word_histogram.items())},
    }
    METADATA.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    write_report(stats)
    print(json.dumps({k: v for k, v in stats.items() if k != "word_histogram"}, indent=2), flush=True)


def run_tokenize() -> None:
    if not REPAIRED.is_file() or not METADATA.is_file():
        raise FileNotFoundError("run --stage repair first")
    temporary = TOKEN_CACHE.with_suffix(".i32.tmp")
    if TOKEN_CACHE.exists() or temporary.exists():
        raise FileExistsError(f"Refusing to overwrite token cache: {TOKEN_CACHE}")
    tokenizer = load_gpt1_tokenizer()
    total_tokens = total_lines = 0
    texts: list[str] = []

    def flush(output) -> None:
        nonlocal total_tokens, texts
        if not texts:
            return
        encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
        flat = np.fromiter((token for row in encoded for token in row), dtype="<i4")
        flat.tofile(output)
        total_tokens += int(flat.size)
        texts = []

    with REPAIRED.open("r", encoding="utf-8") as source, temporary.open("wb") as output:
        for raw in source:
            total_lines += 1
            texts.append(json.loads(raw)["text"] + "\n")
            if len(texts) == 4096:
                flush(output)
            if total_lines % 1_000_000 == 0:
                print(f"tokenize lines={total_lines:,} tokens={total_tokens:,}", flush=True)
        flush(output)
    os.replace(temporary, TOKEN_CACHE)
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    usable_chunks = total_tokens // PACKED_STRIDE
    train_chunks = usable_chunks - VALIDATION_CHUNKS
    train_tokens = train_chunks * PACKED_STRIDE
    validation_tokens = VALIDATION_CHUNKS * PACKED_STRIDE
    metadata.update(
        {
            "tokenizer": "gpt2 with project special tokens",
            "vocab_size": len(tokenizer),
            "bpe_tokens": total_tokens,
            "train_bpe_tokens": train_tokens,
            "validation_bpe_tokens": validation_tokens,
            "validation_split": "disjoint contiguous tail aligned to packed windows",
            "unused_trailing_tokens": total_tokens - train_tokens - validation_tokens,
            "token_cache_dtype": "little-endian int32",
            "token_cache_bytes": TOKEN_CACHE.stat().st_size,
            "token_cache_sha256": sha256(TOKEN_CACHE),
            "packed_block_size": 128,
            "packed_chunks": usable_chunks,
            "train_packed_chunks": train_chunks,
            "validation_packed_chunks": VALIDATION_CHUNKS,
        }
    )
    METADATA.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    write_report(metadata)
    print(json.dumps({k: v for k, v in metadata.items() if k != "word_histogram"}, indent=2), flush=True)


def percentile(histogram: dict[str, int], fraction: float) -> int:
    total = sum(histogram.values())
    target = total * fraction
    cumulative = 0
    for value, count in sorted((int(k), v) for k, v in histogram.items()):
        cumulative += count
        if cumulative >= target:
            return value
    return 0


def write_report(stats: dict) -> None:
    histogram = stats["word_histogram"]
    token_section = "Tokenization pending."
    if "bpe_tokens" in stats:
        token_section = (
            f"Retained BPE tokens: {stats['bpe_tokens']:,}\n\n"
            f"Training BPE tokens: {stats['train_bpe_tokens']:,}\n\n"
            f"Held-out BookCorpus validation tokens: {stats['validation_bpe_tokens']:,}\n\n"
            f"Training/validation packed windows: {stats['train_packed_chunks']:,} / "
            f"{stats['validation_packed_chunks']:,}\n\n"
            f"Token-cache SHA-256: `{stats['token_cache_sha256']}`"
        )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        "# Loop 4.5 Data Preparation\n\n"
        "Leading word: **corpus scaling**. Loop 4.5 changes the pretraining stream while holding the Loop 4 model fixed.\n\n"
        "## Provenance\n\n"
        "The two files are the original sentence-form BookCorpus payload mirrored by the historical Hugging Face loader. "
        "Their SHA-256 hashes match the public mirror. The source contains exactly 74,004,228 nonblank sentences but no "
        "book identifiers or blank boundary markers, so original document boundaries cannot be reconstructed.\n\n"
        f"- `books_large_p1.txt`: `{SOURCE_SHA256['books_large_p1.txt']}`\n"
        f"- `books_large_p2.txt`: `{SOURCE_SHA256['books_large_p2.txt']}`\n\n"
        "## Repair\n\n"
        f"- Source sentences: {stats['source_sentences']:,}\n"
        f"- Kept sentences: {stats['kept_sentences']:,}\n"
        f"- Removed sentences: {stats['removed_sentences']:,}\n"
        f"- Removed reasons: `{json.dumps(stats['removed_reasons'], sort_keys=True)}`\n"
        f"- External WikiText-103 validation keys checked: {stats['validation_keys']:,}\n"
        f"- Matching training sentences excluded: {stats['removed_reasons'].get('validation_overlap', 0):,}\n"
        "- Exact normalized lines of at least six whitespace tokens are deduplicated with 128-bit BLAKE2b fingerprints "
        "(birthday-collision probability below 1e-22 at this corpus size).\n"
        f"- Kept whitespace-token lengths: p50={percentile(histogram, .5)}, p90={percentile(histogram, .9)}, "
        f"p99={percentile(histogram, .99)}.\n\n"
        "## Token stream\n\n"
        f"{token_section}\n\n"
        "Each normalized sentence is followed by a newline before GPT-2 BPE encoding. The cache is a continuous packed "
        "stream; it cannot mark book boundaries because the distributed sentence files do not contain them. The final "
        "1,899 packed windows (244,971 tokens) are a disjoint in-domain validation tail and are excluded from training. "
        "This matches Loop 4's evaluated validation-window count. Loop 4's repaired WikiText-103 validation stream is "
        "retained as an external domain-shift diagnostic, not for checkpoint selection.\n\n"
        "## Use limitations\n\n"
        "BookCorpus has documented copyright restrictions in constituent books, thousands of duplicated books, strong "
        "genre skew, and potentially problematic content. This local educational reproduction does not redistribute the "
        "source or repaired text. Line deduplication reduces repeated sentences but cannot identify duplicate books without "
        "book boundaries.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("repair", "tokenize"), required=True)
    args = parser.parse_args()
    (run_repair if args.stage == "repair" else run_tokenize)()
