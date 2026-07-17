"""First-pass English-German data filter.

The goal is intentionally modest: remove empty, very long, or obviously
corrupted line-aligned sentence pairs before tokenizer/model work begins.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Iterable, Iterator, Literal, Sequence


MISSING_LINE = ""

WHITESPACE_RE = re.compile(r"\s+")
HTML_TAG_RE = re.compile(r"<[^>\n]{1,80}>")
MOJIBAKE_MARKERS = ("\u00c3", "\u00c2", "\u00e2\u20ac", "\u00f0\u0178")


@dataclass(frozen=True)
class FilterConfig:
    max_english_tokens: int = 64
    max_german_tokens: int = 64
    max_combined_tokens: int = 128
    drop_duplicates: bool = False
    max_kept_pairs: int | None = None


@dataclass(frozen=True)
class SentencePair:
    line_number: int
    english: str
    german: str
    english_tokens: int
    german_tokens: int


@dataclass(frozen=True)
class PairDecision:
    pair: SentencePair
    keep: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class FilterResult:
    kept_pairs: list[SentencePair]
    total_pairs: int
    reason_counts: Counter[str]
    duplicate_pairs: int
    line_mismatches: int
    config: FilterConfig

    @property
    def removed_pairs(self) -> int:
        return self.total_pairs - len(self.kept_pairs)

    @property
    def duplicate_rate(self) -> float:
        if self.total_pairs == 0:
            return 0.0
        return self.duplicate_pairs / self.total_pairs


def normalize_text(text: str) -> str:
    """Strip surrounding space and collapse internal whitespace."""
    return WHITESPACE_RE.sub(" ", text.strip())


def token_count(text: str) -> int:
    """Use a simple whitespace token count before tokenizer training exists."""
    if not text:
        return 0
    return len(text.split())


def has_control_character(text: str) -> bool:
    for char in text:
        category = unicodedata.category(char)
        if category == "Cc" and char not in "\t\n\r":
            return True
    return False


def corruption_reasons(text: str) -> list[str]:
    """Return conservative markers for obviously damaged text."""
    reasons: list[str] = []
    if "\ufffd" in text:
        reasons.append("replacement_character")
    if has_control_character(text):
        reasons.append("control_character")
    if HTML_TAG_RE.search(text):
        reasons.append("html_tag")
    if any(marker in text for marker in MOJIBAKE_MARKERS):
        reasons.append("mojibake_marker")
    return reasons


def make_pair(line_number: int, english: str, german: str) -> SentencePair:
    normalized_english = normalize_text(english)
    normalized_german = normalize_text(german)
    return SentencePair(
        line_number=line_number,
        english=normalized_english,
        german=normalized_german,
        english_tokens=token_count(normalized_english),
        german_tokens=token_count(normalized_german),
    )


def decide_pair(pair: SentencePair, config: FilterConfig) -> PairDecision:
    reasons: list[str] = []

    if pair.english_tokens == 0:
        reasons.append("empty_english")
    if pair.german_tokens == 0:
        reasons.append("empty_german")
    if pair.english_tokens > config.max_english_tokens:
        reasons.append("english_too_long")
    if pair.german_tokens > config.max_german_tokens:
        reasons.append("german_too_long")
    if pair.english_tokens + pair.german_tokens > config.max_combined_tokens:
        reasons.append("combined_too_long")

    for reason in corruption_reasons(pair.english):
        reasons.append(f"english_{reason}")
    for reason in corruption_reasons(pair.german):
        reasons.append(f"german_{reason}")

    return PairDecision(pair=pair, keep=not reasons, reasons=tuple(reasons))


def read_aligned_pairs(english_path: Path, german_path: Path) -> Iterator[tuple[SentencePair, bool]]:
    with english_path.open("r", encoding="utf-8", errors="replace", newline="") as english_file:
        with german_path.open("r", encoding="utf-8", errors="replace", newline="") as german_file:
            for line_number, (english, german) in enumerate(
                zip_longest(english_file, german_file, fillvalue=MISSING_LINE),
                start=1,
            ):
                line_mismatch = english == MISSING_LINE or german == MISSING_LINE
                yield make_pair(line_number, english, german), line_mismatch


def filter_pairs(
    pairs: Iterable[SentencePair],
    config: FilterConfig | None = None,
) -> FilterResult:
    config = config or FilterConfig()
    kept_pairs: list[SentencePair] = []
    reason_counts: Counter[str] = Counter()
    seen_pairs: set[tuple[str, str]] = set()
    duplicate_pairs = 0
    total_pairs = 0

    for pair in pairs:
        total_pairs += 1
        normalized_key = (pair.english.casefold(), pair.german.casefold())
        is_duplicate = normalized_key in seen_pairs
        if is_duplicate:
            duplicate_pairs += 1
        else:
            seen_pairs.add(normalized_key)

        decision = decide_pair(pair, config)
        reasons = list(decision.reasons)
        if config.drop_duplicates and is_duplicate:
            reasons.append("duplicate_pair")

        if reasons:
            reason_counts.update(reasons)
            continue

        kept_pairs.append(pair)
        if config.max_kept_pairs is not None and len(kept_pairs) >= config.max_kept_pairs:
            break

    return FilterResult(
        kept_pairs=kept_pairs,
        total_pairs=total_pairs,
        reason_counts=reason_counts,
        duplicate_pairs=duplicate_pairs,
        line_mismatches=0,
        config=config,
    )


def filter_aligned_files(
    english_path: Path,
    german_path: Path,
    config: FilterConfig | None = None,
) -> FilterResult:
    config = config or FilterConfig()
    kept_pairs: list[SentencePair] = []
    reason_counts: Counter[str] = Counter()
    seen_pairs: set[tuple[str, str]] = set()
    duplicate_pairs = 0
    total_pairs = 0
    line_mismatches = 0

    for pair, line_mismatch in read_aligned_pairs(english_path, german_path):
        total_pairs += 1
        if line_mismatch:
            line_mismatches += 1

        normalized_key = (pair.english.casefold(), pair.german.casefold())
        is_duplicate = normalized_key in seen_pairs
        if is_duplicate:
            duplicate_pairs += 1
        else:
            seen_pairs.add(normalized_key)

        decision = decide_pair(pair, config)
        reasons = list(decision.reasons)
        if line_mismatch:
            reasons.append("line_mismatch")
        if config.drop_duplicates and is_duplicate:
            reasons.append("duplicate_pair")

        if reasons:
            reason_counts.update(reasons)
            continue

        kept_pairs.append(pair)
        if config.max_kept_pairs is not None and len(kept_pairs) >= config.max_kept_pairs:
            break

    return FilterResult(
        kept_pairs=kept_pairs,
        total_pairs=total_pairs,
        reason_counts=reason_counts,
        duplicate_pairs=duplicate_pairs,
        line_mismatches=line_mismatches,
        config=config,
    )


def write_pairs(
    pairs: Sequence[SentencePair],
    output_path: Path,
    output_format: Literal["tsv", "jsonl"],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        if output_format == "tsv":
            writer = csv.writer(output_file, delimiter="\t", lineterminator="\n")
            for pair in pairs:
                writer.writerow([pair.english, pair.german])
            return

        for pair in pairs:
            output_file.write(
                json.dumps(
                    {
                        "line_number": pair.line_number,
                        "english": pair.english,
                        "german": pair.german,
                        "english_tokens": pair.english_tokens,
                        "german_tokens": pair.german_tokens,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def report_lines(result: FilterResult, dataset_name: str) -> list[str]:
    config = result.config
    kept = result.kept_pairs
    max_english = max((pair.english_tokens for pair in kept), default=0)
    max_german = max((pair.german_tokens for pair in kept), default=0)
    max_combined = max((pair.english_tokens + pair.german_tokens for pair in kept), default=0)

    lines = [
        f"# Data Report: {dataset_name}",
        "",
        f"Dataset: {dataset_name}",
        f"Total pairs read: {result.total_pairs:,}",
        f"Pairs kept: {len(kept):,}",
        f"Pairs removed: {result.removed_pairs:,}",
        f"Duplicate pairs observed: {result.duplicate_pairs:,}",
        f"Duplicate rate: {result.duplicate_rate:.2%}",
        f"Line mismatches: {result.line_mismatches:,}",
        "",
        "## Filter Rules",
        "",
        f"- English tokens <= {config.max_english_tokens}",
        f"- German tokens <= {config.max_german_tokens}",
        f"- Combined tokens <= {config.max_combined_tokens}",
        "- English and German text must both be non-empty",
        "- Obvious corruption is removed: replacement characters, control characters, HTML tags, mojibake markers",
        f"- Drop exact duplicate pairs: {config.drop_duplicates}",
        "",
        "## Kept Pair Lengths",
        "",
        f"- Max source length: {max_english}",
        f"- Max target length: {max_german}",
        f"- Max combined length: {max_combined}",
        "- Decision: use max sequence length = 128 for the first pass",
        "",
        "## Removed Pair Reasons",
        "",
    ]

    if result.reason_counts:
        for reason, count in result.reason_counts.most_common():
            lines.append(f"- {reason}: {count:,}")
    else:
        lines.append("- none: 0")

    lines.extend(
        [
            "",
            "## Sample Kept Pairs",
            "",
        ]
    )
    for pair in kept[:10]:
        lines.append(f"- EN: {pair.english}")
        lines.append(f"  DE: {pair.german}")

    return lines


def write_report(result: FilterResult, report_path: Path, dataset_name: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines(result, dataset_name)) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--english", type=Path, required=True, help="Line-aligned English input file.")
    parser.add_argument("--german", type=Path, required=True, help="Line-aligned German input file.")
    parser.add_argument("--output", type=Path, required=True, help="Filtered output file.")
    parser.add_argument("--report", type=Path, help="Optional Markdown data report path.")
    parser.add_argument("--dataset-name", default="English-German", help="Name to use in the report.")
    parser.add_argument("--format", choices=("tsv", "jsonl"), default="tsv", help="Output format.")
    parser.add_argument("--max-english-tokens", type=int, default=64)
    parser.add_argument("--max-german-tokens", type=int, default=64)
    parser.add_argument("--max-combined-tokens", type=int, default=128)
    parser.add_argument("--drop-duplicates", action="store_true")
    parser.add_argument(
        "--max-kept-pairs",
        type=int,
        help="Stop after writing this many kept pairs. Useful for 1k-10k first runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = FilterConfig(
        max_english_tokens=args.max_english_tokens,
        max_german_tokens=args.max_german_tokens,
        max_combined_tokens=args.max_combined_tokens,
        drop_duplicates=args.drop_duplicates,
        max_kept_pairs=args.max_kept_pairs,
    )
    result = filter_aligned_files(args.english, args.german, config)
    write_pairs(result.kept_pairs, args.output, args.format)

    if args.report:
        write_report(result, args.report, args.dataset_name)

    print(f"read={result.total_pairs}")
    print(f"kept={len(result.kept_pairs)}")
    print(f"removed={result.removed_pairs}")
    print(f"duplicate_rate={result.duplicate_rate:.2%}")
    if result.reason_counts:
        print("removed_reasons=" + ", ".join(f"{k}:{v}" for k, v in result.reason_counts.most_common()))


if __name__ == "__main__":
    main()
