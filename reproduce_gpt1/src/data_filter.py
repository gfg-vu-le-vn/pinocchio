"""Phase 1.5 data repair for the GPT-1 pretraining corpus.

Unlike the AIAYN project's aligned sentence-pair filter, this operates on a
single continuous stream of text lines (one JSONL row per line, `{"text": ...}`).
Goal is intentionally modest: drop empty/corrupted lines, fix stray encoding
artifacts, dedupe near-boilerplate repeats, and enforce a length cutoff -- run
once on the "real"-tier raw corpus, before any tokenizer/model work.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


WHITESPACE_RE = re.compile(r"\s+")
HTML_TAG_RE = re.compile(r"<[^>\n]{1,80}>")
MOJIBAKE_MARKERS = ("Ã", "Â", "â€", "ðŸ")

# Lines below this token count (e.g. lone section headers like "= = Plot = =")
# are exempt from duplicate-dropping -- they legitimately recur across
# thousands of articles and aren't the kind of boilerplate repetition we're
# trying to catch.
DEDUPE_MIN_TOKENS = 6


@dataclass(frozen=True)
class FilterConfig:
    max_tokens: int = 1024
    drop_duplicates: bool = True
    max_kept_lines: int | None = None


@dataclass(frozen=True)
class LineRecord:
    line_number: int
    text: str
    tokens: int


@dataclass(frozen=True)
class FilterResult:
    kept_lines: list[LineRecord]
    total_lines: int
    reason_counts: Counter[str]
    duplicate_lines: int
    config: FilterConfig

    @property
    def removed_lines(self) -> int:
        return self.total_lines - len(self.kept_lines)

    @property
    def duplicate_rate(self) -> float:
        if self.total_lines == 0:
            return 0.0
        return self.duplicate_lines / self.total_lines


def normalize_text(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text.strip())


def token_count(text: str) -> int:
    if not text:
        return 0
    return len(text.split())


def has_control_character(text: str) -> bool:
    for char in text:
        if unicodedata.category(char) == "Cc" and char not in "\t\n\r":
            return True
    return False


def corruption_reasons(text: str) -> list[str]:
    reasons: list[str] = []
    if "�" in text:
        reasons.append("replacement_character")
    if has_control_character(text):
        reasons.append("control_character")
    if HTML_TAG_RE.search(text):
        reasons.append("html_tag")
    if any(marker in text for marker in MOJIBAKE_MARKERS):
        reasons.append("mojibake_marker")
    return reasons


def read_lines(input_path: Path) -> Iterator[tuple[int, str]]:
    with input_path.open("r", encoding="utf-8", errors="replace") as f:
        for line_number, raw in enumerate(f, start=1):
            raw = raw.rstrip("\n")
            if not raw:
                continue
            try:
                text = json.loads(raw)["text"]
            except (json.JSONDecodeError, KeyError, TypeError):
                text = raw
            yield line_number, text


def filter_corpus(input_path: Path, config: FilterConfig | None = None) -> FilterResult:
    config = config or FilterConfig()
    kept_lines: list[LineRecord] = []
    reason_counts: Counter[str] = Counter()
    seen: set[str] = set()
    duplicate_lines = 0
    total_lines = 0

    for line_number, raw_text in read_lines(input_path):
        total_lines += 1
        text = normalize_text(raw_text)
        tokens = token_count(text)

        reasons = []
        if tokens == 0:
            reasons.append("empty")
        if tokens > config.max_tokens:
            reasons.append("too_long")
        reasons.extend(corruption_reasons(text))

        is_duplicate = False
        if not reasons and tokens >= DEDUPE_MIN_TOKENS:
            key = text.casefold()
            is_duplicate = key in seen
            if is_duplicate:
                duplicate_lines += 1
            else:
                seen.add(key)
            if config.drop_duplicates and is_duplicate:
                reasons.append("duplicate_line")

        if reasons:
            reason_counts.update(reasons)
            continue

        kept_lines.append(LineRecord(line_number=line_number, text=text, tokens=tokens))
        if config.max_kept_lines is not None and len(kept_lines) >= config.max_kept_lines:
            break

    return FilterResult(
        kept_lines=kept_lines,
        total_lines=total_lines,
        reason_counts=reason_counts,
        duplicate_lines=duplicate_lines,
        config=config,
    )


def write_lines(lines: list[LineRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps({"text": line.text}, ensure_ascii=False) + "\n")


def report_lines(result: FilterResult, dataset_name: str) -> list[str]:
    config = result.config
    kept = result.kept_lines
    token_counts = sorted(line.tokens for line in kept)

    def percentile(p: float) -> int:
        if not token_counts:
            return 0
        idx = min(len(token_counts) - 1, int(len(token_counts) * p))
        return token_counts[idx]

    lines = [
        f"# Data Repair Report: {dataset_name}",
        "",
        f"Dataset: {dataset_name}",
        f"Total lines read: {result.total_lines:,}",
        f"Lines kept: {len(kept):,}",
        f"Lines removed: {result.removed_lines:,}",
        f"Duplicate lines observed: {result.duplicate_lines:,}",
        f"Duplicate rate: {result.duplicate_rate:.2%}",
        "",
        "## Repair Rules",
        "",
        f"- Line token count <= {config.max_tokens} (whitespace-split)",
        "- Line must be non-empty after whitespace normalization",
        "- Obvious corruption removed: replacement characters, control characters, HTML tags, mojibake markers",
        f"- Drop exact-duplicate lines: {config.drop_duplicates} (lines with fewer than "
        f"{DEDUPE_MIN_TOKENS} tokens are exempt -- recurring section headers like "
        "\"= = Plot = =\" are legitimate structure, not boilerplate)",
        "",
        "## Kept Line Token-Count Distribution",
        "",
        f"- Min: {token_counts[0] if token_counts else 0}",
        f"- p50: {percentile(0.50)}",
        f"- p90: {percentile(0.90)}",
        f"- p99: {percentile(0.99)}",
        f"- Max: {token_counts[-1] if token_counts else 0}",
        "",
        "## Removed Line Reasons",
        "",
    ]

    if result.reason_counts:
        for reason, count in result.reason_counts.most_common():
            lines.append(f"- {reason}: {count:,}")
    else:
        lines.append("- none: 0")

    lines.extend(["", "## Sample Kept Lines", ""])
    for line in kept[:10]:
        lines.append(f"- {line.text}")

    return lines


def write_report(result: FilterResult, report_path: Path, dataset_name: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines(result, dataset_name)) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Raw pretrain JSONL (one {'text': ...} per line).")
    parser.add_argument("--output", type=Path, required=True, help="Repaired JSONL output path.")
    parser.add_argument("--report", type=Path, help="Optional Markdown data repair report path.")
    parser.add_argument("--dataset-name", default="pretrain corpus", help="Name to use in the report.")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--no-drop-duplicates", action="store_true")
    parser.add_argument("--max-kept-lines", type=int, help="Stop after writing this many kept lines.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = FilterConfig(
        max_tokens=args.max_tokens,
        drop_duplicates=not args.no_drop_duplicates,
        max_kept_lines=args.max_kept_lines,
    )
    result = filter_corpus(args.input, config)
    write_lines(result.kept_lines, args.output)

    if args.report:
        write_report(result, args.report, args.dataset_name)

    print(f"read={result.total_lines}")
    print(f"kept={len(result.kept_lines)}")
    print(f"removed={result.removed_lines}")
    print(f"duplicate_rate={result.duplicate_rate:.2%}")
    if result.reason_counts:
        print("removed_reasons=" + ", ".join(f"{k}:{v}" for k, v in result.reason_counts.most_common()))


if __name__ == "__main__":
    main()
