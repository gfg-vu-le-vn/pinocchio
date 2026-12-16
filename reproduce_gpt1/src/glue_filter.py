"""Phase 8.1: shared GLUE data repair utility.

Reuses the Phase 1.5 `data_filter.py` corruption checks, generalized from
"one text field per line" (the pretraining corpus) to "N named text fields
per row" (GLUE tasks are single sentences, sentence pairs, or a sentence
pair plus a continuous score). Even though these are curated benchmark
releases, still check for and drop empty rows, malformed label/encoding
issues, and duplicate rows before any tokenization -- this runs once per
task/split and every GLUE phase (10-17) consumes its output as step 0 of its
own ladder.

Test splits have no label field (GLUE withholds test labels for leaderboard
submission -- confirmed by inspecting the raw data), so label validation is
skipped whenever the label field is simply absent from a row.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

WHITESPACE_RE = re.compile(r"\s+")
HTML_TAG_RE = re.compile(r"<[^>\n]{1,80}>")
MOJIBAKE_MARKERS = ("Ã", "Â", "â€", "ðŸ")


@dataclass(frozen=True)
class TaskSchema:
    name: str
    text_fields: tuple[str, ...]
    label_field: str
    valid_labels: frozenset[str] | None = None  # None means regression (parse as float)
    regression_range: tuple[float, float] | None = None


TASK_SCHEMAS: dict[str, TaskSchema] = {
    "cola": TaskSchema("cola", ("sentence",), "label", frozenset({"0", "1"})),
    "sst2": TaskSchema("sst2", ("sentence",), "label", frozenset({"0", "1"})),
    "mrpc": TaskSchema("mrpc", ("sentence1", "sentence2"), "label", frozenset({"0", "1"})),
    "stsb": TaskSchema("stsb", ("sentence1", "sentence2"), "score", None, (0.0, 5.0)),
    "qqp": TaskSchema("qqp", ("question1", "question2"), "is_duplicate", frozenset({"0", "1"})),
    "mnli": TaskSchema(
        "mnli", ("sentence1", "sentence2"), "gold_label", frozenset({"entailment", "neutral", "contradiction"})
    ),
    "qnli": TaskSchema("qnli", ("question", "sentence"), "label", frozenset({"entailment", "not_entailment"})),
    "rte": TaskSchema("rte", ("sentence1", "sentence2"), "label", frozenset({"entailment", "not_entailment"})),
}


@dataclass(frozen=True)
class FilterResult:
    kept_rows: list[dict[str, Any]]
    total_rows: int
    reason_counts: Counter[str]
    duplicate_rows: int

    @property
    def removed_rows(self) -> int:
        return self.total_rows - len(self.kept_rows)

    @property
    def duplicate_rate(self) -> float:
        if self.total_rows == 0:
            return 0.0
        return self.duplicate_rows / self.total_rows


@dataclass(frozen=True)
class TextLeakageResult:
    """A held-out split after removing train-text overlap."""

    kept_rows: list[dict[str, Any]]
    total_rows: int
    overlapping_rows: int

    @property
    def removed_rows(self) -> int:
        return self.total_rows - len(self.kept_rows)


def normalize_text(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text.strip())


def has_control_character(text: str) -> bool:
    return any(unicodedata.category(c) == "Cc" and c not in "\t\n\r" for c in text)


def corruption_reasons(text: str) -> list[str]:
    reasons = []
    if "�" in text:
        reasons.append("replacement_character")
    if has_control_character(text):
        reasons.append("control_character")
    if HTML_TAG_RE.search(text):
        reasons.append("html_tag")
    if any(marker in text for marker in MOJIBAKE_MARKERS):
        reasons.append("mojibake_marker")
    return reasons


def _label_reasons(row: dict[str, Any], schema: TaskSchema) -> list[str]:
    if schema.label_field not in row:
        return []  # test split: labels are intentionally withheld, not missing data

    raw_label = row[schema.label_field]
    if schema.valid_labels is not None:
        if str(raw_label) not in schema.valid_labels:
            return ["invalid_label"]
        return []

    try:
        value = float(raw_label)
    except (TypeError, ValueError):
        return ["unparseable_label"]
    low, high = schema.regression_range
    if not (low <= value <= high):
        return ["label_out_of_range"]
    return []


def filter_glue_rows(rows: list[dict[str, Any]], schema: TaskSchema) -> FilterResult:
    kept_rows: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    seen: set[tuple[str, ...]] = set()
    duplicate_rows = 0
    total_rows = 0

    for row in rows:
        total_rows += 1
        reasons: list[str] = []
        normalized_fields = {}

        for field in schema.text_fields:
            raw_value = row.get(field)
            if raw_value is None:
                reasons.append(f"missing_field:{field}")
                continue
            text = normalize_text(str(raw_value))
            if not text:
                reasons.append(f"empty_field:{field}")
                continue
            normalized_fields[field] = text
            reasons.extend(f"{field}_{r}" for r in corruption_reasons(text))

        reasons.extend(_label_reasons(row, schema))

        if reasons:
            reason_counts.update(reasons)
            continue

        dedupe_key = tuple(normalized_fields[field].casefold() for field in schema.text_fields)
        is_duplicate = dedupe_key in seen
        if is_duplicate:
            duplicate_rows += 1
            reason_counts.update(["duplicate_row"])
            continue
        seen.add(dedupe_key)

        repaired_row = dict(row)
        repaired_row.update(normalized_fields)
        kept_rows.append(repaired_row)

    return FilterResult(kept_rows=kept_rows, total_rows=total_rows, reason_counts=reason_counts, duplicate_rows=duplicate_rows)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def remove_train_text_overlap(
    task: str, train_rows: list[dict[str, Any]], heldout_rows: list[dict[str, Any]]
) -> TextLeakageResult:
    """Remove held-out rows containing input text already seen in training.

    Whole-row deduplication misses a repeated constituent in a different
    sentence pair. This stricter protocol retains a held-out row only when
    none of its normalized text fields occurs anywhere in that task's train
    split, including the opposite position of a pair.
    """
    fields = TASK_SCHEMAS[task].text_fields
    train_text = {
        normalize_text(str(row[field])).casefold()
        for row in train_rows
        for field in fields
    }
    kept_rows = []
    overlapping_rows = 0
    for row in heldout_rows:
        has_overlap = any(normalize_text(str(row[field])).casefold() in train_text for field in fields)
        if has_overlap:
            overlapping_rows += 1
        else:
            kept_rows.append(row)
    return TextLeakageResult(kept_rows, len(heldout_rows), overlapping_rows)


def repair_heldout_leakage(
    task: str, repaired_dir: Path, reports_dir: Path, split: str
) -> TextLeakageResult:
    """Write the reproducible leakage-free variant for one held-out split."""
    train_rows = read_jsonl(repaired_dir / task / "train.repaired.jsonl")
    heldout_rows = read_jsonl(repaired_dir / task / f"{split}.repaired.jsonl")
    result = remove_train_text_overlap(task, train_rows, heldout_rows)
    write_jsonl(result.kept_rows, repaired_dir / task / f"{split}.dedup.repaired.jsonl")

    report = "\n".join(
        [
            f"# GLUE Train/Held-Out Leakage Report: {task}/{split}",
            "",
            f"Held-out rows read: {result.total_rows:,}",
            f"Rows removed for train-question overlap: {result.overlapping_rows:,}",
            f"Leakage-free rows kept: {len(result.kept_rows):,}",
            "",
            "A row is removed when any normalized input text occurs anywhere in the repaired training split.",
            "",
        ]
    )
    (reports_dir / f"glue_{task}_{split}_leakage_report.md").write_text(report, encoding="utf-8")
    return result


def report_lines(result: FilterResult, task: str, split: str) -> list[str]:
    lines = [
        f"# GLUE Data Repair Report: {task}/{split}",
        "",
        f"Total rows read: {result.total_rows:,}",
        f"Rows kept: {len(result.kept_rows):,}",
        f"Rows removed: {result.removed_rows:,}",
        f"Duplicate rows observed: {result.duplicate_rows:,}",
        f"Duplicate rate: {result.duplicate_rate:.2%}",
        "",
        "## Removed Row Reasons",
        "",
    ]
    if result.reason_counts:
        for reason, count in result.reason_counts.most_common():
            lines.append(f"- {reason}: {count:,}")
    else:
        lines.append("- none: 0")
    return lines


KNOWN_LIMITATIONS = """
## Known Limitation

The `html_tag` rule (same one used in Phase 1.5's pretraining-corpus filter)
has false positives on genuine content: WikiText had prose mentioning real
tags ("...and the < pre > tag."), and QQP has real tech questions that
mention actual tags ("What are the pros and <bold>cons</bold> of...", "Why
do we use <link> tag in HTML?", C++ header questions like "<algorithm>").
These are on-topic content, not corrupted scraped markup. Kept as-is per the
same call made for WikiText: impact stays negligible at every scale seen so
far (largest hit: QQP test, 106 / 390,965 rows, 0.03%).
"""


def repair_task_split(task: str, split: str, raw_dir: Path, repaired_dir: Path, reports_dir: Path) -> FilterResult:
    schema = TASK_SCHEMAS[task]
    rows = read_jsonl(raw_dir / task / f"{split}.jsonl")
    result = filter_glue_rows(rows, schema)
    write_jsonl(result.kept_rows, repaired_dir / task / f"{split}.repaired.jsonl")
    report_path = reports_dir / f"glue_{task}_{split}_repair_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(report_lines(result, task, split)) + "\n"
    if result.reason_counts.get("question1_html_tag") or result.reason_counts.get("question2_html_tag") or any(
        "html_tag" in reason for reason in result.reason_counts
    ):
        body += KNOWN_LIMITATIONS
    report_path.write_text(body, encoding="utf-8")
    return result


TASK_SPLITS: dict[str, tuple[str, ...]] = {
    "cola": ("train", "validation", "test"),
    "sst2": ("train", "validation", "test"),
    "mrpc": ("train", "validation", "test"),
    "stsb": ("train", "validation", "test"),
    "qqp": ("train", "validation", "test"),
    "mnli": ("train", "validation_matched", "validation_mismatched", "test_matched", "test_mismatched"),
    "qnli": ("train", "validation", "test"),
    "rte": ("train", "validation", "test"),
}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leakage-only", action="store_true", help="Rebuild leakage-free held-out splits only.")
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw" / "glue"
    repaired_dir = project_root / "data" / "repaired" / "glue"
    reports_dir = project_root / "reports"

    if not args.leakage_only:
        for task, splits in TASK_SPLITS.items():
            for split in splits:
                result = repair_task_split(task, split, raw_dir, repaired_dir, reports_dir)
                print(
                    f"{task}/{split}: read={result.total_rows:,} kept={len(result.kept_rows):,} "
                    f"removed={result.removed_rows:,} dup_rate={result.duplicate_rate:.2%}"
                )

    for task, splits in TASK_SPLITS.items():
        for split in splits:
            if split == "train":
                continue
            result = repair_heldout_leakage(task, repaired_dir, reports_dir, split)
            print(
                f"{task}/{split}: heldout={result.total_rows:,} "
                f"overlap_removed={result.overlapping_rows:,} kept={len(result.kept_rows):,}"
            )


if __name__ == "__main__":
    main()
