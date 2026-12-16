"""Build Loop 2's deterministic tiny-tier GLUE training slices."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from finetune_dataset import TASK_FORMAT
from glue_filter import TASK_SCHEMAS, read_jsonl, write_jsonl
from scaling import LOOP_2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "data" / "repaired" / "glue"
OUTPUT_DIR = PROJECT_ROOT / "data" / "repaired" / LOOP_2.name / "glue"
REPORT_PATH = PROJECT_ROOT / "reports" / "loop_2_data.md"


def stable_order(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda row: hashlib.sha256(json.dumps(row, sort_keys=True).encode()).digest())


def stratified_tiny_slice(task: str, rows: list[dict], n: int) -> list[dict]:
    if len(rows) <= n:
        return rows
    schema = TASK_SCHEMAS[task]
    if schema.valid_labels is None:
        ordered = sorted(rows, key=lambda row: float(row[schema.label_field]))
        return [ordered[index * len(ordered) // n] for index in range(n)]
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row[schema.label_field])].append(row)
    selected: list[dict] = []
    allocated = 0
    group_items = sorted(groups.items())
    for index, (_, group) in enumerate(group_items):
        quota = n * len(group) // len(rows)
        if index == len(group_items) - 1:
            quota = n - allocated
        selected.extend(stable_order(group)[:max(1, quota)])
        allocated += quota
    return stable_order(selected)[:n]


def main() -> None:
    counts: dict[str, tuple[int, int]] = {}
    for task in TASK_FORMAT:
        rows = read_jsonl(SOURCE_DIR / task / "train.repaired.jsonl")
        selected = stratified_tiny_slice(task, rows, LOOP_2.glue_train_examples)
        write_jsonl(selected, OUTPUT_DIR / task / "train.repaired.jsonl")
        counts[task] = (len(rows), len(selected))
    REPORT_PATH.write_text(
        "# Loop 2 Data\n\n"
        "Independent deterministic, stratified 200-example GLUE training slices. Validation remains strict leakage-free.\n\n"
        "| Task | Source train rows | Loop 2 train rows |\n|---|---:|---:|\n"
        + "\n".join(f"| {task} | {source:,} | {selected:,} |" for task, (source, selected) in counts.items())
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(counts)} Loop 2 GLUE slices to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
