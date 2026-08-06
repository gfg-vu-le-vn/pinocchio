"""Phase 11 evaluation harness for held-out English-German generations."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from reproduce_attention_is_all_you_need.src.train import greedy_generate, load_checkpoint
from reproduce_attention_is_all_you_need.src.train_small import (
    deterministic_split,
    load_small_run_data,
    select_examples,
)
from reproduce_attention_is_all_you_need.src.training_format import (
    DecoderOnlyItem,
    load_gpt2_translation_tokenizer,
)


ERROR_CATEGORIES = {
    "GOOD",
    "PARTIAL",
    "SOURCE_COPY",
    "EMPTY",
    "REPEATED",
    "WRONG_LANGUAGE",
    "GRAMMAR_BAD",
    "MEANING_WRONG",
    "SPECIAL_TOKEN_LEAK",
}

# Assigned after reading the fixed outputs. Mechanical failure categories are
# still overridden by the checks below when the model behavior changes.
HUMAN_CATEGORIES = (
    "MEANING_WRONG", "GRAMMAR_BAD", "MEANING_WRONG", "PARTIAL", "MEANING_WRONG",
    "MEANING_WRONG", "PARTIAL", "REPEATED", "GRAMMAR_BAD", "PARTIAL",
    "GRAMMAR_BAD", "GRAMMAR_BAD", "GRAMMAR_BAD", "GRAMMAR_BAD", "GRAMMAR_BAD",
    "PARTIAL", "PARTIAL", "MEANING_WRONG", "MEANING_WRONG", "REPEATED",
    "GRAMMAR_BAD", "PARTIAL", "MEANING_WRONG", "PARTIAL", "GOOD",
    "PARTIAL", "GOOD", "PARTIAL", "GRAMMAR_BAD", "MEANING_WRONG",
)

GERMAN_SIGNAL_WORDS = {
    "aber", "als", "auf", "aus", "bei", "das", "dem", "den", "der", "des",
    "die", "ein", "eine", "einem", "einen", "einer", "er", "für", "im", "in",
    "ist", "mit", "nicht", "oder", "sie", "sind", "und", "von", "vor",
    "während", "zu", "zwei",
}
WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


@dataclass(frozen=True)
class EvaluationChecks:
    non_empty: bool
    stops_with_eos: bool
    no_special_token_leakage: bool
    not_source_copy: bool
    german_signal: bool
    length_sane: bool
    no_repetition: bool


@dataclass(frozen=True)
class EvaluationRecord:
    english: str
    reference: str
    generated: str
    generated_token_count: int
    checks: EvaluationChecks
    category: str


def normalized_words(text: str) -> list[str]:
    return [word.casefold() for word in WORD_RE.findall(text)]


def has_german_signal(text: str) -> bool:
    words = set(normalized_words(text))
    return bool(words & GERMAN_SIGNAL_WORDS) or any(character in text for character in "äöüßÄÖÜ")


def has_repeated_ngram(text: str, n: int = 3) -> bool:
    words = normalized_words(text)
    if len(words) < 2 * n:
        return False
    ngrams = [tuple(words[index : index + n]) for index in range(len(words) - n + 1)]
    return any(count > 1 for count in Counter(ngrams).values())


def normalize_for_copy_check(text: str) -> str:
    return " ".join(normalized_words(text))


def automatic_category(checks: EvaluationChecks) -> str | None:
    if not checks.non_empty:
        return "EMPTY"
    if not checks.no_special_token_leakage:
        return "SPECIAL_TOKEN_LEAK"
    if not checks.not_source_copy:
        return "SOURCE_COPY"
    if not checks.german_signal:
        return "WRONG_LANGUAGE"
    if not checks.no_repetition:
        return "REPEATED"
    return None


def evaluate_generation(
    english: str,
    reference: str,
    generated_text: str,
    generated_ids: Sequence[int],
    source_token_count: int,
    eos_token_id: int,
    forbidden_special_ids: set[int],
    human_category: str,
) -> EvaluationRecord:
    if human_category not in ERROR_CATEGORIES:
        raise ValueError(f"unknown human category: {human_category}")
    content_ids = list(generated_ids)
    if content_ids and content_ids[-1] == eos_token_id:
        content_ids = content_ids[:-1]
    cleaned_text = generated_text.removesuffix("<eos>").strip()
    checks = EvaluationChecks(
        non_empty=bool(content_ids and cleaned_text),
        stops_with_eos=bool(generated_ids and generated_ids[-1] == eos_token_id),
        no_special_token_leakage=not any(
            token_id in forbidden_special_ids for token_id in content_ids
        ),
        not_source_copy=(
            normalize_for_copy_check(cleaned_text) != normalize_for_copy_check(english)
        ),
        german_signal=has_german_signal(cleaned_text),
        length_sane=0 < len(content_ids) <= max(1, 5 * source_token_count),
        no_repetition=not has_repeated_ngram(cleaned_text),
    )
    return EvaluationRecord(
        english=english,
        reference=reference,
        generated=generated_text,
        generated_token_count=len(content_ids),
        checks=checks,
        category=automatic_category(checks) or human_category,
    )


@torch.no_grad()
def evaluate_examples(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[tuple[str, str]],
    items: Sequence[DecoderOnlyItem],
    human_categories: Sequence[str],
    max_new_tokens: int = 64,
) -> tuple[EvaluationRecord, ...]:
    if not (len(pairs) == len(items) == len(human_categories)):
        raise ValueError("pairs, items, and human_categories must have equal lengths")
    eos_token_id = int(tokenizer.eos_token_id)
    forbidden_special_ids = set(tokenizer.all_special_ids) - {eos_token_id}
    records = []
    for (english, _), item, category in zip(pairs, items, human_categories):
        prompt_ids = item.input_ids[: item.prompt_length]
        reference_ids = item.input_ids[
            item.prompt_length : item.prompt_length + item.target_length
        ]
        budget = min(max_new_tokens, model.config.block_size - len(prompt_ids))
        generated_ids = greedy_generate(model, prompt_ids, eos_token_id, budget)
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=False).strip()
        reference = tokenizer.decode(reference_ids, skip_special_tokens=False).strip()
        records.append(
            evaluate_generation(
                english=english,
                reference=reference,
                generated_text=generated_text,
                generated_ids=generated_ids,
                source_token_count=max(1, item.prompt_length - 2),
                eos_token_id=eos_token_id,
                forbidden_special_ids=forbidden_special_ids,
                human_category=category,
            )
        )
    return tuple(records)


def aggregate_checks(records: Sequence[EvaluationRecord]) -> dict[str, int]:
    fields = EvaluationChecks.__dataclass_fields__
    return {
        field: sum(bool(getattr(record.checks, field)) for record in records)
        for field in fields
    }


def write_review_set(path: Path, records: Sequence[EvaluationRecord]) -> None:
    lines = []
    for index, record in enumerate(records, start=1):
        failed = [name for name, passed in asdict(record.checks).items() if not passed]
        lines.extend(
            [
                f"[{index}] SOURCE: {record.english}",
                f"    REFERENCE: {record.reference}",
                f"    OUTPUT: {record.generated}",
                f"    CATEGORY: {record.category}",
                f"    FAILED_CHECKS: {', '.join(failed) if failed else 'none'}",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_report(path: Path, records: Sequence[EvaluationRecord], checkpoint: Path) -> None:
    totals = aggregate_checks(records)
    categories = Counter(record.category for record in records)
    lines = [
        "# Phase 11: Evaluation harness",
        "",
        "Leading word: measurement.",
        "",
        f"- Checkpoint: `{checkpoint}`",
        f"- Fixed held-out examples: `{len(records)}`",
        f"- Mechanically clean outputs: `{sum(all(asdict(record.checks).values()) for record in records)}/{len(records)}`",
        "",
        "## Automatic checks",
        "",
        "| Check | Passed | Rate |",
        "| --- | ---: | ---: |",
    ]
    for name, passed in totals.items():
        lines.append(f"| {name} | {passed}/{len(records)} | {passed / len(records):.2%} |")
    lines.extend(
        [
            "",
            "`german_signal` is a lexical heuristic, not a language classifier or a quality score.",
            "",
            "## Human error categories",
            "",
            "| Category | Count |",
            "| --- | ---: |",
        ]
    )
    for category in sorted(ERROR_CATEGORIES):
        lines.append(f"| {category} | {categories.get(category, 0)} |")
    lines.extend(["", "## Records", ""])
    for index, record in enumerate(records, start=1):
        failed = [name for name, passed in asdict(record.checks).items() if not passed]
        lines.extend(
            [
                f"### {index}. {record.category}",
                "",
                f"- EN: {record.english}",
                f"- Reference: `{record.reference}`",
                f"- Output: `{record.generated}`",
                f"- Failed checks: `{', '.join(failed) if failed else 'none'}`",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(
            "reproduce_attention_is_all_you_need/data/processed/"
            "multi30k_train_10k.gpt2_option_b.jsonl"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("reproduce_attention_is_all_you_need/checkpoints/checkpoint_small_run.pt"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reproduce_attention_is_all_you_need/reports/eval_report.md"),
    )
    parser.add_argument(
        "--review-set",
        type=Path,
        default=Path("reproduce_attention_is_all_you_need/reports/human_review_30.txt"),
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    tokenizer = load_gpt2_translation_tokenizer("gpt2", local_files_only=True)
    pairs, items = load_small_run_data(args.data, 10_000)
    split = deterministic_split(10_000, seed=7)
    sample_indices = split.valid[: len(HUMAN_CATEGORIES)]
    sample_pairs = select_examples(pairs, sample_indices)
    sample_items = select_examples(items, sample_indices)
    model = load_checkpoint(args.checkpoint, device)
    records = evaluate_examples(
        model, tokenizer, sample_pairs, sample_items, HUMAN_CATEGORIES
    )
    write_report(args.report, records, args.checkpoint)
    write_review_set(args.review_set, records)
    print(f"device={device} examples={len(records)}")
    for name, passed in aggregate_checks(records).items():
        print(f"{name}={passed}/{len(records)}")
    print(f"report={args.report}")
    print(f"review_set={args.review_set}")
    print("phase_11=COMPLETE")


if __name__ == "__main__":
    main()
