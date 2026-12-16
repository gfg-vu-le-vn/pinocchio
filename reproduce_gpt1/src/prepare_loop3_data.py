"""Prepare Loop 3's deterministic, leakage-audited WikiText-103 subset."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from data_filter import DEDUPE_MIN_TOKENS, corruption_reasons, normalize_text, token_count
from scaling import LOOP_3
from tokenizer import load_gpt1_tokenizer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "pretrain"
OUT_DIR = PROJECT_ROOT / "data" / "repaired" / "loop3_medium_wikitext103"
REPORT = PROJECT_ROOT / "reports" / "loop_3_data.md"


def clean_lines(source: Path, forbidden: set[str] | None = None):
    """Yield Phase-1.5-clean lines; exclude normalized validation overlap."""
    seen: set[str] = set()
    reasons: Counter[str] = Counter()
    total = kept = 0
    with source.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            total += 1
            try:
                text = json.loads(raw)["text"]
            except (json.JSONDecodeError, KeyError, TypeError):
                reasons["invalid_json"] += 1
                continue
            text = normalize_text(text)
            words = token_count(text)
            bad = []
            if words == 0:
                bad.append("empty")
            if words > 1024:
                bad.append("too_long")
            bad.extend(corruption_reasons(text))
            key = text.casefold()
            if not bad and words >= DEDUPE_MIN_TOKENS:
                if key in seen:
                    bad.append("duplicate_line")
                elif forbidden is not None and key in forbidden:
                    bad.append("validation_overlap")
                else:
                    seen.add(key)
            if bad:
                reasons.update(bad)
                continue
            kept += 1
            yield text, total, kept, reasons


def write_validation(source: Path, output: Path) -> tuple[set[str], dict[str, int]]:
    keys: set[str] = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    total = kept = 0
    reasons: Counter[str] = Counter()
    with output.open("w", encoding="utf-8") as out:
        for text, total, kept, reasons in clean_lines(source):
            if token_count(text) >= DEDUPE_MIN_TOKENS:
                keys.add(text.casefold())
            out.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    return keys, {"read": total, "kept": kept, **reasons}


def write_train_subset(source: Path, output: Path, validation_keys: set[str]) -> dict[str, int]:
    tokenizer = load_gpt1_tokenizer()
    output.parent.mkdir(parents=True, exist_ok=True)
    selected_tokens = selected_lines = total = eligible = 0
    reasons: Counter[str] = Counter()
    with output.open("w", encoding="utf-8") as out:
        for text, total, eligible, reasons in clean_lines(source, validation_keys):
            # Corpus loading joins lines with newlines. Article-boundary tokens
            # are a tiny addition and are counted exactly by the training runner.
            n_tokens = len(tokenizer.encode(text + "\n"))
            if selected_tokens + n_tokens > LOOP_3.pretrain_tokens:
                break
            out.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            selected_tokens += n_tokens
            selected_lines += 1
    return {
        "read": total,
        "eligible": eligible,
        "selected_lines": selected_lines,
        "selected_bpe_tokens_lower_bound": selected_tokens,
        **reasons,
    }


def main() -> None:
    train_source = RAW_DIR / "wikitext103_train.jsonl"
    valid_source = RAW_DIR / "wikitext103_validation.jsonl"
    if not train_source.is_file() or not valid_source.is_file():
        raise FileNotFoundError("WikiText-103 raw train/validation files are required on the data volume")
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite prepared Loop 3 data: {OUT_DIR}")
    keys, valid_stats = write_validation(valid_source, OUT_DIR / "wikitext103_validation.repaired.jsonl")
    train_stats = write_train_subset(train_source, OUT_DIR / "wikitext103_train.repaired.jsonl", keys)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        "# Loop 3 Data Preparation\n\n"
        "Leading word: **data scaling**. Loop 3 changes only pretraining data.\n\n"
        f"- Target train BPE tokens: {LOOP_3.pretrain_tokens:,}\n"
        f"- Train stats: `{json.dumps(train_stats, sort_keys=True)}`\n"
        f"- Validation stats: `{json.dumps(valid_stats, sort_keys=True)}`\n"
        f"- Exact normalized validation keys excluded from train: {len(keys):,}\n",
        encoding="utf-8",
    )
    print(json.dumps({"train": train_stats, "validation": valid_stats}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
