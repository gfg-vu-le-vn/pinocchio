"""Decoder-only English-German training format.

Phase 2 uses Option B: build one continuous sequence, but compute loss only on
the German target tokens after ``<sep>``.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal, Protocol, Sequence

from reproduce_attention_is_all_you_need.src.data_filter import normalize_text


IGNORE_INDEX = -100
LABEL_POLICY = "target_only_after_sep"


class EncoderTokenizer(Protocol):
    def encode(self, text: str, **kwargs: object) -> Sequence[int]:
        """Return token ids without adding BOS/EOS automatically."""


@dataclass(frozen=True)
class SpecialTokens:
    pad: str = "<pad>"
    bos: str = "<bos>"
    eos: str = "<eos>"
    sep: str = "<sep>"
    task: str = "<translate_en_de>"


@dataclass(frozen=True)
class TranslationPair:
    english: str
    german: str


@dataclass(frozen=True)
class TranslationTextExample:
    english: str
    german: str
    prompt: str
    target: str
    text: str
    label_policy: str = LABEL_POLICY


@dataclass(frozen=True)
class DecoderOnlyItem:
    input_ids: list[int]
    labels: list[int]
    attention_mask: list[int]
    prompt_length: int
    target_length: int
    text: str
    label_policy: str = LABEL_POLICY


def build_translation_text(
    english: str,
    german: str,
    special_tokens: SpecialTokens | None = None,
) -> TranslationTextExample:
    tokens = special_tokens or SpecialTokens()
    normalized_english = normalize_text(english)
    normalized_german = normalize_text(german)

    if not normalized_english:
        raise ValueError("english text must be non-empty")
    if not normalized_german:
        raise ValueError("german text must be non-empty")

    prompt = f"{tokens.task} {normalized_english} {tokens.sep}"
    target = f"{normalized_german} {tokens.eos}"
    return TranslationTextExample(
        english=normalized_english,
        german=normalized_german,
        prompt=prompt,
        target=target,
        text=f"{prompt} {target}",
    )


def _encode(tokenizer: EncoderTokenizer, text: str) -> list[int]:
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return list(tokenizer.encode(text))


def load_gpt2_translation_tokenizer(
    tokenizer_name: str = "gpt2",
    special_tokens: SpecialTokens | None = None,
    local_files_only: bool = False,
) -> EncoderTokenizer:
    from transformers import GPT2TokenizerFast

    tokens = special_tokens or SpecialTokens()
    tokenizer = GPT2TokenizerFast.from_pretrained(
        tokenizer_name,
        local_files_only=local_files_only,
    )
    tokenizer.add_special_tokens(
        {
            "pad_token": tokens.pad,
            "bos_token": tokens.bos,
            "eos_token": tokens.eos,
            "additional_special_tokens": [tokens.sep, tokens.task],
        }
    )
    return tokenizer


def tokenize_option_b_example(
    example: TranslationTextExample,
    tokenizer: EncoderTokenizer,
    block_size: int = 128,
    pad_token_id: int | None = None,
    ignore_index: int = IGNORE_INDEX,
) -> DecoderOnlyItem:
    prompt_ids = _encode(tokenizer, example.prompt)
    input_ids = _encode(tokenizer, example.text)

    if input_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(
            "prompt tokens are not a prefix of the full sequence; disable automatic special tokens "
            "or use a tokenizer wrapper that returns prefix-stable ids"
        )

    prompt_length = len(prompt_ids)
    target_length = len(input_ids) - prompt_length
    if target_length <= 0:
        raise ValueError("target produced no tokens")
    if len(input_ids) > block_size:
        raise ValueError(f"sequence length {len(input_ids)} exceeds block_size {block_size}")

    labels = [ignore_index] * prompt_length + input_ids[prompt_length:]
    attention_mask = [1] * len(input_ids)

    if pad_token_id is not None:
        padding = block_size - len(input_ids)
        input_ids = input_ids + [pad_token_id] * padding
        labels = labels + [ignore_index] * padding
        attention_mask = attention_mask + [0] * padding

    return DecoderOnlyItem(
        input_ids=input_ids,
        labels=labels,
        attention_mask=attention_mask,
        prompt_length=prompt_length,
        target_length=target_length,
        text=example.text,
    )


def build_decoder_only_item(
    english: str,
    german: str,
    tokenizer: EncoderTokenizer,
    block_size: int = 128,
    pad_token_id: int | None = None,
    special_tokens: SpecialTokens | None = None,
    ignore_index: int = IGNORE_INDEX,
) -> DecoderOnlyItem:
    example = build_translation_text(english, german, special_tokens)
    return tokenize_option_b_example(example, tokenizer, block_size, pad_token_id, ignore_index)


def read_parallel_tsv(path: Path) -> Iterator[TranslationPair]:
    with path.open("r", encoding="utf-8", newline="") as input_file:
        reader = csv.reader(input_file, delimiter="\t")
        for row_number, row in enumerate(reader, start=1):
            if len(row) != 2:
                raise ValueError(f"{path}:{row_number}: expected 2 TSV columns, got {len(row)}")
            yield TranslationPair(english=row[0], german=row[1])


def iter_translation_text_examples(
    pairs: Iterator[TranslationPair],
    special_tokens: SpecialTokens | None = None,
    max_examples: int | None = None,
) -> Iterator[TranslationTextExample]:
    for index, pair in enumerate(pairs):
        if max_examples is not None and index >= max_examples:
            break
        yield build_translation_text(pair.english, pair.german, special_tokens)


def write_translation_text_examples(
    examples: Iterator[TranslationTextExample],
    output_path: Path,
    output_format: Literal["jsonl", "text"] = "jsonl",
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        for example in examples:
            count += 1
            if output_format == "text":
                output_file.write(example.text + "\n")
                continue

            output_file.write(
                json.dumps(
                    {
                        "english": example.english,
                        "german": example.german,
                        "prompt": example.prompt,
                        "target": example.target,
                        "text": example.text,
                        "label_policy": example.label_policy,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    return count


def write_tokenized_examples(
    examples: Iterator[TranslationTextExample],
    output_path: Path,
    tokenizer: EncoderTokenizer,
    block_size: int = 128,
    pad_token_id: int | None = None,
    skip_overlength: bool = False,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    skipped_overlength = 0

    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        for example in examples:
            try:
                item = tokenize_option_b_example(
                    example=example,
                    tokenizer=tokenizer,
                    block_size=block_size,
                    pad_token_id=pad_token_id,
                )
            except ValueError as error:
                if not skip_overlength or not str(error).startswith("sequence length "):
                    raise
                skipped_overlength += 1
                continue
            count += 1
            output_file.write(
                json.dumps(
                    {
                        "english": example.english,
                        "german": example.german,
                        "text": item.text,
                        "input_ids": item.input_ids,
                        "labels": item.labels,
                        "attention_mask": item.attention_mask,
                        "prompt_length": item.prompt_length,
                        "target_length": item.target_length,
                        "label_policy": item.label_policy,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    if skipped_overlength:
        print(f"skipped_overlength={skipped_overlength}")
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Filtered English-German TSV input.")
    parser.add_argument("--output", type=Path, required=True, help="Formatted output path.")
    parser.add_argument("--format", choices=("jsonl", "text", "tokenized-jsonl"), default="jsonl")
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--tokenizer-name", default="gpt2", help="GPT-2 tokenizer name or local path.")
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--pad-to-block-size", action="store_true")
    parser.add_argument(
        "--skip-overlength",
        action="store_true",
        help="Skip examples that exceed block-size after tokenizer segmentation.",
    )
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pairs = read_parallel_tsv(args.input)
    examples = iter_translation_text_examples(pairs, max_examples=args.max_examples)

    if args.format == "tokenized-jsonl":
        tokenizer = load_gpt2_translation_tokenizer(
            tokenizer_name=args.tokenizer_name,
            local_files_only=args.local_files_only,
        )
        pad_token_id = getattr(tokenizer, "pad_token_id", None) if args.pad_to_block_size else None
        count = write_tokenized_examples(
            examples=examples,
            output_path=args.output,
            tokenizer=tokenizer,
            block_size=args.block_size,
            pad_token_id=pad_token_id,
            skip_overlength=args.skip_overlength,
        )
        print(f"tokenizer={args.tokenizer_name}")
        print(f"vocab_size={len(tokenizer)}")
    else:
        count = write_translation_text_examples(examples, args.output, args.format)

    print(f"written={count}")
    print(f"label_policy={LABEL_POLICY}")


if __name__ == "__main__":
    main()
