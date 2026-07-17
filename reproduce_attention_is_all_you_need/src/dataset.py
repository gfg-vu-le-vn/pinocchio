"""Dataset and batch utilities for decoder-only translation examples."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
from torch.utils.data import Dataset

from reproduce_attention_is_all_you_need.src.training_format import IGNORE_INDEX, LABEL_POLICY


TENSOR_KEYS = ("input_ids", "labels", "attention_mask")


@dataclass(frozen=True)
class TokenizedTranslationExample:
    english: str
    german: str
    text: str
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    attention_mask: tuple[int, ...]
    prompt_length: int
    target_length: int
    label_policy: str = LABEL_POLICY

    @property
    def sequence_length(self) -> int:
        return len(self.input_ids)

    @property
    def real_length(self) -> int:
        return sum(self.attention_mask)

    @property
    def target_start(self) -> int:
        return self.prompt_length

    @property
    def target_end(self) -> int:
        return self.prompt_length + self.target_length


class TokenizedTranslationDataset(Dataset[dict[str, Any]]):
    """Load tokenized Option B JSONL rows as PyTorch dataset items."""

    def __init__(
        self,
        path: Path,
        max_examples: int | None = None,
        include_text: bool = False,
        validate: bool = True,
    ) -> None:
        self.path = Path(path)
        self.include_text = include_text
        self.examples = list(
            read_tokenized_jsonl(
                self.path,
                max_examples=max_examples,
                validate=validate,
            )
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]
        item: dict[str, Any] = {
            "input_ids": torch.tensor(example.input_ids, dtype=torch.long),
            "labels": torch.tensor(example.labels, dtype=torch.long),
            "attention_mask": torch.tensor(example.attention_mask, dtype=torch.long),
            "prompt_length": example.prompt_length,
            "target_length": example.target_length,
        }

        if self.include_text:
            item.update(
                {
                    "english": example.english,
                    "german": example.german,
                    "text": example.text,
                    "label_policy": example.label_policy,
                }
            )

        return item


def read_tokenized_jsonl(
    path: Path,
    max_examples: int | None = None,
    validate: bool = True,
) -> Iterator[TokenizedTranslationExample]:
    if max_examples is not None and max_examples < 0:
        raise ValueError("max_examples must be non-negative")

    yielded = 0
    with Path(path).open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if max_examples is not None and yielded >= max_examples:
                break
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL row: {exc}") from exc

            example = _example_from_row(row, path, line_number)
            if validate:
                validate_tokenized_example(example, path, line_number)
            yielded += 1
            yield example


def collate_translation_batch(
    items: Sequence[dict[str, Any]],
    pad_token_id: int | None = None,
    ignore_index: int = IGNORE_INDEX,
) -> dict[str, Any]:
    if not items:
        raise ValueError("cannot collate an empty batch")

    max_length = max(_as_long_tensor(item["input_ids"]).numel() for item in items)
    batch: dict[str, Any] = {}

    for key in TENSOR_KEYS:
        padded_tensors = []
        for item in items:
            tensor = _as_long_tensor(item[key])
            pad_length = max_length - tensor.numel()
            if pad_length < 0:
                raise ValueError(f"{key} length exceeds computed max length")
            if pad_length:
                if key == "input_ids":
                    if pad_token_id is None:
                        raise ValueError("pad_token_id is required for variable-length batches")
                    pad_value = pad_token_id
                elif key == "labels":
                    pad_value = ignore_index
                else:
                    pad_value = 0
                tensor = torch.cat(
                    [tensor, torch.full((pad_length,), pad_value, dtype=torch.long)]
                )
            padded_tensors.append(tensor)
        batch[key] = torch.stack(padded_tensors)

    for key in items[0]:
        if key in TENSOR_KEYS:
            continue
        values = [item[key] for item in items]
        if all(isinstance(value, int) for value in values):
            batch[key] = torch.tensor(values, dtype=torch.long)
        else:
            batch[key] = values

    return batch


def validate_tokenized_example(
    example: TokenizedTranslationExample,
    path: Path | str = "<memory>",
    line_number: int | None = None,
    ignore_index: int = IGNORE_INDEX,
) -> None:
    location = _location(path, line_number)
    if not (len(example.input_ids) == len(example.labels) == len(example.attention_mask)):
        raise ValueError(f"{location}: input_ids, labels, and attention_mask lengths differ")
    if example.prompt_length <= 0:
        raise ValueError(f"{location}: prompt_length must be positive")
    if example.target_length <= 0:
        raise ValueError(f"{location}: target_length must be positive")
    if example.target_end > example.sequence_length:
        raise ValueError(f"{location}: prompt_length + target_length exceeds sequence length")
    if any(value not in (0, 1) for value in example.attention_mask):
        raise ValueError(f"{location}: attention_mask must contain only 0/1 values")
    if any(label != ignore_index for label in example.labels[: example.prompt_length]):
        raise ValueError(f"{location}: labels before target must be ignore_index")
    if example.labels[example.target_start : example.target_end] != example.input_ids[
        example.target_start : example.target_end
    ]:
        raise ValueError(f"{location}: target labels must match input_ids")
    if any(mask != 1 for mask in example.attention_mask[: example.target_end]):
        raise ValueError(f"{location}: real prompt/target tokens must have attention_mask=1")
    if any(label != ignore_index for label in example.labels[example.target_end :]):
        raise ValueError(f"{location}: padding labels must be ignore_index")
    if any(mask != 0 for mask in example.attention_mask[example.target_end :]):
        raise ValueError(f"{location}: padding tokens must have attention_mask=0")


def validate_translation_batch(
    batch: dict[str, Any],
    ignore_index: int = IGNORE_INDEX,
) -> None:
    input_ids = _require_2d(batch, "input_ids")
    labels = _require_2d(batch, "labels")
    attention_mask = _require_2d(batch, "attention_mask")

    if input_ids.shape != labels.shape or input_ids.shape != attention_mask.shape:
        raise ValueError("input_ids, labels, and attention_mask must have the same shape")

    prompt_lengths = _metadata_tensor(batch, "prompt_length", input_ids.shape[0])
    target_lengths = _metadata_tensor(batch, "target_length", input_ids.shape[0])

    for row in range(input_ids.shape[0]):
        prompt_length = int(prompt_lengths[row])
        target_length = int(target_lengths[row])
        target_end = prompt_length + target_length
        if prompt_length <= 0:
            raise ValueError(f"batch row {row}: prompt_length must be positive")
        if target_length <= 0:
            raise ValueError(f"batch row {row}: target_length must be positive")
        if target_end > input_ids.shape[1]:
            raise ValueError(f"batch row {row}: prompt_length + target_length exceeds sequence length")
        if not torch.all(labels[row, :prompt_length] == ignore_index):
            raise ValueError(f"batch row {row}: labels before target must be ignore_index")
        if not torch.equal(labels[row, prompt_length:target_end], input_ids[row, prompt_length:target_end]):
            raise ValueError(f"batch row {row}: target labels must match input_ids")
        if not torch.all(attention_mask[row, :target_end] == 1):
            raise ValueError(f"batch row {row}: real prompt/target tokens must have attention_mask=1")
        if target_end < input_ids.shape[1]:
            if not torch.all(labels[row, target_end:] == ignore_index):
                raise ValueError(f"batch row {row}: padding labels must be ignore_index")
            if not torch.all(attention_mask[row, target_end:] == 0):
                raise ValueError(f"batch row {row}: padding tokens must have attention_mask=0")


def describe_translation_batch(
    batch: dict[str, Any],
    tokenizer: Any | None = None,
    max_items: int = 2,
    ignore_index: int = IGNORE_INDEX,
) -> list[str]:
    input_ids = _require_2d(batch, "input_ids")
    labels = _require_2d(batch, "labels")
    attention_mask = _require_2d(batch, "attention_mask")
    prompt_lengths = _metadata_tensor(batch, "prompt_length", input_ids.shape[0])
    target_lengths = _metadata_tensor(batch, "target_length", input_ids.shape[0])

    lines: list[str] = []
    item_count = min(max_items, input_ids.shape[0])
    for row in range(item_count):
        real_ids = input_ids[row][attention_mask[row].bool()].tolist()
        label_ids = labels[row][labels[row] != ignore_index].tolist()
        prompt_length = int(prompt_lengths[row])
        target_length = int(target_lengths[row])

        lines.append(f"example[{row}] prompt_length={prompt_length} target_length={target_length}")
        if "english" in batch and "german" in batch:
            lines.append(f"  EN: {batch['english'][row]}")
            lines.append(f"  DE: {batch['german'][row]}")
        lines.append(f"  input decoded: {_decode_ids(real_ids, tokenizer)}")
        lines.append(f"  target decoded: {_decode_ids(label_ids, tokenizer)}")
        lines.append(f"  ignored labels: {int(torch.sum(labels[row] == ignore_index))}")

    return lines


def _example_from_row(row: dict[str, Any], path: Path, line_number: int) -> TokenizedTranslationExample:
    required = {
        "english",
        "german",
        "text",
        "input_ids",
        "labels",
        "attention_mask",
        "prompt_length",
        "target_length",
    }
    missing = sorted(required.difference(row))
    if missing:
        raise ValueError(f"{path}:{line_number}: missing required fields: {', '.join(missing)}")

    return TokenizedTranslationExample(
        english=str(row["english"]),
        german=str(row["german"]),
        text=str(row["text"]),
        input_ids=_int_tuple(row["input_ids"], "input_ids", path, line_number),
        labels=_int_tuple(row["labels"], "labels", path, line_number),
        attention_mask=_int_tuple(row["attention_mask"], "attention_mask", path, line_number),
        prompt_length=int(row["prompt_length"]),
        target_length=int(row["target_length"]),
        label_policy=str(row.get("label_policy", LABEL_POLICY)),
    )


def _int_tuple(value: Any, field_name: str, path: Path, line_number: int) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{path}:{line_number}: {field_name} must be a list")
    try:
        return tuple(int(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}:{line_number}: {field_name} must contain integers") from exc


def _as_long_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(dtype=torch.long)
    return torch.tensor(value, dtype=torch.long)


def _require_2d(batch: dict[str, Any], key: str) -> torch.Tensor:
    if key not in batch:
        raise ValueError(f"batch is missing {key}")
    tensor = _as_long_tensor(batch[key])
    if tensor.ndim != 2:
        raise ValueError(f"batch[{key!r}] must be a 2D tensor")
    return tensor


def _metadata_tensor(batch: dict[str, Any], key: str, batch_size: int) -> torch.Tensor:
    if key not in batch:
        raise ValueError(f"batch is missing {key}")
    tensor = _as_long_tensor(batch[key])
    if tensor.ndim != 1 or tensor.numel() != batch_size:
        raise ValueError(f"batch[{key!r}] must have one value per example")
    return tensor


def _decode_ids(ids: Sequence[int], tokenizer: Any | None) -> str:
    if tokenizer is None:
        return " ".join(str(token_id) for token_id in ids)
    return str(tokenizer.decode(ids))


def _location(path: Path | str, line_number: int | None) -> str:
    if line_number is None:
        return str(path)
    return f"{path}:{line_number}"
