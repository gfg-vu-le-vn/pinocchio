"""Phase 8.2: task-specific input transformations (paper Section 3.3).

Turns a repaired GLUE row (Phase 8.1's output) into the token sequence the
pretrained model actually consumes. Three of this project's four format
families appear across the 8 GLUE tasks used here (no question-answering /
commonsense task is in scope):

  classification:  <start> text <extract>
  entailment:       <start> premise <delim> hypothesis <extract>
  similarity:       <start> text1 <delim> text2 <extract>  (and the reversed
                     ordering text2/text1 -- the paper processes both
                     independently and sums their final hidden states before
                     the linear output layer, since similarity has no
                     inherent sentence order)

This project's tokenizer.py uses `<bos>` for the paper's `<start>`/`<s>`
token -- same slot, different name (see tokenizer.py docstring).
"""

from __future__ import annotations

from dataclasses import dataclass

from tokenizer import SpecialTokens

TASK_FORMAT: dict[str, str] = {
    "cola": "classification",
    "sst2": "classification",
    "rte": "entailment",
    "qnli": "entailment",
    "mnli": "entailment",
    "mrpc": "similarity",
    "qqp": "similarity",
    "stsb": "similarity",
}

# (premise_field, hypothesis_field) or (text_a_field, text_b_field) per task,
# for the two-field formats. Field order here fixes which sentence plays
# which role, e.g. QNLI's question is the "premise" role, its context
# sentence is the "hypothesis" role.
TASK_FIELDS: dict[str, tuple[str, ...]] = {
    "cola": ("sentence",),
    "sst2": ("sentence",),
    "rte": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "mnli": ("sentence1", "sentence2"),
    "mrpc": ("sentence1", "sentence2"),
    "qqp": ("question1", "question2"),
    "stsb": ("sentence1", "sentence2"),
}


def build_classification_ids(text: str, tokenizer, tokens: SpecialTokens) -> list[int]:
    ids = [tokenizer.convert_tokens_to_ids(tokens.bos)]
    ids += tokenizer.encode(text)
    ids.append(tokenizer.convert_tokens_to_ids(tokens.extract))
    return ids


def build_entailment_ids(premise: str, hypothesis: str, tokenizer, tokens: SpecialTokens) -> list[int]:
    ids = [tokenizer.convert_tokens_to_ids(tokens.bos)]
    ids += tokenizer.encode(premise)
    ids.append(tokenizer.convert_tokens_to_ids(tokens.delim))
    ids += tokenizer.encode(hypothesis)
    ids.append(tokenizer.convert_tokens_to_ids(tokens.extract))
    return ids


def build_similarity_ids(text_a: str, text_b: str, tokenizer, tokens: SpecialTokens) -> tuple[list[int], list[int]]:
    """Both orderings -- caller runs each through the model independently and
    sums the two final `<extract>`-position hidden states (paper Section 3.3)
    before the linear output layer, since similarity has no inherent order.
    """
    forward = build_entailment_ids(text_a, text_b, tokenizer, tokens)
    reversed_ = build_entailment_ids(text_b, text_a, tokenizer, tokens)
    return forward, reversed_


@dataclass(frozen=True)
class TransformedExample:
    task: str
    input_ids: tuple[int, ...]
    extract_position: int  # index of <extract> in input_ids -- always the last token here
    reversed_input_ids: tuple[int, ...] | None = None  # similarity tasks only


def transform_row(row: dict, task: str, tokenizer, tokens: SpecialTokens | None = None) -> TransformedExample:
    tokens = tokens or SpecialTokens()
    fmt = TASK_FORMAT[task]
    fields = TASK_FIELDS[task]

    if fmt == "classification":
        (text_field,) = fields
        ids = build_classification_ids(row[text_field], tokenizer, tokens)
        return TransformedExample(task=task, input_ids=tuple(ids), extract_position=len(ids) - 1)

    if fmt == "entailment":
        premise_field, hypothesis_field = fields
        ids = build_entailment_ids(row[premise_field], row[hypothesis_field], tokenizer, tokens)
        return TransformedExample(task=task, input_ids=tuple(ids), extract_position=len(ids) - 1)

    if fmt == "similarity":
        field_a, field_b = fields
        forward, reversed_ = build_similarity_ids(row[field_a], row[field_b], tokenizer, tokens)
        return TransformedExample(
            task=task,
            input_ids=tuple(forward),
            extract_position=len(forward) - 1,
            reversed_input_ids=tuple(reversed_),
        )

    raise ValueError(f"unknown format {fmt!r} for task {task!r}")


def main() -> None:
    import json
    from pathlib import Path

    from tokenizer import load_gpt1_tokenizer

    tokenizer = load_gpt1_tokenizer()
    tokens = SpecialTokens()
    repaired_dir = Path(__file__).resolve().parent.parent / "data" / "repaired" / "glue"

    for task in TASK_FORMAT:
        split_file = "validation" if task != "mnli" else "validation_matched"
        path = repaired_dir / task / f"{split_file}.repaired.jsonl"
        with path.open() as f:
            row = json.loads(f.readline())

        example = transform_row(row, task, tokenizer, tokens)
        print(f"=== {task} ({TASK_FORMAT[task]}) ===")
        print(f"row: { {k: row[k] for k in TASK_FIELDS[task]} }")
        print(f"decoded: {tokenizer.decode(example.input_ids)!r}")
        assert example.input_ids[example.extract_position] == tokenizer.convert_tokens_to_ids(tokens.extract)
        print(f"<extract> at position {example.extract_position}/{len(example.input_ids) - 1} (last token): OK")
        if example.reversed_input_ids is not None:
            print(f"reversed:  {tokenizer.decode(example.reversed_input_ids)!r}")
        print()


if __name__ == "__main__":
    main()
