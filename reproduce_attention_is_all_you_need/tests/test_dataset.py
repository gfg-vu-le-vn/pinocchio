import json
import tempfile
import unittest
from pathlib import Path

from torch.utils.data import DataLoader

from reproduce_attention_is_all_you_need.src.dataset import (
    TokenizedTranslationDataset,
    collate_translation_batch,
    describe_translation_batch,
    read_tokenized_jsonl,
    validate_translation_batch,
)
from reproduce_attention_is_all_you_need.src.training_format import IGNORE_INDEX


class IdTokenizer:
    def decode(self, ids: list[int]) -> str:
        return " ".join(str(token_id) for token_id in ids)


def make_row(
    input_ids: list[int],
    prompt_length: int,
    english: str = "Hello.",
    german: str = "Hallo.",
) -> dict[str, object]:
    target_length = len(input_ids) - prompt_length
    return {
        "english": english,
        "german": german,
        "text": "example text",
        "input_ids": input_ids,
        "labels": [IGNORE_INDEX] * prompt_length + input_ids[prompt_length:],
        "attention_mask": [1] * len(input_ids),
        "prompt_length": prompt_length,
        "target_length": target_length,
        "label_policy": "target_only_after_sep",
    }


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class TokenizedTranslationDatasetTest(unittest.TestCase):
    def test_loads_jsonl_rows_as_tensor_items(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "tokenized.jsonl"
            write_jsonl(path, [make_row([1, 2, 3, 4], prompt_length=2)])

            dataset = TokenizedTranslationDataset(path, include_text=True)
            item = dataset[0]

        self.assertEqual(len(dataset), 1)
        self.assertEqual(item["input_ids"].tolist(), [1, 2, 3, 4])
        self.assertEqual(item["labels"].tolist(), [IGNORE_INDEX, IGNORE_INDEX, 3, 4])
        self.assertEqual(item["attention_mask"].tolist(), [1, 1, 1, 1])
        self.assertEqual(item["prompt_length"], 2)
        self.assertEqual(item["target_length"], 2)
        self.assertEqual(item["english"], "Hello.")

    def test_collates_variable_length_examples_with_padding(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "tokenized.jsonl"
            write_jsonl(
                path,
                [
                    make_row([1, 2, 3, 4, 5], prompt_length=2, english="One.", german="Eins."),
                    make_row([8, 9, 10], prompt_length=1, english="Two.", german="Zwei."),
                ],
            )
            dataset = TokenizedTranslationDataset(path, include_text=True)
            loader = DataLoader(
                dataset,
                batch_size=2,
                collate_fn=lambda items: collate_translation_batch(items, pad_token_id=0),
            )

            batch = next(iter(loader))
            validate_translation_batch(batch)
            debug_lines = describe_translation_batch(batch, tokenizer=IdTokenizer())

        self.assertEqual(batch["input_ids"].tolist(), [[1, 2, 3, 4, 5], [8, 9, 10, 0, 0]])
        self.assertEqual(
            batch["labels"].tolist(),
            [
                [IGNORE_INDEX, IGNORE_INDEX, 3, 4, 5],
                [IGNORE_INDEX, 9, 10, IGNORE_INDEX, IGNORE_INDEX],
            ],
        )
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
        self.assertEqual(batch["prompt_length"].tolist(), [2, 1])
        self.assertTrue(any("target decoded: 3 4 5" in line for line in debug_lines))
        self.assertEqual(batch["english"], ["One.", "Two."])

    def test_rejects_bad_label_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.jsonl"
            row = make_row([1, 2, 3], prompt_length=2)
            row["labels"] = [IGNORE_INDEX, 2, 3]
            write_jsonl(path, [row])

            with self.assertRaisesRegex(ValueError, "labels before target"):
                list(read_tokenized_jsonl(path))


if __name__ == "__main__":
    unittest.main()
